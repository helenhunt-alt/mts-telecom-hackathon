"""Baseline продолжения низкой активности: решение после первого окна.

Сентябрь используется для выбора модели и порогов, октябрь — для оценки.
Признаки задаются явным списком и не содержат исходов всего эпизода.
"""
import json
import sys
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

NUMERIC = [
    'load', 'ratio', 'previous_load', 'previous_ratio', 'previous_hour_load',
    'previous_hour_zero_fraction', 'load_change', 'expected', 'active_fraction',
    'is_zero', 'abrupt', 'near_logging', 'hour_sin', 'hour_cos',
    'network_starts', 'previous_network_starts',
]
CATEGORICAL = ['station_code', 'hour', 'dow', 'is_weekend']
FEATURES = NUMERIC + CATEGORICAL


def label_events(episodes, prepared):
    """Положительная метка известна через 60 мин, короткая — после recovery-окна."""
    rows = episodes.loc[episodes.definition.eq('low')].copy().reset_index(drop=True)
    rows['prediction_time'] = rows.start + pd.Timedelta(minutes=15)
    positive = rows.observed_minutes.ge(60)
    negative = ~rows.right_censored & rows.observed_minutes.lt(60)
    rows['target'] = pd.Series(pd.NA, index=rows.index, dtype='boolean')
    rows.loc[positive, 'target'] = True
    rows.loc[negative, 'target'] = False
    rows['label_available_at'] = pd.NaT
    rows.loc[positive, 'label_available_at'] = rows.loc[positive, 'start'] + pd.Timedelta(minutes=60)
    rows.loc[negative, 'label_available_at'] = rows.loc[negative, 'end'] + pd.Timedelta(minutes=15)
    boundaries = {'train': prepared.train_end, 'october': prepared.validation_end}
    if rows.period.eq('november').any():
        boundaries['november'] = prepared.observation_end
    upper = rows.period.map(boundaries)
    rows['eligible'] = rows.label_available_at.le(upper) & rows.prediction_time.lt(upper)
    return rows


def make_features(events, traces, prepared):
    """Только закрытые окна до решения; исход всего эпизода не читается."""
    records = []
    codes = {station: code for code, station in enumerate(sorted(prepared.sessions))}
    for row in events.itertuples():
        b, station = int(row.start_index), int(row.station_id)
        trace = traces[station]
        load, reference = trace['load'], trace['reference']
        previous = slice(max(0, b - 4), b)
        usable_past = trace['available'][previous]
        past = np.where(usable_past, load[previous], np.nan)
        hour = row.start.hour + row.start.minute / 60
        minutes = row.start.hour * 60 + row.start.minute
        record = {
            'load': load[b], 'ratio': load[b] / reference[b],
            'previous_load': load[b-1], 'previous_ratio': load[b-1] / reference[b-1],
            'previous_hour_load': np.nanmean(past),
            'previous_hour_zero_fraction': np.nanmean(np.where(usable_past, (load[previous] <= 1e-8).astype(float), np.nan)),
            'load_change': load[b] - load[b-1], 'expected': reference[b],
            'active_fraction': trace['active_fraction'][b],
            'is_zero': load[b] <= 1e-8, 'abrupt': trace['abrupt'][b],
            'near_logging': min(abs(minutes-420), abs(minutes-1380)) <= 15,
            'hour_sin': np.sin(2*np.pi*hour/24), 'hour_cos': np.cos(2*np.pi*hour/24),
            'network_starts': prepared.network_starts[b],
            'previous_network_starts': prepared.network_starts[b-1],
            'station_code': codes[station], 'hour': row.start.hour,
            'dow': row.start.dayofweek, 'is_weekend': row.start.dayofweek >= 5,
        }
        records.append(record)
    features = pd.DataFrame(records, index=events.index)[FEATURES].astype(float)
    # Масштабы нагрузки и счётчиков различаются на порядки; логарифм
    # неотрицательных величин уменьшает влияние очень высоких значений.
    log_columns = ['load','previous_load','previous_hour_load','expected',
                   'network_starts','previous_network_starts']
    features[log_columns] = np.log1p(features[log_columns].clip(lower=0))
    return features


def models(extra_numeric=()):
    logistic = Pipeline([
        ('features', ColumnTransformer([
            ('numeric', Pipeline([('fill', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), NUMERIC + list(extra_numeric)),
            ('category', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CATEGORICAL),
        ])),
        ('model', LogisticRegression(C=.1, max_iter=2000)),
    ])
    boosting = HistGradientBoostingClassifier(
        max_iter=100, max_leaf_nodes=7, min_samples_leaf=200,
        l2_regularization=10., max_bins=255, early_stopping=False,
        categorical_features=CATEGORICAL, random_state=42,
    )
    return {'logistic': logistic, 'small_boosting': boosting}


def choose_thresholds(y, score):
    """Два заранее заданных критерия; октябрь здесь не используется."""
    precision, recall, thresholds = precision_recall_curve(y, score)
    precision, recall = precision[:-1], recall[:-1]
    f2 = 5 * precision * recall / np.maximum(4 * precision + recall, 1e-12)
    # 0.5 — стандартная фиксированная граница; не подбирается по октябрю.
    selected = {'standard_0p5': .5, 'max_f2': float(thresholds[np.argmax(f2)])}
    counts = np.array([(score >= threshold).sum() for threshold in thresholds])
    feasible = (precision >= .60) & (counts >= 50)
    if feasible.any():
        index = np.flatnonzero(feasible)[np.argmax(recall[feasible])]
        selected['precision60'] = float(thresholds[index])
    return selected


def classification_metrics(y, alerts, station_days, delay=15, score=None):
    y, alerts = np.asarray(y, dtype=bool), np.asarray(alerts, dtype=bool)
    tp, fp, fn = int((y & alerts).sum()), int((~y & alerts).sum()), int((y & ~alerts).sum())
    precision, recall = tp/max(tp+fp, 1), tp/max(tp+fn, 1)
    return dict(events=len(y), positives=int(y.sum()), alerts=int(alerts.sum()),
        true_alerts=tp, false_alerts=fp, missed=fn, precision=precision, recall=recall,
        f2=5*precision*recall/max(4*precision+recall, 1e-12),
        false_per_station_day=fp/station_days, false_per_100_station_days=100*fp/station_days,
        decision_delay_minutes=delay, lead_to_hour_minutes=60-delay,
        ap=average_precision_score(y, score) if score is not None else np.nan,
        brier=brier_score_loss(y, score) if score is not None else np.nan)


def run_baseline(prepared, episodes, traces, output_dir):
    """Фиксированные две модели, сентябрьский выбор, переобучение до октября."""
    if prepared.observation_end > prepared.validation_end:
        raise ValueError('Обрежьте данные до ноября через development_only().')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    events = label_events(episodes, prepared)
    x = make_features(events, traces, prepared)
    cutoff = pd.Timestamp('2014-09-01')
    inner_train = events.prediction_time.lt(cutoff) & events.label_available_at.le(cutoff)
    september = (events.start.ge(cutoff) & events.prediction_time.lt(prepared.train_end)
                 & events.label_available_at.le(prepared.train_end))
    train = events.period.eq('train') & events.eligible
    october = events.period.eq('october') & events.eligible
    if min(inner_train.sum(), september.sum(), train.sum(), october.sum()) == 0:
        raise ValueError('Недостаточно данных для временного обучения и оценки.')
    diagnostics, threshold_rows, policies = [], [], {}
    fitted = {}
    scores = {}
    with threadpool_limits(limits=4):
        for name, model in models().items():
            model.fit(x.loc[inner_train], events.loc[inner_train,'target'].astype(bool))
            sep_score = model.predict_proba(x.loc[september])[:,1]
            y_sep = events.loc[september,'target'].to_numpy(dtype=bool)
            policies[name] = choose_thresholds(y_sep, sep_score)
            diagnostics.append(dict(model=name, split='september_selection', events=int(september.sum()),
                ap=average_precision_score(y_sep,sep_score), brier=brier_score_loss(y_sep,sep_score)))
            for policy, threshold in policies[name].items():
                threshold_rows.append(dict(model=name, policy=policy, threshold=threshold))
            # Параметры и правило выбора порога уже зафиксированы на сентябре.
            model.fit(x.loc[train],events.loc[train,'target'].astype(bool))
            fitted[name] = model
            scores[name] = model.predict_proba(x)[:,1]
            for split, mask in [('train_refit',train),('october',october)]:
                y = events.loc[mask,'target'].to_numpy(dtype=bool)
                diagnostics.append(dict(model=name,split=split,events=int(mask.sum()),
                    ap=average_precision_score(y,scores[name][mask]),brier=brier_score_loss(y,scores[name][mask])))
    diagnostics = pd.DataFrame(diagnostics)
    chosen_model = diagnostics.loc[diagnostics.split.eq('september_selection')].sort_values(
        ['ap','model'],ascending=[False,True]).iloc[0].model
    inner_prior=float(events.loc[inner_train,'target'].astype(float).mean())
    train_prior=float(events.loc[train,'target'].astype(float).mean())
    for split,mask,prior in [('september_selection',september,inner_prior),
                              ('train_refit',train,train_prior),('october',october,train_prior)]:
        y=events.loc[mask,'target'].to_numpy(dtype=bool)
        diagnostics.loc[len(diagnostics)] = dict(model='constant_train_prior',split=split,
            events=int(mask.sum()),ap=average_precision_score(y,np.full(len(y),prior)),
            brier=brier_score_loss(y,np.full(len(y),prior)))
    metric_rows = []
    for split, mask, lower, upper in [('october',october,prepared.train_end,prepared.validation_end)]:
        y = events.loc[mask,'target'].to_numpy(dtype=bool)
        station_days = len(prepared.sessions) * (upper-lower).total_seconds()/86400
        rules = {'every_low': np.ones(mask.sum(),dtype=bool),
                 'abrupt_only': events.loc[mask,'abrupt'].to_numpy(dtype=bool),
                 'zero_first_window': x.loc[mask,'is_zero'].to_numpy(dtype=bool),
                 'wait_60min_confirmation': y.copy()}
        for name, alerts in rules.items():
            metric_rows.append(dict(split=split,model=name,policy='rule',threshold=np.nan,
                **classification_metrics(y,alerts,station_days,60 if name.startswith('wait_') else 15)))
        for name in fitted:
            for policy, threshold in policies[name].items():
                score=scores[name][mask]
                metric_rows.append(dict(split=split,model=name,policy=policy,threshold=threshold,
                    **classification_metrics(y,score>=threshold,station_days,score=score)))
    metrics=pd.DataFrame(metric_rows)
    predictions=events[['station_id','start','prediction_time','period','target','label_available_at','eligible']].copy()
    for name in scores:predictions[f'probability_{name}']=scores[name]
    coverage=[]
    for period in ['train','october']:
        mask=events.period.eq(period)
        row=dict(period=period,candidates=int(mask.sum()),labelled=int((mask&events.eligible).sum()))
        row['unknown_or_boundary']=row['candidates']-row['labelled']
        for name in fitted:
            threshold=policies[name]['max_f2']
            row[f'{name}_unlabelled_alerts']=int((mask&~events.eligible&(scores[name]>=threshold)).sum())
        coverage.append(row)
    metadata=dict(target='load < 30% historical mean for >=60 min; decision after 15 min',
        features=FEATURES, selected_model=chosen_model, selection='maximum September AP',
        threshold_selection='September max F2; additionally precision>=.60 with >=50 alerts if feasible',
        thresholds=policies, train_end=str(prepared.train_end),validation_end=str(prepared.validation_end),
        station_ids=sorted(prepared.sessions), train_prior=train_prior,
        inner_train_end=str(cutoff), test_used=False, python=sys.version.split()[0],
        sklearn=version('scikit-learn'), station_days_october=len(prepared.sessions)*31)
    for name, table in [('metrics_october',metrics),('model_diagnostics',diagnostics),
                         ('thresholds_september',pd.DataFrame(threshold_rows)),('coverage',pd.DataFrame(coverage))]:
        table.to_csv(output_dir/f'{name}.csv',index=False)
    predictions.to_parquet(output_dir/'predictions.parquet',index=False)
    x.to_parquet(output_dir/'causal_features.parquet',index=False)
    with (output_dir/'config.json').open('w',encoding='utf-8') as file:
        json.dump(metadata,file,ensure_ascii=False,indent=2)
    joblib.dump({'models':fitted,'metadata':metadata},output_dir/'models.joblib')
    return dict(metrics=metrics,diagnostics=diagnostics,coverage=pd.DataFrame(coverage),
                predictions=predictions,features=x,metadata=metadata)
