"""Прогноз после первого или второго низкого окна на одной когорте."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from .context_features import device_features
from .early_baseline import classification_metrics, label_events, make_features, models
from .early_features import budget_threshold, event_history, load_trajectory
from .start_pause import start_pause_features


def _second_window(events, traces):
    """Доступность решения определяется только двумя закрытыми окнами."""
    updates = []
    for station, rows in events.groupby('station_id'):
        trace = traces[station]
        first = rows.start_index.to_numpy()
        second = first + 1
        inside = second < len(trace['load'])
        first, second = first[inside], second[inside]
        candidate = trace['low'][second]
        first, second = first[candidate], second[candidate]
        index = rows.index[inside][candidate]
        load, reference = trace['load'], trace['reference']
        ratio = load[second] / reference[second]
        updates.append(pd.DataFrame({
            'second_load': np.log1p(load[second]),
            'second_ratio': ratio,
            'second_ratio_change': ratio - load[first] / reference[first],
            'second_load_change': load[second] - load[first],
            'second_zero': load[second] <= 1e-8,
        }, index=index))
    return pd.concat(updates)


def reassessment_features(prepared, episodes, traces):
    """Общая сборка признаков для разработки и финального применения."""
    events = label_events(episodes, prepared)
    second = _second_window(events, traces)
    survivors = events.index.isin(second.index)
    shifted = events.loc[second.index].copy()
    shifted['start_index'] += 1
    shifted.index = shifted.index + len(events)
    counts = device_features(pd.concat([events, shifted]), traces, prepared)
    device_now = counts.loc[events.index]
    device_second = counts.loc[shifted.index].set_axis(second.index)
    second['second_devices'] = device_second.devices_current
    second['second_devices_change'] = device_second.devices_current - device_now.loc[second.index, 'devices_current']
    second['second_devices_vs_norm'] = device_second.devices_vs_expected
    base = make_features(events, traces, prepared)
    first_features = pd.concat([base, load_trajectory(events, traces, prepared),
                                event_history(events), device_now], axis=1)
    second_features = first_features.join(second).loc[second.index].reindex(events.index)
    return events, first_features, second_features, survivors, device_now, len(base.columns)


def compare_reassessment(prepared, episodes, traces, false_budget=329, *,
                         return_predictions=False, include_start_pause=False):
    """Фиксирует пороги на сентябре и сравнивает решения по всему октябрю."""
    if prepared.observation_end > prepared.validation_end:
        raise ValueError('Обрежьте наблюдение до ноября через development_only().')
    events, first_features, second_features, survivors, device_now, base_count = reassessment_features(
        prepared, episodes, traces)
    september_start = pd.Timestamp('2014-09-01')
    previous_months = events.prediction_time.lt(september_start) & events.label_available_at.le(september_start)
    train = events.period.eq('train') & events.eligible
    september = train & events.start.ge(september_start)
    october = events.period.eq('october') & events.eligible
    y = events.target.fillna(False).to_numpy(dtype=bool)
    assert survivors[y & events.eligible].all()
    days_sep = len(prepared.sessions) * (prepared.train_end - september_start).days
    days_oct = len(prepared.sessions) * (prepared.validation_end - prepared.train_end).days
    budget_sep = false_budget * days_sep // days_oct
    y_oct = y[october]
    viable_oct = survivors[october]
    if return_predictions:
        detail = events.loc[september | october, [
            'station_id', 'start', 'target', 'duration_minutes', 'expected_at_onset'
        ]].copy()
        detail['split'] = np.where(september.loc[detail.index], 'september', 'october')
        detail['expected_devices'] = np.expm1(device_now.loc[detail.index, 'devices_expected'])
        assert not detail.duplicated(['station_id', 'start']).any()
    records = [{
        'model': 'alert_every_second_low', 'policy': 'rule', 'threshold': np.nan,
        **classification_metrics(y_oct, viable_oct, days_oct, delay=30),
    }]
    features_by_delay = [(15, first_features, np.ones(len(events), dtype=bool)),
                         (30, second_features, survivors)]
    with threadpool_limits(limits=4):
        for delay, features, viable in features_by_delay:
            if include_start_pause:
                features = features.join(start_pause_features(events, prepared, delay))
            decision_time = events.start + pd.Timedelta(minutes=delay)
            inner = previous_months & viable & decision_time.lt(september_start)
            sep = september & viable & decision_time.lt(prepared.train_end)
            fit = train & viable & decision_time.lt(prepared.train_end)
            evaluate = october & viable & decision_time.lt(prepared.validation_end)
            model = models(features.columns[base_count:])['logistic']
            model.fit(features.loc[inner], y[inner])
            sep_score = model.predict_proba(features.loc[sep])[:, 1]
            fixed_threshold = budget_threshold(y[sep], sep_score, budget_sep)
            model.fit(features.loc[fit], y[fit])
            scores = np.zeros(october.sum())
            active = evaluate[october].to_numpy(dtype=bool)
            scores[active] = model.predict_proba(features.loc[evaluate])[:, 1]
            if return_predictions:
                detail.loc[events.index[sep], f'score{delay}'] = sep_score
                detail.loc[events.index[evaluate], f'score{delay}'] = scores[active]
            if delay == 15:
                # Тот же прогноз первого окна, но сигнал разрешён только после второго.
                sep_active = survivors[sep]
                gated_scores = np.where(viable_oct, scores, 0)
                gated_fixed = budget_threshold(y[sep][sep_active], sep_score[sep_active], budget_sep)
                gated_matched = budget_threshold(y_oct[viable_oct], scores[viable_oct], false_budget)
                for policy, threshold in [('september_budget', gated_fixed),
                                          ('october_matched_diagnostic', gated_matched)]:
                    records.append({
                        'model': 'wait_30min_use_15min_score', 'policy': policy, 'threshold': threshold,
                        'september_ap_on_candidates': average_precision_score(y[sep][sep_active], sep_score[sep_active]),
                        'october_ap_on_candidates': average_precision_score(y_oct[viable_oct], scores[viable_oct]),
                        'october_candidates': int(viable_oct.sum()),
                        **classification_metrics(y_oct, viable_oct & (scores >= threshold),
                                                 days_oct, delay=30, score=gated_scores),
                    })
            matched_threshold = budget_threshold(y_oct[active], scores[active], false_budget)
            for name, threshold in [('september_budget', fixed_threshold),
                                    ('october_matched_diagnostic', matched_threshold)]:
                records.append({
                    'model': f'logistic_{delay}min', 'policy': name, 'threshold': threshold,
                    'september_ap_on_candidates': average_precision_score(y[sep], sep_score),
                    'october_ap_on_candidates': average_precision_score(y_oct[active], scores[active]),
                    'october_candidates': int(active.sum()),
                    **classification_metrics(y_oct, active & (scores >= threshold),
                                             days_oct, delay=delay, score=scores),
                })
    metrics = pd.DataFrame(records)
    return (metrics, detail) if return_predictions else metrics
