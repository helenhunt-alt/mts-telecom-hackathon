"""Сравнение двух групп признаков при одинаковой цели и моделях."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from .early_baseline import classification_metrics, label_events, make_features, models
from .pipeline import mean_activity, timestamp_ns


def load_trajectory(events, traces, prepared):
    """Первое низкое окно и четыре предыдущих. Пропуски не считаем нулями."""
    parts = []
    for station, rows in events.groupby('station_id'):
        trace = traces[station]
        bins = rows.start_index.to_numpy()[:, None] - np.arange(5)
        safe = np.maximum(bins, 0)
        usable = (bins >= 0) & trace['available'][safe]
        load, expected = trace['load'][safe], trace['reference'][safe]
        ratio = np.divide(load, expected, out=np.full_like(load, np.nan), where=usable)
        starts, ends = prepared.sessions[station]
        columns = {}
        for lag in (2, 3, 4):
            columns[f'load_ratio_lag{lag}'] = ratio[:, lag]
        for name, times in [('starts', starts), ('ends', ends)]:
            counts = np.diff(np.searchsorted(np.sort(times), prepared.edges, side='left'))
            for lag in range(5):
                columns[f'{name}_lag{lag}'] = np.where(
                    usable[:, lag], np.log1p(counts[safe[:, lag]]), np.nan
                )
        columns['ratio_change_before_drop'] = ratio[:, 1] - ratio[:, 4]
        parts.append(pd.DataFrame(columns, index=rows.index))
    return pd.concat(parts).reindex(events.index)


def _past_counts(query, times, positive, lookback_ns):
    order = np.argsort(times)
    times = times[order]
    cumulative = np.r_[0, np.cumsum(positive[order], dtype='int64')]
    # Совпадающие с прогнозом отметки консервативно не учитываются.
    right = np.searchsorted(times, query, side='left')
    left = np.searchsorted(times, query - lookback_ns, side='left')
    return right - left, cumulative[right] - cumulative[left]


def event_history(events):
    """Известные на момент решения исходы за 28 дней, по станции и времени суток."""
    query = timestamp_ns(events.prediction_time)
    known = events.label_available_at.notna() & events.target.notna()
    known_times = timestamp_ns(events.label_available_at)
    positive = events.target.fillna(False).to_numpy(dtype=bool)
    lookback = pd.Timedelta(days=28).value
    counts, hits = _past_counts(query, known_times[known], positive[known], lookback)
    # Псевдонаблюдения защищают от крайних оценок в первые дни.
    global_rate = (hits + 3) / (counts + 10)
    result = pd.DataFrame({'history_global_rate': global_rate}, index=events.index)
    for keys, label in [([events.station_id], 'station'),
                        ([events.station_id, events.start.dt.hour // 6], 'station_time')]:
        for indices in events.groupby(keys).indices.values():
            available = indices[known.to_numpy()[indices]]
            counts, hits = _past_counts(
                query[indices], known_times[available], positive[available], lookback
            )
            result.loc[events.index[indices], f'history_{label}_count'] = np.log1p(counts)
            result.loc[events.index[indices], f'history_{label}_rate'] = (
                (hits + 20 * global_rate[indices]) / (counts + 20)
            )
    return result


def five_minute_edges(prepared):
    step = (prepared.edges[1] - prepared.edges[0]) // 3
    return prepared.edges[0] + np.arange(3 * (len(prepared.edges) - 1) + 1) * step


def fine_trajectory(events, traces, prepared):
    """Двенадцать закрытых отрезков: 45 мин до начала и первое низкое окно."""
    edges = five_minute_edges(prepared)
    parts = []
    for station, rows in events.groupby('station_id'):
        starts, ends = prepared.sessions[station]
        bins = 3 * (rows.start_index.to_numpy()[:, None] + 1) + np.arange(-12, 0)
        safe = np.maximum(bins, 0)
        usable = (bins >= 0) & traces[station]['available'][safe // 3]
        load = np.where(usable, mean_activity(starts, ends, edges)[safe], np.nan)
        changes = load[:, :-1] - load[:, 1:]
        # Сводки требуют полного часа. Отдельные отсчёты остаются доступны.
        max_drop = np.maximum(0, np.max(changes, axis=1))
        total_drop = np.maximum(0, load[:, 0] - load[:, -1])
        gross_drop = np.maximum(changes, 0).sum(axis=1)
        columns = {
            'fine_max_drop': max_drop,
            'fine_net_drop': total_drop,
            'fine_drop_concentration': max_drop / np.maximum(gross_drop, 1e-8),
            'fine_declining_fraction': np.where(
                np.isfinite(gross_drop), (changes > 1e-8).mean(axis=1), np.nan
            ),
        }
        sources = {'load': load}
        for name, times in [('starts', starts), ('ends', ends)]:
            counts = np.diff(np.searchsorted(np.sort(times), edges, side='left'))
            sources[name] = np.where(usable, counts[safe], np.nan)
        for name, values in sources.items():
            for position in range(12):
                columns[f'fine_{name}_{position + 1:02}'] = np.log1p(values[:, position])
        parts.append(pd.DataFrame(columns, index=rows.index))
    return pd.concat(parts).reindex(events.index)


def budget_threshold(y, score, max_false):
    """Максимальный охват в бюджете ложных сигналов, одинаковые баллы неделимы."""
    order = np.argsort(-score, kind='stable')
    ordered = score[order]
    last = np.r_[np.flatnonzero(ordered[:-1] != ordered[1:]), len(ordered) - 1]
    false = (~y[order]).cumsum()[last]
    feasible = last[false <= max_false]
    return float(ordered[feasible[-1]]) if len(feasible) else float('inf')


def compare_feature_groups(prepared, episodes, traces, false_budget=329, *,
                           fine_only=False, additional_groups=None, return_scores=False):
    """Полный факторный опыт на двух прежних моделях, без новых семейств."""
    if prepared.observation_end > prepared.validation_end:
        raise ValueError('Обрежьте наблюдение до ноября через development_only().')
    events = label_events(episodes, prepared)
    base = make_features(events, traces, prepared)
    trajectory = load_trajectory(events, traces, prepared)
    history = event_history(events)
    configs = {'base': [], 'trajectory': [trajectory], 'history': [history],
               'both': [trajectory, history]}
    if fine_only:
        configs = {'both': configs['both'],
                   'both_plus_5m': [trajectory, history, fine_trajectory(events, traces, prepared)]}
    if additional_groups is not None:
        current = [trajectory, history]
        configs = {'both': current, **{
            name: [*current, *extras] for name, extras in additional_groups.items()
        }}
    september_start = pd.Timestamp('2014-09-01')
    before_september = (events.prediction_time.lt(september_start)
                        & events.label_available_at.le(september_start))
    train = events.period.eq('train') & events.eligible
    september = train & events.start.ge(september_start)
    october = events.period.eq('october') & events.eligible
    days_sep = len(prepared.sessions) * (prepared.train_end - september_start).days
    days_oct = len(prepared.sessions) * (prepared.validation_end - prepared.train_end).days
    budget_sep = false_budget * days_sep // days_oct
    y = events.target.fillna(False).to_numpy(dtype=bool)
    rows = []
    if return_scores:
        predictions = events.loc[october, ['station_id', 'prediction_time']].copy()
        predictions['target'] = y[october]
    with threadpool_limits(limits=4):
        for group, extras in configs.items():
            features = pd.concat([base, *extras], axis=1)
            extra_columns = features.columns[len(base.columns):]
            candidates = models(extra_columns)
            if fine_only or additional_groups is not None:
                candidates = {'logistic': candidates['logistic']}
            for name, model in candidates.items():
                model.fit(features.loc[before_september], y[before_september])
                sep_score = model.predict_proba(features.loc[september])[:, 1]
                threshold = budget_threshold(y[september], sep_score, budget_sep)
                sep = classification_metrics(y[september], sep_score >= threshold, days_sep, score=sep_score)
                model.fit(features.loc[train], y[train])
                oct_score = model.predict_proba(features.loc[october])[:, 1]
                if return_scores:
                    predictions[f'{group}_{name}'] = oct_score
                for policy, value in [
                    ('september_budget', threshold),
                    ('october_matched_diagnostic', budget_threshold(y[october], oct_score, false_budget)),
                ]:
                    metric = classification_metrics(y[october], oct_score >= value, days_oct, score=oct_score)
                    rows.append(dict(group=group, model=name, policy=policy, threshold=value,
                                     september_budget=budget_sep, september_ap=sep['ap'],
                                     september_true=sep['true_alerts'], september_false=sep['false_alerts'], **metric))
    metrics = pd.DataFrame(rows)
    return (metrics, predictions) if return_scores else metrics
