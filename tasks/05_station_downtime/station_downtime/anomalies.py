"""Описательное сравнение кандидатов: ноль, резкое и устойчивое снижение.

Пороги задаются до сравнения периодов. Будущая длительность используется
только для описания исхода, а не для ранних признаков или момента сигнала.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .pipeline import SECOND, historical_reference, mean_activity


@dataclass(frozen=True)
class AnomalyRules:
    low_fraction: float = .30
    drop_fraction: float = .20
    persistence_minutes: int = 60
    minimum_expected: float = 1.
    minimum_active_fraction: float = .80


def runs(mask):
    changes = np.diff(np.r_[False, np.asarray(mask, dtype=bool), False].astype('int8'))
    return np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)


def onset_abrupt(load, reference, rules):
    """Падение ≥80% за одно окно после достаточно высокого предыдущего окна."""
    previous = np.r_[np.nan, load[:-1]]
    previous_reference = np.r_[np.nan, reference[:-1]]
    return ((previous >= rules.minimum_expected)
            & (previous >= .8 * previous_reference)
            & (load <= rules.drop_fraction * previous)
            & (load < rules.low_fraction * reference))


def compare_anomalies(prepared, rules=AnomalyRules()):
    """Одинаковая сетка 15 мин и когорта; точные нулевые границы — отдельно.

    Норма — среднее того же слота и типа дня за предыдущие 28 дней, ≥7
    пригодных наблюдений. Внутри эпизода контекст не должен заново проходить
    фильтр активности: это не разрывает событие искусственно на границе ночи.
    """
    edges = prepared.edges
    times = pd.to_datetime(edges[:-1])
    weekend = pd.date_range(prepared.observation_start, prepared.observation_end,
                            freq='D', inclusive='left').dayofweek >= 5
    parts, traces = [], {}
    for station, (starts, ends) in prepared.sessions.items():
        load = mean_activity(starts, ends, edges)
        reference = historical_reference(np.where(prepared.network_usable, load, np.nan), 96, weekend)
        active = historical_reference(np.where(prepared.network_usable, (load > 1e-8).astype(float), np.nan), 96, weekend)
        available = prepared.network_usable & np.isfinite(reference) & (reference > 0)
        context = (reference >= rules.minimum_expected) & (active >= rules.minimum_active_fraction)
        low = available & (load < rules.low_fraction * reference)
        zero = available & (load <= 1e-8)
        abrupt = onset_abrupt(load, reference, rules)
        traces[station] = dict(load=load, reference=reference, active_fraction=active,
                               available=available, context=context, low=low,
                               zero=zero, abrupt=abrupt)
        for definition, mask in [('zero', zero), ('low', low)]:
            begin, finish = runs(mask)
            for b, e in zip(begin, finish):
                # Начало после неизвестного окна нельзя считать наблюдаемым.
                if b == 0 or not available[b - 1] or not context[b]:
                    continue
                censored = e == len(load) or not available[e]
                observed_minutes = (e - b) * 15
                confirmed = not censored
                part = load[b:e]
                minutes = times[b].hour * 60 + times[b].minute
                near_logging = min(abs(minutes - 420), abs(minutes - 1380)) <= 15
                row = dict(station_id=station, definition=definition,
                    start=times[b], end=pd.Timestamp(edges[e]), start_index=b, end_index=e,
                    right_censored=censored, duration_minutes=observed_minutes if confirmed else np.nan,
                    observed_minutes=observed_minutes, expected_at_onset=reference[b],
                    previous_load=load[b-1], onset_load=load[b],
                    minimum_ratio=float(np.min(part / reference[b:e])),
                    zero_window_fraction=float(np.mean(part <= 1e-8)),
                    abrupt=bool(abrupt[b]), sustained=bool(observed_minutes >= rules.persistence_minutes),
                    night_start=bool(times[b].hour >= 23 or times[b].hour < 7),
                    near_logging=bool(near_logging),
                    detection_time=times[b] + pd.Timedelta(minutes=15),
                    period=('train' if times[b] < prepared.train_end else
                            'october' if times[b] < prepared.validation_end else 'november'))
                parts.append(row)
    episodes = pd.DataFrame(parts)
    summaries = []
    for period in ['train', 'october']:
        lower = prepared.observation_start if period == 'train' else prepared.train_end
        upper = prepared.train_end if period == 'train' else prepared.validation_end
        mask_time = (times >= lower) & (times < upper)
        exposure = sum(np.sum(t['available'] & t['context'] & mask_time) for t in traces.values()) / 96
        for name in ['zero', 'abrupt', 'sustained']:
            selected = episodes.period.eq(period)
            selected &= episodes.definition.eq('zero' if name == 'zero' else 'low')
            if name != 'zero':
                selected &= episodes[name]
            rows = episodes.loc[selected]
            # Не переносим будущую длительность из октября в train-итог.
            # Восстановление по сетке известно после закрытия первого
            # нормального окна, а не в момент его начала.
            completed = rows.loc[~rows.right_censored & rows.end.add(pd.Timedelta(minutes=15)).le(upper)]
            summaries.append(dict(period=period, definition=name, candidates=len(rows),
                completed=len(completed), censored_or_cross_boundary=len(rows)-len(completed),
                mean_minutes=completed.duration_minutes.mean(),
                p90_minutes=completed.duration_minutes.quantile(.9),
                share_ge_60=completed.duration_minutes.ge(60).mean(),
                share_ge_180=completed.duration_minutes.ge(180).mean(),
                night_start_fraction=rows.night_start.mean(),
                logging_start_fraction=rows.near_logging.mean(),
                no_zero_window_fraction=rows.zero_window_fraction.eq(0).mean(),
                candidates_per_100_station_days=100*len(rows)/exposure,
                eligible_station_days=exposure))
    return episodes, pd.DataFrame(summaries), traces


def overlap_table(episodes, persistence_minutes=60):
    """Категории пересекаются: таблица флагов для всех низких эпизодов."""
    low = episodes.loc[episodes.definition.eq('low')].copy()
    low['has_zero_window'] = low.zero_window_fraction.gt(0)
    low['sustained'] = low.observed_minutes.ge(persistence_minutes)
    return low.groupby(['period', 'has_zero_window', 'abrupt', 'sustained']).size().rename('episodes').reset_index()
