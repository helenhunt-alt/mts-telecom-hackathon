"""Контекст снижения: число устройств и изменчивость нагрузки в прошлом."""

import numpy as np
import pandas as pd

from .pipeline import historical_reference, timestamp_ns


def distinct_devices(devices, starts, ends, edges):
    """Число устройств с положительным пересечением с каждым окном."""
    origin, step = edges[0], edges[1] - edges[0]
    count = len(edges) - 1
    valid = (ends > starts) & (ends > origin) & (starts < edges[-1])
    codes = pd.factorize(devices[valid])[0]
    first = np.clip((starts[valid] - origin) // step, 0, count)
    last = np.clip(-((origin - ends[valid]) // step), 0, count)
    if not len(first):
        return np.zeros(count, dtype=int)
    order = np.lexsort((first, codes))
    codes, first, last = codes[order], first[order], last[order]
    covered = pd.Series(last).groupby(codes, sort=False).cummax().to_numpy()
    # В каждом окне устройство учитывается один раз, даже с несколькими сессиями.
    previous = np.r_[0, covered[:-1]]
    previous[np.r_[True, codes[1:] != codes[:-1]]] = 0
    first = np.maximum(first, previous)
    contributes = first < last
    changes = (np.bincount(first[contributes], minlength=count + 1)
               - np.bincount(last[contributes], minlength=count + 1))
    return changes.cumsum()[:-1]


def device_features(events, traces, prepared):
    """В признаках только агрегированные количества, без идентификаторов устройств."""
    raw = pd.read_parquet(prepared.source_path, columns=['station_id', 'device_id', 'start_time', 'end_time'])
    raw = raw.loc[raw.station_id.isin(prepared.sessions) & raw.device_id.notna()
                  & raw.start_time.lt(prepared.observation_end)]
    sessions = raw.groupby('station_id', sort=False)
    weekend = pd.date_range(prepared.observation_start, prepared.observation_end,
                            inclusive='left').dayofweek >= 5
    parts = []
    for station, rows in events.groupby('station_id'):
        source = sessions.get_group(station)
        count = distinct_devices(source.device_id.to_numpy(), timestamp_ns(source.start_time),
                                 timestamp_ns(source.end_time), prepared.edges)
        trace = traces[station]
        history = historical_reference(np.where(prepared.network_usable, count, np.nan), 96, weekend)
        b = rows.start_index.to_numpy()
        preceding = b[:, None] - np.arange(1, 5)
        safe = np.maximum(preceding, 0)
        usable = (preceding >= 0) & trace['available'][safe]
        previous_hour = np.where(usable, count[safe], np.nan).mean(axis=1, where=usable)
        parts.append(pd.DataFrame({
            'devices_current': np.log1p(count[b]),
            'devices_previous': np.log1p(count[b-1]),
            'devices_previous_hour': np.log1p(previous_hour),
            'devices_expected': np.log1p(history[b]),
            'devices_vs_expected': count[b] / np.maximum(history[b], 1),
            'devices_vs_previous': count[b] / np.maximum(count[b-1], 1),
            'load_per_present_device': trace['load'][b] / np.maximum(count[b], 1),
        }, index=rows.index))
    return pd.concat(parts).reindex(events.index)


def variability_features(events, traces, prepared):
    """Сравнение с тем же слотом и типом дня за предыдущие 28 дней."""
    times = pd.to_datetime(prepared.edges[:-1])
    weekend = times.dayofweek.to_numpy() >= 5
    parts = []
    for station, rows in events.groupby('station_id'):
        trace = traces[station]
        b = rows.start_index.to_numpy()
        historical = b[:, None] - 96 * np.arange(1, 29)
        safe = np.maximum(historical, 0)
        valid = ((historical >= 0) & prepared.network_usable[safe]
                 & (weekend[safe] == weekend[b, None]))
        values = np.where(valid, trace['load'][safe], 0.)
        n = valid.sum(axis=1)
        expected = trace['reference'][b]
        variance = (np.where(valid, (values - expected[:, None]) ** 2, 0.).sum(axis=1)
                    / np.maximum(n, 1))
        sd = np.sqrt(variance)
        low = (valid & (values < .30 * expected[:, None])).sum(axis=1)
        as_low_as_now = (valid & (values <= trace['load'][b, None] + 1e-8)).sum(axis=1)
        known = n >= 7
        parts.append(pd.DataFrame({
            'historical_load_relative_sd': np.where(known, sd / expected, np.nan),
            'historical_load_gap_in_sd': np.where(known, (expected - trace['load'][b]) / (sd + .1), np.nan),
            'historical_low_rate': np.where(known, (low + 1) / (n + 2), np.nan),
            'historical_as_low_rate': np.where(known, (as_low_as_now + 1) / (n + 2), np.nan),
            'historical_window_count': n,
        }, index=rows.index))
    return pd.concat(parts).reindex(events.index)
