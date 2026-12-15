"""Пауза в регистрации стартов, пока продолжаются сессии до начала снижения."""

import numpy as np
import pandas as pd

from .pipeline import SECOND, historical_reference


def _older_active_counts(starts, ends, edges, windows):
    """Сессии, начавшиеся до первого окна и активные перед закрытием последнего."""
    valid = ends > starts
    onsets, decisions = edges[:-windows], edges[windows:]
    first = np.searchsorted(onsets, starts[valid], side='right')
    stop = np.searchsorted(decisions, ends[valid], side='right')
    contributes = first < stop
    size = len(onsets) + 1
    delta = (np.bincount(first[contributes], minlength=size)
             - np.bincount(stop[contributes], minlength=size))
    return delta.cumsum()[:-1]


def start_pause_features(events, prepared, delay):
    edges = prepared.edges
    slots = len(edges) - 1
    windows = delay // 15
    weekend = pd.date_range(prepared.observation_start, prepared.observation_end,
                            inclusive='left').dayofweek >= 5
    # Не трактуем интервалы с плохой регистрацией как наблюдаемую тишину.
    closed_valid = prepared.network_usable
    last_unknown_end = np.maximum.accumulate(
        np.where(closed_valid, edges[0], edges[1:])
    )
    parts = []
    for station, rows in events.groupby('station_id'):
        starts, ends = prepared.sessions[station]
        ordered = np.sort(starts)
        seen = np.searchsorted(ordered, edges[1:], side='left')
        last_start = np.where(seen > 0, ordered[np.maximum(seen - 1, 0)], edges[0])
        known_since = np.maximum(last_start, last_unknown_end)
        pause = np.minimum((edges[1:] - known_since) / (60 * SECOND), 60.)
        expected = historical_reference(np.where(closed_valid, pause, np.nan), 96, weekend)
        old_count = _older_active_counts(starts, ends, edges, windows)

        onset = rows.start_index.to_numpy()
        usable = onset + windows <= slots
        indices = rows.index[usable]
        onset = onset[usable]
        close = onset + windows - 1
        old = old_count[onset]
        gap = pause[close]
        normal_gap = expected[close]
        no_starts = seen[close] == np.searchsorted(ordered, edges[onset], side='left')
        intact = last_unknown_end[close] <= edges[onset]
        parts.append(pd.DataFrame({
            'start_pause_log_minutes': np.log1p(gap),
            'start_pause_of_historical_mean': gap / (1. + normal_gap),
            'pre_onset_active_sessions': np.log1p(old),
            'start_pause_with_old_sessions': np.where(old > 0, np.log1p(gap), 0.),
            'no_starts_during_low_with_old_sessions': (intact & no_starts & (old > 0)).astype(float),
        }, index=indices))
    return pd.concat(parts).reindex(events.index)
