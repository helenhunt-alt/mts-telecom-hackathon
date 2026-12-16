"""Дополнительные признаки точных событий, доступные в момент прогноза."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .pipeline import (
    BASE_FEATURES, FEATURES, SECOND, PreparedData, add_causal_history,
)

CALENDAR_FEATURES = [
    "station_code", "second", "minute_of_day", "hour_sin", "hour_cos",
    "minutes_to_0700", "minutes_to_2300", "minutes_to_midnight",
]
RECENT_FEATURES = [
    "activity_trailing_5m", "activity_trailing_15m", "activity_trailing_60m",
    "starts_trailing_5m", "starts_trailing_15m", "ends_trailing_15m",
    "mean_finished_duration_15m", "finished_at_onset", "activity_run_hours",
    "recent_gap_p90", "last_gap_hours", "recent_long_fraction",
]


def development_only(prepared: PreparedData) -> PreparedData:
    """Обрезает наблюдение концом октября до построения событий и признаков."""
    cutoff = prepared.validation_end.value
    quality_count = int(np.searchsorted(prepared.edges, cutoff))
    sessions = {}
    for station, (starts, ends) in prepared.sessions.items():
        mask = starts < cutoff
        sessions[station] = (starts[mask], np.minimum(ends[mask], cutoff))
    return replace(
        prepared, sessions=sessions, observation_end=prepared.validation_end,
        edges=prepared.edges[:quality_count + 1],
        network_usable=prepared.network_usable[:quality_count],
        network_starts=prepared.network_starts[:quality_count],
    )


def _session_integral(starts, ends, query):
    """Интеграл числа активных сессий до произвольных временных меток."""
    origin = min(int(query.min()), int(starts.min()))
    query_seconds = (query - origin) / SECOND

    def contribution(events):
        values = np.sort((events - origin) / SECOND)
        prefix = np.r_[0., values.cumsum()]
        count = np.searchsorted(values, query_seconds, side="left")
        return query_seconds * count - prefix[count]

    return contribution(starts) - contribution(ends)


def add_exact_features(events: pd.DataFrame, prepared: PreparedData):
    """Использует только события с временными метками ≤ текущему прогнозу.

    Будущие окончания незавершённых сессий не дают вклада в текущий интеграл
    и не попадают в статистики завершённых сессий.
    """
    result = events.copy()
    codes = {station: code for code, station in enumerate(sorted(prepared.sessions))}
    result["station_code"] = result.station_id.map(codes).astype("float64")
    times = result.prediction_time
    result["hour"] = times.dt.hour
    result["minute"] = times.dt.minute
    result["dow"] = times.dt.dayofweek
    result["is_weekend"] = times.dt.dayofweek >= 5
    seconds = times.dt.hour * 3600 + times.dt.minute * 60 + times.dt.second
    result["second"] = times.dt.second
    result["minute_of_day"] = seconds / 60
    result["hour_sin"] = np.sin(2 * np.pi * seconds / 86400)
    result["hour_cos"] = np.cos(2 * np.pi * seconds / 86400)
    for name, anchor in [("minutes_to_0700", 7 * 3600), ("minutes_to_2300", 23 * 3600),
                         ("minutes_to_midnight", 0)]:
        result[name] = ((anchor - seconds) % 86400) / 60

    for station, rows in result.groupby("station_id", sort=False):
        query = rows.prediction_time.to_numpy(dtype="datetime64[ns]").view("int64")
        starts, ends = prepared.sessions[int(station)]
        positive = ends > starts
        starts, ends = starts[positive], ends[positive]
        integral_now = _session_integral(starts, ends, query)
        sorted_starts, sorted_ends = np.sort(starts), np.sort(ends)
        for minutes in (5, 15, 60):
            since = query - minutes * 60 * SECOND
            activity = (integral_now - _session_integral(starts, ends, since)) / (minutes * 60)
            result.loc[rows.index, f"activity_trailing_{minutes}m"] = np.maximum(0, activity)
            if minutes in (5, 15):
                count = np.searchsorted(sorted_starts, query, side="left") - np.searchsorted(sorted_starts, since, side="left")
                result.loc[rows.index, f"starts_trailing_{minutes}m"] = count
        since = query - 900 * SECOND
        before = np.searchsorted(sorted_ends, since, side="left")
        now = np.searchsorted(sorted_ends, query, side="right")
        count = now - before
        order = np.argsort(ends, kind="stable")
        duration_prefix = np.r_[0., np.cumsum((ends[order] - starts[order]) / SECOND)]
        mean_duration = np.divide(duration_prefix[now] - duration_prefix[before], count,
                                  out=np.full(len(query), np.nan), where=count > 0)
        result.loc[rows.index, "ends_trailing_15m"] = count
        result.loc[rows.index, "mean_finished_duration_15m"] = mean_duration
        onset = rows.get("event_start", rows.prediction_time).to_numpy(dtype="datetime64[ns]").view("int64")
        result.loc[rows.index, "finished_at_onset"] = (
            np.searchsorted(sorted_ends, onset, side="right") - np.searchsorted(sorted_ends, onset, side="left"))
        # Начало непосредственно предшествующего непрерывного активного блока.
        order = np.argsort(starts, kind="stable")
        covered = np.maximum.accumulate(ends[order])
        block_first = np.r_[0, np.flatnonzero(starts[order][1:] > covered[:-1]) + 1]
        block_last = np.r_[block_first[1:] - 1, len(order) - 1]
        block_starts, block_ends = starts[order][block_first], covered[block_last]
        previous = np.searchsorted(block_ends, onset, side="right") - 1
        run = np.full(len(rows), np.nan)
        valid = previous >= 0
        run[valid] = (onset[valid] - block_starts[previous[valid]]) / (3600 * SECOND)
        result.loc[rows.index, "activity_run_hours"] = run

        lookup = rows[["prediction_time"]].sort_values("prediction_time").copy()
        lookup["prediction_time"] = lookup.prediction_time.astype("datetime64[ns]")
        lookup["_row"] = lookup.index
        for label_time, target, columns in [
            ("duration_available_at", "duration_hours", ["recent_gap_p90", "last_gap_hours"]),
            ("long_available_at", "target_long", ["recent_long_fraction"]),
        ]:
            past_rows = result.loc[rows.index]
            past_rows = past_rows.loc[past_rows[label_time].notna()].sort_values(label_time)
            if past_rows.empty:
                continue
            value = pd.Series(past_rows[target].to_numpy(dtype=float))
            history = pd.DataFrame({"available_at": past_rows[label_time].to_numpy(dtype="datetime64[ns]")})
            if target == "duration_hours":
                history[columns[0]] = value.rolling(50, min_periods=5).quantile(.9)
                history[columns[1]] = value
            else:
                history[columns[0]] = (value.rolling(50, min_periods=1).sum() + 1) / (value.rolling(50, min_periods=1).count() + 50)
            joined = pd.merge_asof(lookup, history, left_on="prediction_time", right_on="available_at", allow_exact_matches=False)
            result.loc[joined._row, columns] = joined[columns].to_numpy()
    return result


def landmark_events(events: pd.DataFrame, delay_minutes: float):
    """Отдельный режим решения после наблюдения сохраняющегося нуля.

    Граница самого эпизода и бинарная цель полной длительности сохраняются.
    Числовая цель — остаток от нового момента решения до восстановления.
    """
    delay_hours = delay_minutes / 60
    remaining = events.loc[events.observed_hours > delay_hours].copy()
    remaining["event_start"] = remaining.prediction_time
    remaining["prediction_time"] = remaining.prediction_time + pd.Timedelta(minutes=delay_minutes)
    remaining["total_duration_hours"] = remaining.duration_hours
    remaining["duration_hours"] = remaining.duration_hours - delay_hours
    remaining = remaining.drop(columns=[column for column in FEATURES if column not in BASE_FEATURES], errors="ignore")
    # История длительности здесь означает остаток в таком же режиме задержки.
    return add_causal_history(remaining)
