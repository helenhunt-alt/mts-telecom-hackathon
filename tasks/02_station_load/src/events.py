"""Расчёт событийных характеристик базовых станций."""

import numpy as np
import pandas as pd


def count_station_events(
    event_times: pd.Series,
    event_station_ids: pd.Series,
    station_index: pd.Index,
    interval_boundaries: pd.DatetimeIndex,
) -> np.ndarray:
    """Подсчитывает события по станциям и временным интервалам.

    Учитывает события с известным идентификатором станции,
    попадающие в полуоткрытый период расчёта.

    Возвращает двумерный массив, строки которого соответствуют
    станциям, а столбцы — временным интервалам.
    """
    if not event_times.index.equals(event_station_ids.index):
        raise ValueError("Индексы временных меток и станций различаются.")

    if station_index.has_duplicates or station_index.hasnans:
        raise ValueError("Некорректный индекс станций.")

    if (
        len(interval_boundaries) < 2
        or interval_boundaries.hasnans
        or not interval_boundaries.is_monotonic_increasing
        or interval_boundaries.has_duplicates
    ):
        raise ValueError("Некорректные границы интервалов.")

    n_intervals = len(interval_boundaries) - 1
    n_stations = len(station_index)

    valid_events = (
        event_station_ids.notna()
        & event_times.ge(interval_boundaries[0])
        & event_times.lt(interval_boundaries[-1])
    )

    station_positions = station_index.get_indexer(
        event_station_ids.loc[valid_events]
    )

    if (station_positions < 0).any():
        raise ValueError("Обнаружены станции вне справочника.")

    interval_positions = (
        interval_boundaries.searchsorted(
            event_times.loc[valid_events],
            side="right",
        )
        - 1
    )

    flat_positions = station_positions * n_intervals + interval_positions

    counts = np.bincount(
        flat_positions,
        minlength=n_stations * n_intervals,
    )

    return counts.reshape(n_stations, n_intervals)


def aggregate_session_durations(
    sessions: pd.DataFrame,
    event_column: str,
    interval_delta: pd.Timedelta,
) -> pd.DataFrame:
    """Агрегирует полную длительность по станции и времени события."""
    interval_starts = (
        sessions[event_column]
        .dt.floor(interval_delta)
        .rename("interval_start")
    )

    return sessions.groupby(
        ["station_id", interval_starts],
        sort=True,
    )["duration_seconds"].agg(
        duration_count="size",
        total_duration_seconds="sum",
        mean_duration_seconds="mean",
        median_duration_seconds="median",
    )
