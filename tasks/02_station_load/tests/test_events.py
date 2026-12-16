"""Тесты расчёта событийных характеристик базовых станций."""

import numpy as np
import pandas as pd
import pytest
from src.events import count_station_events

BASE_TIME = pd.Timestamp("2014-06-01 10:00:00")

HOURLY_BOUNDARIES = pd.date_range(
    start=BASE_TIME,
    periods=4,
    freq="h",
)

STATION_INDEX = pd.Index([20, 10], dtype="Int16")


def make_event_times(
    minutes: list[int | None],
) -> pd.Series:
    """Формирует временные метки относительно начала примера."""
    return pd.Series(
        BASE_TIME + pd.to_timedelta(minutes, unit="min")
    )


def test_event_mapping() -> None:
    """Проверяет распределение событий по станциям и интервалам."""
    event_times = make_event_times(
        [-1, 0, 59, 60, 60, 119, 120, 179, 180, None, 30, 30]
    )

    station_ids = pd.Series(
        [99, 20, 20, 20, 10, 10, 20, 10, 99, 20, None, 20],
        dtype="Int16",
    )

    # Проверяем работу с индексом, отличным от позиций строк.
    event_times.index = range(100, 112)
    station_ids.index = event_times.index

    result = count_station_events(
        event_times=event_times,
        event_station_ids=station_ids,
        station_index=STATION_INDEX,
        interval_boundaries=HOURLY_BOUNDARIES,
    )

    expected = np.array(
        [
            [3, 1, 1],
            [0, 2, 1],
        ]
    )

    np.testing.assert_array_equal(result, expected)


def test_unequal_intervals() -> None:
    """Проверяет интервалы различной продолжительности."""
    boundaries = pd.DatetimeIndex(
        make_event_times([0, 30, 90, 180])
    )

    result = count_station_events(
        event_times=make_event_times([29, 30, 89, 90, 179, 180]),
        event_station_ids=pd.Series([10] * 6),
        station_index=STATION_INDEX,
        interval_boundaries=boundaries,
    )

    np.testing.assert_array_equal(
        result,
        [[0, 0, 0], [1, 2, 2]],
    )


@pytest.mark.parametrize(
    "minutes, station_ids",
    [
        ([], []),
        ([None, -1, 180, 30], [20, 20, 10, None]),
    ],
    ids=["empty_input", "all_events_excluded"],
)
def test_no_valid_events(
    minutes: list[int | None],
    station_ids: list[int | None],
) -> None:
    """Проверяет отсутствие допустимых событий."""
    result = count_station_events(
        event_times=make_event_times(minutes),
        event_station_ids=pd.Series(station_ids, dtype="Int16"),
        station_index=STATION_INDEX,
        interval_boundaries=HOURLY_BOUNDARIES,
    )

    np.testing.assert_array_equal(
        result,
        np.zeros((2, 3), dtype=np.int64),
    )


@pytest.mark.parametrize(
    "station_index",
    [
        pd.Index([10, 10]),
        pd.Index([10, pd.NA], dtype="Int16"),
    ],
    ids=["duplicate_stations", "missing_station_id"],
)
def test_invalid_station_index(station_index: pd.Index) -> None:
    """Проверяет обработку некорректного справочника станций."""
    with pytest.raises(ValueError):
        count_station_events(
            event_times=make_event_times([15]),
            event_station_ids=pd.Series([10]),
            station_index=station_index,
            interval_boundaries=HOURLY_BOUNDARIES,
        )


@pytest.mark.parametrize(
    "boundary_minutes",
    [
        [0],
        [0, 60, 60],
        [60, 0],
        [0, None, 180],
    ],
    ids=[
        "insufficient_boundaries",
        "duplicate_boundaries",
        "unordered_boundaries",
        "missing_boundary",
    ],
)
def test_invalid_boundaries(
    boundary_minutes: list[int | None],
) -> None:
    """Проверяет обработку некорректных временных границ."""
    boundaries = pd.DatetimeIndex(
        make_event_times(boundary_minutes)
    )

    with pytest.raises(ValueError):
        count_station_events(
            event_times=make_event_times([15]),
            event_station_ids=pd.Series([10]),
            station_index=STATION_INDEX,
            interval_boundaries=boundaries,
        )


def test_mismatched_indices() -> None:
    """Проверяет соответствие индексов входных данных."""
    with pytest.raises(ValueError):
        count_station_events(
            event_times=make_event_times([15]),
            event_station_ids=pd.Series([10], index=[100]),
            station_index=STATION_INDEX,
            interval_boundaries=HOURLY_BOUNDARIES,
        )


def test_unknown_station() -> None:
    """Проверяет обнаружение станции вне справочника."""
    with pytest.raises(ValueError):
        count_station_events(
            event_times=make_event_times([15]),
            event_station_ids=pd.Series([99]),
            station_index=STATION_INDEX,
            interval_boundaries=HOURLY_BOUNDARIES,
        )