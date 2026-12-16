"""Тесты расчёта наблюдаемой сессионной активности."""

import numpy as np
import pandas as pd
import pytest
from src.activity import calculate_station_activity

BASE_TIME = pd.Timestamp("2014-06-01 10:00:00")


def make_times(minutes: list[int]) -> pd.DatetimeIndex:
    """Формирует временные метки относительно начала примера."""
    return BASE_TIME + pd.to_timedelta(minutes, unit="min")


@pytest.mark.parametrize(
    "starts, ends, expected_seconds, expected_peak",
    [
        (
            [0, 30, 75, -15, 150],
            [120, 75, 75, 15, 195],
            [6300, 4500, 1800],
            [2, 2, 1],
        ),
        (
            [0, 30, 60],
            [30, 60, 120],
            [3600, 3600, 0],
            [1, 1, 0],
        ),
        (
            [0, 0, 30, 30],
            [30, 30, 60, 60],
            [7200, 0, 0],
            [2, 0, 0],
        ),
        (
            [30, 60, 90],
            [30, 60, 90],
            [0, 0, 0],
            [0, 0, 0],
        ),
        (
            [],
            [],
            [0, 0, 0],
            [0, 0, 0],
        ),
        (
            [-60, 180],
            [0, 240],
            [0, 0, 0],
            [0, 0, 0],
        ),
    ],
    ids=[
        "overlapping_sessions",
        "adjacent_sessions",
        "simultaneous_events",
        "zero_duration",
        "empty_sessions",
        "outside_period",
    ],
)
def test_station_activity(
    starts: list[int],
    ends: list[int],
    expected_seconds: list[int],
    expected_peak: list[int],
) -> None:
    """Проверяет основные и граничные сценарии активности."""
    boundaries = make_times([0, 60, 120, 180])

    result = calculate_station_activity(
        start_times=make_times(starts),
        end_times=make_times(ends),
        interval_boundaries=boundaries,
    )

    np.testing.assert_array_equal(
        result["session_seconds"],
        expected_seconds,
    )
    np.testing.assert_allclose(
        result["mean_active_sessions"],
        np.array(expected_seconds) / 3600,
    )
    np.testing.assert_array_equal(
        result["peak_active_sessions"],
        expected_peak,
    )

    pd.testing.assert_index_equal(
        result.index,
        boundaries[:-1].rename("interval_start"),
    )


def test_second_precision() -> None:
    """Проверяет сохранение активности коротких сессий."""
    starts = BASE_TIME + pd.to_timedelta([1, 2], unit="s")
    ends = BASE_TIME + pd.to_timedelta([3, 4], unit="s")

    result = calculate_station_activity(
        start_times=starts,
        end_times=ends,
        interval_boundaries=make_times([0, 1]),
    )

    assert result["session_seconds"].iloc[0] == 4
    assert result["mean_active_sessions"].iloc[0] == pytest.approx(
        4 / 60
    )
    assert result["peak_active_sessions"].iloc[0] == 2


@pytest.mark.parametrize("interval_minutes", [15, 30])
def test_resolution_consistency(interval_minutes: int) -> None:
    """Проверяет согласованность показателей разных разрешений."""
    starts = make_times([-15, 0, 30, 75, 150])
    ends = make_times([15, 120, 75, 75, 195])

    hourly = calculate_station_activity(
        start_times=starts,
        end_times=ends,
        interval_boundaries=make_times([0, 60, 120, 180]),
    )

    fine_boundaries = pd.date_range(
        start=BASE_TIME,
        end=BASE_TIME + pd.Timedelta(hours=3),
        freq=pd.Timedelta(minutes=interval_minutes),
    )

    fine = calculate_station_activity(
        start_times=starts,
        end_times=ends,
        interval_boundaries=fine_boundaries,
    )

    intervals_per_hour = 60 // interval_minutes

    fine_seconds = fine["session_seconds"].to_numpy().reshape(
        -1, intervals_per_hour
    )
    fine_mean = fine["mean_active_sessions"].to_numpy().reshape(
        -1, intervals_per_hour
    )
    fine_peak = fine["peak_active_sessions"].to_numpy().reshape(
        -1, intervals_per_hour
    )

    np.testing.assert_allclose(
        fine_seconds.sum(axis=1),
        hourly["session_seconds"],
    )
    np.testing.assert_allclose(
        fine_mean.mean(axis=1),
        hourly["mean_active_sessions"],
    )
    np.testing.assert_array_equal(
        fine_peak.max(axis=1),
        hourly["peak_active_sessions"],
    )


def test_activity_invariants() -> None:
    """Проверяет математические свойства показателей нагрузки."""
    result = calculate_station_activity(
        start_times=make_times([-15, 0, 30, 75, 150]),
        end_times=make_times([15, 120, 75, 75, 195]),
        interval_boundaries=make_times([0, 60, 120, 180]),
    )

    assert result["session_seconds"].ge(0).all()
    assert result["mean_active_sessions"].ge(0).all()
    assert result["peak_active_sessions"].ge(0).all()

    assert (
        result["mean_active_sessions"]
        <= result["peak_active_sessions"]
    ).all()

    np.testing.assert_allclose(
        result["session_seconds"],
        result["mean_active_sessions"] * 3600,
    )


@pytest.mark.parametrize(
    "starts, ends, boundaries",
    [
        ([30], [15], [0, 60]),
        ([0, 15], [30], [0, 60]),
        ([0], [30], [0]),
        ([0], [30], [0, 60, 60]),
        ([0], [30], [60, 0]),
    ],
    ids=[
        "negative_duration",
        "different_array_lengths",
        "insufficient_boundaries",
        "duplicate_boundaries",
        "unordered_boundaries",
    ],
)
def test_invalid_input(
    starts: list[int],
    ends: list[int],
    boundaries: list[int],
) -> None:
    """Проверяет обработку некорректных входных данных."""
    with pytest.raises(ValueError):
        calculate_station_activity(
            start_times=make_times(starts),
            end_times=make_times(ends),
            interval_boundaries=make_times(boundaries),
        )


@pytest.mark.parametrize("minutes", [15, 30, 60])
def test_time_weighted_quantiles(minutes: int) -> None:
    """Сравнивает взвешенные квантили с прямым расчётом."""
    starts = pd.DatetimeIndex(
        [
            "2014-06-01 10:30:00",
            "2014-06-01 10:54:00",
            "2014-06-01 10:54:00",
            "2014-06-01 11:15:00",
        ]
    )

    ends = pd.DatetimeIndex(
        [
            "2014-06-01 11:00:00",
            "2014-06-01 11:00:00",
            "2014-06-01 11:00:00",
            "2014-06-01 11:15:00",
        ]
    )

    boundaries = pd.date_range(
        start="2014-06-01 10:00:00",
        end="2014-06-01 12:00:00",
        freq=f"{minutes}min",
    )

    actual = calculate_station_activity(
        starts,
        ends,
        boundaries,
        include_quantiles=True,
    )

    # Независимый эталонный расчёт на синтетической шкале.
    seconds = pd.date_range(
        start=boundaries[0],
        end=boundaries[-1],
        freq="s",
        inclusive="left",
    ).to_numpy()

    active = (
        (starts.to_numpy()[:, None] <= seconds[None, :])
        & (ends.to_numpy()[:, None] > seconds[None, :])
    ).sum(axis=0)

    interval_activity = active.reshape(
        len(boundaries) - 1,
        minutes * 60,
    )

    expected = np.quantile(
        interval_activity,
        [0.5, 0.9, 0.95],
        axis=1,
        method="inverted_cdf",
    ).T

    quantile_columns = [
        "p50_active_sessions",
        "p90_active_sessions",
        "p95_active_sessions",
    ]

    np.testing.assert_array_equal(
        actual[quantile_columns].to_numpy(),
        expected,
    )

    # Проверяем сохранение прежнего поведения функции.
    original = calculate_station_activity(
        starts,
        ends,
        boundaries,
    )

    pd.testing.assert_frame_equal(
        actual.drop(columns=quantile_columns),
        original,
    )