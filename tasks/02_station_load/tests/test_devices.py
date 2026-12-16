"""Тесты формирования интервалов активности устройств."""

import numpy as np
import pandas as pd
import pytest
from src.activity import calculate_station_activity
from src.devices import (
    count_unique_active_devices,
    merge_device_intervals,
)

BASE_TIME = pd.Timestamp("2014-06-01 10:00")
PERIOD_START = BASE_TIME
PERIOD_END = BASE_TIME + pd.Timedelta(hours=2)

SessionRow = tuple[int | None, str | None, int | None, int | None]


def make_sessions(rows: list[SessionRow]) -> pd.DataFrame:
    """Формирует синтетические записи сессий."""
    sessions = pd.DataFrame(
        rows,
        columns=[
            "station_id",
            "device_id",
            "start_time",
            "activity_end_time",
        ],
    )

    sessions["station_id"] = sessions["station_id"].astype("Int16")

    for column in ["start_time", "activity_end_time"]:
        sessions[column] = (
            BASE_TIME
            + pd.to_timedelta(sessions[column], unit="min")
        )

    return sessions


@pytest.mark.parametrize(
    "rows, expected_rows",
    [
        (
            [
                (1, "A", 30, 70),
                (1, "A", 10, 20),
                (1, "A", -15, 60),
                (1, "A", 70, 130),
            ],
            [(1, "A", 0, 120)],
        ),
        (
            [
                (1, "A", 0, 30),
                (1, "A", 45, 60),
            ],
            [
                (1, "A", 0, 30),
                (1, "A", 45, 60),
            ],
        ),
        (
            [
                (1, "A", 0, 30),
                (1, "A", 0, 30),
                (1, "A", 0, 30),
            ],
            [(1, "A", 0, 30)],
        ),
    ],
    ids=[
        "nested_touching_and_clipped_intervals",
        "separated_intervals",
        "identical_intervals",
    ],
)
def test_merge_intervals(
    rows: list[SessionRow],
    expected_rows: list[SessionRow],
) -> None:
    """Проверяет объединение различных типов интервалов."""
    sessions = make_sessions(rows)
    original_sessions = sessions.copy(deep=True)

    result = merge_device_intervals(
        sessions,
        PERIOD_START,
        PERIOD_END,
    )

    pd.testing.assert_frame_equal(
        result,
        make_sessions(expected_rows),
    )

    pd.testing.assert_frame_equal(
        sessions,
        original_sessions,
    )


def test_independent_device_station_pairs() -> None:
    """Проверяет независимость станций и устройств."""
    sessions = make_sessions(
        [
            (2, "A", 0, 60),
            (1, "B", 15, 45),
            (1, "A", 0, 30),
            (1, "A", 15, 60),
        ]
    )

    result = merge_device_intervals(
        sessions,
        PERIOD_START,
        PERIOD_END,
    )

    expected = make_sessions(
        [
            (1, "A", 0, 60),
            (1, "B", 15, 45),
            (2, "A", 0, 60),
        ]
    )

    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [
            (None, "A", 0, 30),
            (1, None, 0, 30),
            (1, "A", 15, 15),
            (1, "A", -30, 0),
            (1, "A", 120, 150),
        ],
    ],
    ids=["empty_input", "all_sessions_excluded"],
)
def test_no_valid_intervals(rows: list[SessionRow]) -> None:
    """Проверяет отсутствие допустимых интервалов активности."""
    result = merge_device_intervals(
        make_sessions(rows),
        PERIOD_START,
        PERIOD_END,
    )

    assert result.empty


@pytest.mark.parametrize(
    "rows",
    [
        [(1, "A", 30, 15)],
        [(1, "A", None, 30)],
        [(1, "A", 15, None)],
    ],
    ids=[
        "negative_duration",
        "missing_start",
        "missing_end",
    ],
)
def test_invalid_session_times(rows: list[SessionRow]) -> None:
    """Проверяет обработку некорректных временных меток."""
    with pytest.raises(ValueError):
        merge_device_intervals(
            make_sessions(rows),
            PERIOD_START,
            PERIOD_END,
        )


@pytest.mark.parametrize(
    "period_end",
    [
        PERIOD_START,
        PERIOD_START - pd.Timedelta(hours=1),
    ],
    ids=["zero_period", "reversed_period"],
)
def test_invalid_period(period_end: pd.Timestamp) -> None:
    """Проверяет обработку некорректных границ периода."""
    with pytest.raises(ValueError):
        merge_device_intervals(
            make_sessions([(1, "A", 0, 30)]),
            PERIOD_START,
            period_end,
        )


def test_device_activity_integration() -> None:
    """Проверяет совместную работу объединения и Sweep Line."""
    sessions = make_sessions(
        [
            (1, "A", 0, 45),
            (1, "A", 15, 60),
            (1, "B", 30, 45),
            (1, "C", 45, 60),
        ]
    )

    boundaries = pd.date_range(
        start=BASE_TIME,
        periods=2,
        freq="h",
    )

    merged = merge_device_intervals(
        sessions,
        boundaries[0],
        boundaries[-1],
    )

    session_activity = calculate_station_activity(
        sessions["start_time"],
        sessions["activity_end_time"],
        boundaries,
    )

    device_activity = calculate_station_activity(
        merged["start_time"],
        merged["activity_end_time"],
        boundaries,
    )

    np.testing.assert_array_equal(
        session_activity.iloc[0].to_numpy(),
        [7200, 2, 3],
    )

    np.testing.assert_array_equal(
        device_activity.iloc[0].to_numpy(),
        [5400, 1.5, 2],
    )


@pytest.mark.parametrize(
    "boundary_minutes, expected",
    [
        (
            [0, 60, 120],
            [[1, 0], [2, 2], [0, 0]],
        ),
        (
            [0, 30, 90, 120],
            [[0, 1, 0], [2, 2, 1], [0, 0, 0]],
        ),
    ],
    ids=["hourly_intervals", "unequal_intervals"],
)
def test_unique_device_counts(
    boundary_minutes: list[int],
    expected: list[list[int]],
) -> None:
    """Проверяет подсчёт уникальных устройств по интервалам."""
    sessions = make_sessions(
        [
            (1, "A", 0, 10),
            (1, "A", 20, 35),
            (1, "A", 45, 60),
            (1, "A", 70, 80),
            (1, "B", 10, 20),
            (1, "B", 60, 120),
            (2, "A", 59, 60),
        ]
    )

    merged = merge_device_intervals(
        sessions,
        PERIOD_START,
        PERIOD_END,
    )

    boundaries = BASE_TIME + pd.to_timedelta(
        boundary_minutes,
        unit="min",
    )

    result = count_unique_active_devices(
        intervals=merged,
        station_index=pd.Index([2, 1, 3]),
        interval_boundaries=boundaries,
    )

    np.testing.assert_array_equal(result, expected)


def test_empty_unique_device_counts() -> None:
    """Проверяет подсчёт при отсутствии активности устройств."""
    merged = merge_device_intervals(
        make_sessions([]),
        PERIOD_START,
        PERIOD_END,
    )

    result = count_unique_active_devices(
        intervals=merged,
        station_index=pd.Index([1, 2]),
        interval_boundaries=pd.date_range(
            PERIOD_START,
            PERIOD_END,
            freq="h",
        ),
    )

    np.testing.assert_array_equal(
        result,
        [[0, 0], [0, 0]],
    )


def test_unique_devices_against_direct_count() -> None:
    """Сравнивает алгоритм с прямым подсчётом по сессиям."""
    rng = np.random.default_rng(42)

    station_index = pd.Index([1, 2, 3])

    boundaries = pd.date_range(
        PERIOD_START,
        PERIOD_END,
        freq="30min",
    )

    for _ in range(20):
        rows = []

        for _ in range(50):
            start = int(rng.integers(-30, 150))
            duration = int(rng.integers(0, 90))

            rows.append(
                (
                    int(rng.integers(1, 4)),
                    str(rng.choice(["A", "B", "C", "D"])),
                    start,
                    start + duration,
                )
            )

        sessions = make_sessions(rows)

        merged = merge_device_intervals(
            sessions,
            PERIOD_START,
            PERIOD_END,
        )

        actual = count_unique_active_devices(
            intervals=merged,
            station_index=station_index,
            interval_boundaries=boundaries,
        )

        expected = np.zeros(
            (len(station_index), len(boundaries) - 1),
            dtype=np.int32,
        )

        for station_idx, station_id in enumerate(station_index):
            for interval_idx, (left, right) in enumerate(
                zip(boundaries[:-1], boundaries[1:])
            ):
                matching = (
                    sessions["station_id"].eq(station_id)
                    & sessions["start_time"].lt(right)
                    & sessions["activity_end_time"].gt(left)
                    & sessions["activity_end_time"].gt(
                        sessions["start_time"]
                    )
                )

                expected[station_idx, interval_idx] = (
                    sessions.loc[matching, "device_id"].nunique()
                )

        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "rows",
    [
        [(1, "A", 0, 30), (1, "A", 15, 45)],
        [(1, "B", 0, 30), (1, "A", 0, 30)],
        [(1, "A", -10, 30)],
        [(1, "A", 30, 30)],
        [(1, None, 0, 30)],
    ],
    ids=[
        "overlapping_intervals",
        "unordered_devices",
        "outside_period",
        "zero_duration",
        "missing_device_id",
    ],
)
def test_invalid_unique_device_intervals(
    rows: list[SessionRow],
) -> None:
    """Проверяет обнаружение неподготовленных интервалов."""
    with pytest.raises(ValueError):
        count_unique_active_devices(
            intervals=make_sessions(rows),
            station_index=pd.Index([1, 2]),
            interval_boundaries=pd.date_range(
                PERIOD_START,
                PERIOD_END,
                freq="h",
            ),
        )
