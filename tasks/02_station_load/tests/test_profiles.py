"""Проверки расчёта исторических ориентиров и отклонений."""

import numpy as np
from src.profiles import (
    calculate_percentile_ranks,
    divide_by_positive,
    find_exceedance_runs,
    smooth_profile_mean,
)


def test_positive_denominators() -> None:
    """При нулевом знаменателе отношение не определено."""
    synthetic_numerator = np.array([0.0, 1.0, 2.0])
    synthetic_denominator = np.array([0.0, 0.0, 1.0])

    np.testing.assert_allclose(
        divide_by_positive(
            synthetic_numerator,
            synthetic_denominator,
        ),
        np.array([np.nan, np.nan, 2.0]),
        equal_nan=True,
    )


def test_percentile_ranks() -> None:
    """Совпадения учитываются с половинным весом, пропуски исключаются."""
    synthetic_history = np.array([0.0, 0.0, 2.0, np.nan]).reshape(1, 4, 1)

    synthetic_actual = np.array([0.0, 1.0, 2.0, 3.0]).reshape(1, 4, 1)

    expected_ranks = np.array([100 / 3, 200 / 3, 250 / 3, 100]).reshape(
        1, 4, 1
    )

    np.testing.assert_allclose(
        calculate_percentile_ranks(
            synthetic_history,
            synthetic_actual,
        ),
        expected_ranks,
    )


def test_exceedance_runs() -> None:
    """Пропуск разделяет серии превышений и отмечает граничные эпизоды."""
    synthetic_valid = np.array(
        [
            [True, True, True, True, False, True, True, True],
            [True, True, True, True, True, True, True, True],
        ]
    )

    synthetic_exceedance = np.array(
        [
            [True, True, False, True, False, True, False, True],
            [False, True, True, False, False, False, False, False],
        ]
    )

    run_stations, run_starts, run_stops, run_boundaries = find_exceedance_runs(
        synthetic_exceedance,
        synthetic_valid,
    )

    np.testing.assert_array_equal(
        run_stations,
        [0, 0, 0, 0, 1],
    )

    np.testing.assert_array_equal(
        run_starts,
        [0, 3, 5, 7, 1],
    )

    np.testing.assert_array_equal(
        run_stops,
        [2, 4, 6, 8, 3],
    )

    np.testing.assert_array_equal(
        run_stops - run_starts,
        [2, 1, 1, 1, 2],
    )

    np.testing.assert_array_equal(
        run_boundaries,
        [True, True, True, True, False],
    )


def test_profile_smoothing() -> None:
    """Сглаживание учитывает число наблюдений и доступность обоих уровней."""
    synthetic_smoothed = smooth_profile_mean(
        detailed_mean=np.array([2.0, 0.0, np.nan, np.nan, 1.0]),
        known_hours=np.array([10, 4, 0, 0, 2]),
        parent_mean=np.array([1.0, 1.0, 1.0, np.nan, np.nan]),
        alpha=20,
    )

    expected_smoothed = np.array(
        [
            40 / 30,
            20 / 24,
            1.0,
            np.nan,
            1.0,
        ]
    )

    np.testing.assert_allclose(
        synthetic_smoothed,
        expected_smoothed,
        equal_nan=True,
    )
