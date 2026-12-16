"""Исторические профили станций и отклонения наблюдаемой активности."""

import numpy as np


def divide_by_positive(
    numerator: np.ndarray,
    denominator: np.ndarray,
) -> np.ndarray:
    """Выполняет деление только при положительном знаменателе."""
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype=np.float64),
        where=denominator > 0,
    )


def calculate_percentile_ranks(
    history: np.ndarray,
    actual: np.ndarray,
) -> np.ndarray:
    """Рассчитывает процентильные ранги с учётом совпадений."""
    sorted_history = np.sort(history, axis=1)
    counts = np.isfinite(history).sum(axis=1)

    assert (counts > 0).all()

    ranks = np.empty_like(actual, dtype=np.float64)

    for station_idx in range(history.shape[0]):
        for hour in range(history.shape[2]):
            n_history = counts[station_idx, hour]

            historical_values = sorted_history[station_idx, :n_history, hour]

            observed_values = actual[station_idx, :, hour]

            left = np.searchsorted(
                historical_values,
                observed_values,
                side="left",
            )

            right = np.searchsorted(
                historical_values,
                observed_values,
                side="right",
            )

            ranks[station_idx, :, hour] = 50 * (left + right) / n_history

    return ranks


def smooth_profile_mean(
    detailed_mean: np.ndarray,
    known_hours: np.ndarray,
    parent_mean: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Сглаживает детальный профиль относительно родительского."""
    if alpha <= 0 or not np.isfinite(alpha):
        raise ValueError("Параметр сглаживания должен быть положительным.")

    if not (detailed_mean.shape == known_hours.shape == parent_mean.shape):
        raise ValueError("Размерности ориентиров не совпадают.")

    has_detail = np.isfinite(detailed_mean) & (known_hours > 0)
    has_parent = np.isfinite(parent_mean)

    result = np.full(detailed_mean.shape, np.nan, dtype=np.float64)

    result[has_parent] = parent_mean[has_parent]
    result[has_detail & ~has_parent] = detailed_mean[has_detail & ~has_parent]

    both_available = has_detail & has_parent

    weights = known_hours[both_available] / (
        known_hours[both_available] + alpha
    )

    result[both_available] = (
        weights * detailed_mean[both_available]
        + (1 - weights) * parent_mean[both_available]
    )

    return result


def find_exceedance_runs(
    exceedance: np.ndarray,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Находит последовательности превышений и их границы."""
    assert exceedance.ndim == 2
    assert exceedance.shape == valid.shape
    assert not (exceedance & ~valid).any()

    padded = np.pad(
        exceedance,
        ((0, 0), (1, 1)),
        constant_values=False,
    )

    station_positions, starts = np.nonzero(~padded[:, :-1] & padded[:, 1:])

    end_stations, stops = np.nonzero(padded[:, :-1] & ~padded[:, 1:])

    np.testing.assert_array_equal(
        station_positions,
        end_stations,
    )

    assert (stops > starts).all()

    padded_valid = np.pad(
        valid,
        ((0, 0), (1, 1)),
        constant_values=False,
    )

    boundary_runs = (
        ~padded_valid[station_positions, starts]
        | ~padded_valid[station_positions, stops + 1]
    )

    return station_positions, starts, stops, boundary_runs
