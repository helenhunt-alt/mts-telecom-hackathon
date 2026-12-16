"""Расчёт показателей наблюдаемой сессионной активности."""

import numpy as np
import pandas as pd


def calculate_station_activity(
    start_times: pd.Series | pd.DatetimeIndex,
    end_times: pd.Series | pd.DatetimeIndex,
    interval_boundaries: pd.DatetimeIndex,
    *,
    include_quantiles: bool = False,
) -> pd.DataFrame:
    """Рассчитывает показатели активности одной базовой станции.

    Использует алгоритм обработки временных событий (Sweep Line).
    Временные метки должны быть представлены без часового пояса.
    Сессии и аналитические интервалы считаются полуоткрытыми.

    Возвращает накопленную активность в сессия-секундах,
    среднюю и пиковую одновременную активность.

    При include_quantiles=True дополнительно рассчитывает
    временно-взвешенные P50, P90 и P95 одновременной активности.
    """
    starts = start_times.to_numpy(dtype="datetime64[ns]")
    ends = end_times.to_numpy(dtype="datetime64[ns]")
    boundaries = interval_boundaries.to_numpy(dtype="datetime64[ns]")

    if (
        len(boundaries) < 2
        or np.isnat(boundaries).any()
        or (boundaries[1:] <= boundaries[:-1]).any()
    ):
        raise ValueError("Некорректные границы интервалов.")

    if (
        len(starts) != len(ends)
        or np.isnat(starts).any()
        or np.isnat(ends).any()
        or (ends < starts).any()
    ):
        raise ValueError("Некорректные интервалы сессий.")

    # Оставляем положительные сессии, пересекающие период расчёта.
    overlaps = (
        (starts < ends)
        & (starts < boundaries[-1])
        & (ends > boundaries[0])
    )

    starts = np.maximum(starts[overlaps], boundaries[0])
    ends = np.minimum(ends[overlaps], boundaries[-1])

    n_sessions = len(starts)

    # Формируем общую упорядоченную последовательность событий.
    event_times, inverse = np.unique(
        np.concatenate([starts, ends, boundaries]),
        return_inverse=True,
    )

    # Суммируем изменения активности в совпадающие моменты времени.
    event_deltas = np.zeros(len(event_times), dtype=np.int64)

    np.add.at(event_deltas, inverse[:n_sessions], 1)
    np.add.at(
        event_deltas,
        inverse[n_sessions:2 * n_sessions],
        -1,
    )

    # Рассчитываем количество активных сессий после каждого события.
    active = np.cumsum(event_deltas)

    if (active < 0).any() or active[-1] != 0:
        raise ValueError("Некорректный счётчик активных сессий.")

    # Рассчитываем продолжительность каждого состояния в секундах.
    segment_seconds = (
        np.diff(event_times) / np.timedelta64(1, "s")
    )
    segment_activity = active[:-1]

    # Определяем позиции начал аналитических интервалов.
    interval_positions = inverse[2 * n_sessions:-1]

    # Агрегируем состояния внутри аналитических интервалов.
    session_seconds = np.add.reduceat(
        segment_activity * segment_seconds,
        interval_positions,
    )

    peak = np.maximum.reduceat(
        segment_activity,
        interval_positions,
    )

    interval_seconds = (
        np.diff(boundaries) / np.timedelta64(1, "s")
    )

    result = pd.DataFrame(
        {
            "session_seconds": session_seconds,
            "mean_active_sessions": (
                session_seconds / interval_seconds
            ),
            "peak_active_sessions": peak,
        },
        index=interval_boundaries[:-1].rename("interval_start"),
    )

    if include_quantiles:
        # Определяем принадлежность состояний к интервалам.
        segment_counts = np.diff(
            np.append(interval_positions, len(segment_activity))
        )

        segment_interval_ids = np.repeat(
            np.arange(len(interval_positions)),
            segment_counts,
        )

        # Сортируем состояния по интервалу и уровню активности.
        order = np.lexsort(
            (segment_activity, segment_interval_ids)
        )

        sorted_activity = segment_activity[order]
        sorted_seconds = segment_seconds[order]

        # Рассчитываем накопленную продолжительность состояний.
        cumulative_seconds = np.cumsum(sorted_seconds)

        elapsed_before = np.concatenate(
            ([0.0], np.cumsum(interval_seconds)[:-1])
        )

        for percentile in (50, 90, 95):
            thresholds = (
                elapsed_before
                + interval_seconds * (percentile / 100)
            )

            positions = np.searchsorted(
                cumulative_seconds,
                thresholds,
                side="left",
            )

            result[f"p{percentile}_active_sessions"] = (
                sorted_activity[positions].astype(np.int32)
            )

    return result