"""Подготовка интервалов активности мобильных устройств."""

import numpy as np
import pandas as pd


def merge_device_intervals(
    sessions: pd.DataFrame,
    period_start: pd.Timestamp,
    period_end: pd.Timestamp,
) -> pd.DataFrame:
    """Объединяет интервалы активности устройства на одной станции.

    Учитывает только положительную активность внутри периода.
    Пересекающиеся и соприкасающиеся интервалы объединяются
    отдельно для каждой пары «станция — устройство».
    """
    if period_start >= period_end:
        raise ValueError("Некорректные границы периода.")

    columns = [
        "station_id",
        "device_id",
        "start_time",
        "activity_end_time",
    ]

    starts = sessions["start_time"]
    ends = sessions["activity_end_time"]

    if (
        starts.isna().any()
        or ends.isna().any()
        or ends.lt(starts).any()
    ):
        raise ValueError("Некорректные интервалы сессий.")

    valid_sessions = (
        sessions["station_id"].notna()
        & sessions["device_id"].notna()
        & starts.lt(ends)
        & starts.lt(period_end)
        & ends.gt(period_start)
    )

    ordered = sessions.loc[valid_sessions, columns].copy()

    ordered["start_time"] = ordered["start_time"].clip(
        lower=period_start,
    )
    ordered["activity_end_time"] = ordered["activity_end_time"].clip(
        upper=period_end,
    )

    ordered = ordered.sort_values(
        ["station_id", "device_id", "start_time"],
        ignore_index=True,
    )

    if ordered.empty:
        return ordered

    # Определяем максимальное окончание среди предыдущих сессий.
    running_end = (
        ordered.groupby(["station_id", "device_id"], sort=False)
        ["activity_end_time"]
        .cummax()
    )

    same_pair = (
        ordered["station_id"].eq(ordered["station_id"].shift())
        & ordered["device_id"].eq(ordered["device_id"].shift())
    ).fillna(False)

    # Новый интервал начинается при смене пары или разрыве активности.
    new_interval = (
        ~same_pair
        | ordered["start_time"].gt(running_end.shift())
    )

    positions = np.flatnonzero(
        new_interval.to_numpy(dtype=bool)
    )

    merged = ordered.iloc[positions].copy()

    # Находим максимальное окончание каждого объединённого интервала.
    merged["activity_end_time"] = np.maximum.reduceat(
        ordered["activity_end_time"].to_numpy(dtype="datetime64[ns]"),
        positions,
    )

    return merged.reset_index(drop=True)


def count_unique_active_devices(
    intervals: pd.DataFrame,
    station_index: pd.Index,
    interval_boundaries: pd.DatetimeIndex,
) -> np.ndarray:
    """Подсчитывает уникальные активные устройства по интервалам.

    Принимает положительные интервалы активности, предварительно
    объединённые внутри пар «станция — устройство» и отсортированные
    по станции, устройству и времени начала.

    Возвращает двумерный массив, строки которого соответствуют
    станциям, а столбцы — аналитическим интервалам.
    """
    if station_index.has_duplicates or station_index.hasnans:
        raise ValueError("Некорректный индекс станций.")

    boundaries = interval_boundaries.to_numpy(dtype="datetime64[ns]")

    if (
        len(boundaries) < 2
        or np.isnat(boundaries).any()
        or (boundaries[1:] <= boundaries[:-1]).any()
    ):
        raise ValueError("Некорректные границы интервалов.")

    if intervals[["station_id", "device_id"]].isna().any().any():
        raise ValueError("Обнаружены пропущенные идентификаторы.")

    starts = intervals["start_time"].to_numpy(dtype="datetime64[ns]")
    ends = intervals["activity_end_time"].to_numpy(
        dtype="datetime64[ns]"
    )

    if (
        np.isnat(starts).any()
        or np.isnat(ends).any()
        or (starts >= ends).any()
        or (starts < boundaries[0]).any()
        or (ends > boundaries[-1]).any()
    ):
        raise ValueError("Некорректные интервалы активности.")

    stations = intervals["station_id"].to_numpy(dtype=np.int64)
    devices = intervals["device_id"].to_numpy()

    same_station = stations[1:] == stations[:-1]
    same_pair = same_station & (devices[1:] == devices[:-1])

    if (
        (stations[1:] < stations[:-1]).any()
        or (same_station & (devices[1:] < devices[:-1])).any()
        or (same_pair & (starts[1:] <= ends[:-1])).any()
    ):
        raise ValueError(
            "Интервалы должны быть объединены и отсортированы."
        )

    station_positions = station_index.get_indexer(
        intervals["station_id"]
    )

    if (station_positions < 0).any():
        raise ValueError("Обнаружены станции вне справочника.")

    # Определяем первый и последний затронутые интервалы.
    first_positions = (
        np.searchsorted(boundaries, starts, side="right") - 1
    )
    last_positions = (
        np.searchsorted(boundaries, ends, side="left") - 1
    )

    # Исключаем повторный учёт устройства внутри одного интервала.
    first_positions[1:] = np.where(
        same_pair,
        np.maximum(first_positions[1:], last_positions[:-1] + 1),
        first_positions[1:],
    )

    valid_ranges = first_positions <= last_positions

    n_intervals = len(boundaries) - 1

    # Формируем массив разностей для каждой станции.
    deltas = np.zeros(
        (len(station_index), n_intervals + 1),
        dtype=np.int32,
    )

    np.add.at(
        deltas,
        (
            station_positions[valid_ranges],
            first_positions[valid_ranges],
        ),
        1,
    )

    np.add.at(
        deltas,
        (
            station_positions[valid_ranges],
            last_positions[valid_ranges] + 1,
        ),
        -1,
    )

    return np.cumsum(
        deltas[:, :-1],
        axis=1,
        dtype=np.int32,
    )
