"""Формирование единого датасета зарегистрированных сессий"""

import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from data_preparation.src.config import (
    COLUMN_MAPPING,
    COORDINATE_COLUMNS,
    DEDUPLICATION_COLUMNS,
    EXPECTED_DEVICES,
    EXPECTED_MISSING,
    EXPECTED_ROWS,
    EXPECTED_STATIONS,
    EXPECTED_TOTAL,
    INTERIM_DIR,
    PARQUET_ENGINE,
    PROCESSED_COLUMNS,
    PROCESSED_PATH,
    RAW_COLUMNS,
    SOURCE_FILE_COLUMN,
)
from data_preparation.src.validation import (
    checked_integer,
    find_input_files,
    validate_processed_data,
    validate_raw_data,
    validate_raw_structure,
    write_verified_parquet,
)

LOGGER = logging.getLogger(__name__)
MIB = 1024**2


def load_interim_data(directory: Path) -> pd.DataFrame:
    """Загружает проверенные файлы в лексикографическом порядке имён"""
    frames = []
    for path in find_input_files(directory, ".parquet"):
        frame = pd.read_parquet(path, engine=PARQUET_ENGINE)
        validate_raw_structure(frame, EXPECTED_ROWS[path.stem])
        frame[SOURCE_FILE_COLUMN] = path.with_suffix(".xlsx").name
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def remove_duplicates(frame: pd.DataFrame) -> pd.DataFrame:
    """Удаляет полные дубликаты с известными координатами"""
    known = frame["latitude"].notna() & frame["longitude"].notna()
    removed = known & frame.duplicated(DEDUPLICATION_COLUMNS, keep="first")
    duplicates = frame.loc[removed]
    LOGGER.info("Удалено повторных записей: %s", f"{len(duplicates):,}")
    if not duplicates.empty:
        LOGGER.info(
            "Затронуто устройств: %d; станций: %d",
            duplicates["device_id"].nunique(),
            duplicates[COORDINATE_COLUMNS].drop_duplicates().shape[0],
        )
        LOGGER.info(
            "Удалённые записи по месяцам начала: %s",
            duplicates["start_time"]
            .dt.to_period("M")
            .value_counts()
            .sort_index()
            .to_dict(),
        )
        duration = (
            duplicates["end_time"] - duplicates["start_time"]
        ).dt.total_seconds()
        LOGGER.info(
            "Длительность удалённых записей (с): min=%s, median=%s, max=%s; "
            "нулевых=%d",
            duration.min(),
            duration.median(),
            duration.max(),
            int(duration.eq(0).sum()),
        )
    return frame.loc[~removed].reset_index(drop=True)


def cast_column_types(frame: pd.DataFrame) -> None:
    """Приводит исходные поля к согласованным типам без потери значений"""
    for column, dtype in (("source_month", "int32"), ("source_date", "int8")):
        frame[column] = checked_integer(frame[column], dtype)
    for column in COORDINATE_COLUMNS + ["start_time", "end_time"]:
        dtype = "float64" if column in COORDINATE_COLUMNS else "datetime64[ns]"
        original = frame[column]
        converted = original.astype(dtype)
        pd.testing.assert_series_equal(
            original, converted.astype(original.dtype), check_exact=True
        )
        frame[column] = converted
    frame["device_id"] = frame["device_id"].astype(object)
    frame[SOURCE_FILE_COLUMN] = frame[SOURCE_FILE_COLUMN].astype(object)


def assign_station_ids(frame: pd.DataFrame) -> pd.Series:
    """Нумерует точные координатные пары, не меняя порядок строк"""
    known = frame["latitude"].notna() & frame["longitude"].notna()
    coordinates = frame.loc[known, COORDINATE_COLUMNS]
    stations = coordinates.drop_duplicates().sort_values(COORDINATE_COLUMNS)
    if len(stations) > np.iinfo(np.int16).max:
        raise ValueError("Количество станций превышает диапазон Int16.")
    station_index = pd.MultiIndex.from_frame(stations)
    positions = station_index.get_indexer(
        pd.MultiIndex.from_frame(coordinates)
    )
    if (positions < 0).any():
        raise ValueError("Не удалось определить ID известной станции.")
    result = pd.Series(pd.NA, index=frame.index, dtype="Int16")
    result.loc[known] = (positions + 1).astype(np.int16)
    return result


def calculate_duration(frame: pd.DataFrame) -> pd.Series:
    """Возвращает длительности в целых секундах без округления"""
    duration = (frame["end_time"] - frame["start_time"]).dt.total_seconds()
    if (duration < 0).any():
        raise ValueError("Обнаружены отрицательные длительности.")
    return checked_integer(duration.rename("duration_seconds"), "int32")


def calculate_active_sessions(frame: pd.DataFrame) -> pd.Series:
    """Считает ранее начавшиеся активные интервалы того же устройства"""
    starts = frame["start_time"].to_numpy(dtype="datetime64[ns]")
    ends = frame["end_time"].to_numpy(dtype="datetime64[ns]")
    result = np.zeros(len(frame), dtype=np.int32)
    for positions in frame.groupby("device_id", sort=False).indices.values():
        query_times = starts[positions]
        device_ends = ends[positions]
        positive = device_ends > query_times
        sorted_starts = np.sort(query_times[positive])
        sorted_ends = np.sort(device_ends[positive])
        started = np.searchsorted(sorted_starts, query_times, side="left")
        finished = np.searchsorted(sorted_ends, query_times, side="right")
        active = started - finished
        if (active < 0).any() or (active > np.iinfo(np.int32).max).any():
            raise ValueError("Некорректное количество активных сессий.")
        result[positions] = active
    return pd.Series(
        result, index=frame.index, name="active_sessions_at_start"
    )


def add_basic_features(frame: pd.DataFrame) -> None:
    """Добавляет календарные признаки и флаги качества записи"""
    frame["has_geo"] = frame[COORDINATE_COLUMNS].notna().all(axis=1)
    frame["hour"] = frame["start_time"].dt.hour.astype("int8")
    frame["dow"] = frame["start_time"].dt.dayofweek.astype("int8")
    frame["is_weekend"] = frame["dow"] >= 5
    frame["is_zero_duration"] = frame["duration_seconds"].eq(0)


def finalize_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Сортирует записи и присваивает технические идентификаторы"""
    frame = frame.sort_values("start_time", kind="stable").reset_index(
        drop=True
    )
    if len(frame) > np.iinfo(np.int32).max:
        raise ValueError("Слишком много строк для record_id типа int32.")
    frame["record_id"] = np.arange(1, len(frame) + 1, dtype=np.int32)
    return frame[PROCESSED_COLUMNS]


def transform_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Выполняет согласованные преобразования без файловых операций"""
    validate_raw_data(raw)
    frame = remove_duplicates(raw.rename(columns=COLUMN_MAPPING))
    cast_column_types(frame)
    frame["station_id"] = assign_station_ids(frame)
    frame["duration_seconds"] = calculate_duration(frame)
    LOGGER.info("Идентификаторы станций и длительность рассчитаны")
    started = perf_counter()
    frame["active_sessions_at_start"] = calculate_active_sessions(frame)
    LOGGER.info(
        "Параллельная активность рассчитана за %.2f с",
        perf_counter() - started,
    )
    add_basic_features(frame)
    return finalize_dataset(frame)


def prepare_data(interim_dir: Path, output_path: Path) -> None:
    """Формирует и сохраняет проверенный общий датасет"""
    started = perf_counter()
    raw = load_interim_data(interim_dir)
    validate_raw_structure(raw, EXPECTED_TOTAL, with_source_file=True)
    LOGGER.info("Загружено записей: %s", f"{len(raw):,}")
    # Независимый контроль ожидаемого количества сохранённых строк
    known = raw["latitude"].notna() & raw["longitude"].notna()
    removed_count = int(
        (known & raw.duplicated(subset=list(RAW_COLUMNS), keep="first")).sum()
    )
    frame = transform_data(raw)
    del raw
    validate_processed_data(
        frame,
        expected_rows=EXPECTED_TOTAL - removed_count,
        expected_devices=EXPECTED_DEVICES,
        expected_stations=EXPECTED_STATIONS,
        expected_missing=EXPECTED_MISSING,
    )
    LOGGER.info("Итоговая схема и контрольные значения проверены")
    LOGGER.info("Записей: %s; столбцов: %d", f"{len(frame):,}", frame.shape[1])
    LOGGER.info(
        "Устройств: %d; станций: %d; без координат: %d",
        frame["device_id"].nunique(),
        frame["station_id"].nunique(),
        frame["station_id"].isna().sum(),
    )
    LOGGER.info(
        "Максимум параллельных сессий: %d",
        frame["active_sessions_at_start"].max(),
    )
    LOGGER.info(
        "Объём DataFrame: %.2f МиБ",
        frame.memory_usage(deep=True).sum() / MIB,
    )
    write_verified_parquet(frame, output_path)
    LOGGER.info(
        "Файл: %s; размер: %.2f МиБ",
        output_path,
        output_path.stat().st_size / MIB,
    )
    LOGGER.info(
        "Подготовка успешно завершена за %.2f с", perf_counter() - started
    )


def main() -> None:
    """Запускает второй этап подготовки"""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    prepare_data(INTERIM_DIR, PROCESSED_PATH)


if __name__ == "__main__":
    main()
