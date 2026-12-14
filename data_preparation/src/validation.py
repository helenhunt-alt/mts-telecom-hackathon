"""Проверки структуры, значений и сохранности данных"""

from pathlib import Path

import numpy as np
import pandas as pd

from data_preparation.src.config import (
    COORDINATE_COLUMNS,
    DEDUPLICATION_COLUMNS,
    EXPECTED_ROWS,
    PARQUET_COMPRESSION,
    PARQUET_ENGINE,
    PROCESSED_COLUMNS,
    PROCESSED_DTYPES,
    RAW_COLUMNS,
    SOURCE_FILE_COLUMN,
    SOURCE_FILES,
)


def find_input_files(directory: Path, suffix: str) -> list[Path]:
    """Проверяет состав файлов и возвращает их в исходном порядке загрузки"""
    if not directory.is_dir():
        raise FileNotFoundError(f"Не найден каталог: {directory}")

    files = sorted(directory.glob(f"*{suffix}"))
    actual = {file.stem for file in files}
    expected = set(EXPECTED_ROWS)
    if actual != expected:
        raise ValueError(
            f"Неверный состав файлов в {directory}: "
            f"отсутствуют {sorted(expected - actual)}, "
            f"лишние {sorted(actual - expected)}."
        )
    return files


def validate_raw_structure(
    frame: pd.DataFrame, expected_rows: int, *, with_source_file: bool = False
) -> None:
    """Проверяет исходные столбцы и количество записей."""
    columns = (
        (*RAW_COLUMNS, SOURCE_FILE_COLUMN) if with_source_file else RAW_COLUMNS
    )
    if tuple(frame.columns) != columns:
        raise ValueError("Не соответствует исходная схема столбцов.")
    if len(frame) != expected_rows:
        raise ValueError(
            f"Ожидалось {expected_rows:,} строк, получено {len(frame):,}."
        )


def validate_raw_data(frame: pd.DataFrame) -> None:
    """Проверяет значения перед изменением исходных полей"""
    validate_source_files(frame)
    required = [c for c in RAW_COLUMNS if c not in COORDINATE_COLUMNS]
    if frame[required].isna().any().any():
        raise ValueError("Пропуски в обязательных исходных полях.")

    for column, lower, upper in (
        ("latitude", -90, 90),
        ("longitude", -180, 180),
    ):
        values = frame[column]
        if not pd.api.types.is_numeric_dtype(values):
            raise ValueError(f"Координата {column} должна быть числом.")
        if not values.dropna().between(lower, upper).all():
            raise ValueError(f"Недопустимый диапазон {column}.")
    if not frame["latitude"].isna().equals(frame["longitude"].isna()):
        raise ValueError("Обнаружены неполные координатные пары.")

    for column in ("start time", "end time"):
        values = frame[column]
        if not pd.api.types.is_datetime64_any_dtype(values):
            raise ValueError(f"Поле {column} не имеет временного типа.")
        if values.dt.tz is not None:
            raise ValueError(f"Неожиданный часовой пояс в {column}.")
    if (frame["end time"] < frame["start time"]).any():
        raise ValueError("Обнаружены отрицательные длительности.")

    ids = pd.Series(frame["user id"].unique())
    if not ids.map(lambda value: isinstance(value, str)).all():
        raise ValueError("Идентификаторы устройств должны быть строками.")
    if not ids.str.fullmatch(r"[0-9a-fA-F]{32}").all():
        raise ValueError("Не соответствует формат идентификаторов устройств.")


def validate_source_files(frame: pd.DataFrame) -> None:
    """Проверяет наличие и допустимость имён исходных файлов"""
    if SOURCE_FILE_COLUMN not in frame:
        raise ValueError("Отсутствует поле source_file.")
    if not frame[SOURCE_FILE_COLUMN].isin(SOURCE_FILES).all():
        raise ValueError("Неизвестный исходный файл в source_file.")


def checked_integer(values: pd.Series, dtype: str) -> pd.Series:
    """Преобразует целые значения без округления и переполнения"""
    bounds = np.iinfo(np.dtype(dtype))
    if (
        not pd.api.types.is_numeric_dtype(values)
        or values.isna().any()
        or not values.between(bounds.min, bounds.max).all()
        or not (values % 1 == 0).all()
    ):
        raise ValueError(
            f"Невозможно безопасно привести {values.name} к {dtype}."
        )
    return values.astype(dtype)


def validate_processed_data(
    frame: pd.DataFrame,
    *,
    expected_rows: int,
    expected_devices: int,
    expected_stations: int,
    expected_missing: int,
) -> None:
    """Проверяет итоговую схему и основные инварианты датасета"""
    if list(frame.columns) != PROCESSED_COLUMNS:
        raise ValueError("Не соответствует итоговая схема.")
    if frame.dtypes.astype(str).to_dict() != PROCESSED_DTYPES:
        raise ValueError("Не соответствуют итоговые типы данных.")
    if len(frame) != expected_rows:
        raise ValueError("Неверное количество итоговых строк.")
    nullable = ["station_id", *COORDINATE_COLUMNS]
    required = [c for c in PROCESSED_COLUMNS if c not in nullable]
    if frame[required].isna().any().any():
        raise ValueError("Пропуски в обязательных итоговых полях.")

    missing = frame["latitude"].isna()
    if int(missing.sum()) != expected_missing:
        raise ValueError("Изменилось количество записей без координат.")
    for column in ("longitude", "station_id"):
        if not missing.equals(frame[column].isna()):
            raise ValueError("Не согласованы пропуски станции и координат.")

    if frame["device_id"].nunique() != expected_devices:
        raise ValueError("Изменилось количество устройств.")
    stations = (
        frame.loc[~missing, ["station_id", *COORDINATE_COLUMNS]]
        .drop_duplicates()
        .sort_values(COORDINATE_COLUMNS)
    )
    if len(stations) != expected_stations:
        raise ValueError("Неверное число уникальных соответствий станций.")
    if stations.duplicated(COORDINATE_COLUMNS).any():
        raise ValueError("Одной паре координат соответствует несколько ID.")
    if not np.array_equal(
        stations["station_id"].to_numpy(dtype=np.int64),
        np.arange(1, expected_stations + 1),
    ):
        raise ValueError("Нарушена нумерация станций.")

    if (frame.duplicated(DEDUPLICATION_COLUMNS) & ~missing).any():
        raise ValueError("Остались дубликаты с известными координатами.")
    if not frame["start_time"].is_monotonic_increasing:
        raise ValueError("Нарушен хронологический порядок.")
    if not np.array_equal(
        frame["record_id"].to_numpy(), np.arange(1, len(frame) + 1)
    ):
        raise ValueError("Нарушена последовательность record_id.")
    duration = (frame["end_time"] - frame["start_time"]).dt.total_seconds()
    if (duration < 0).any() or not np.array_equal(
        duration.to_numpy(), frame["duration_seconds"].to_numpy()
    ):
        raise ValueError("Неверно рассчитана длительность.")
    validate_source_files(frame)
    checks = {
        "has_geo": ~missing,
        "hour": frame["start_time"].dt.hour,
        "dow": frame["start_time"].dt.dayofweek,
        "is_weekend": frame["start_time"].dt.dayofweek >= 5,
        "is_zero_duration": duration.eq(0),
    }
    for column, expected in checks.items():
        if not np.array_equal(frame[column].to_numpy(), expected.to_numpy()):
            raise ValueError(f"Неверно рассчитано поле {column}.")
    if (frame["active_sessions_at_start"] < 0).any():
        raise ValueError("Отрицательный счётчик активных сессий.")


def write_verified_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Записывает файл только после точной проверки повторного чтения"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.parquet")
    try:
        frame.to_parquet(
            temporary,
            engine=PARQUET_ENGINE,
            compression=PARQUET_COMPRESSION,
            index=False,
        )
        restored = pd.read_parquet(temporary, engine=PARQUET_ENGINE)
        pd.testing.assert_frame_equal(
            frame, restored, check_dtype=True, check_exact=True
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
