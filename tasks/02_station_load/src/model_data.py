"""Загрузка, сборка и проверка модельных данных станций."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_preparation.src.config import PARQUET_ENGINE

TARGET_COLUMN = "mean_active_sessions"
MODEL_KEY_COLUMNS = ["station_id", "interval_start", "history_cutoff"]
MODEL_DATA_FORMAT_VERSION = "1.0"
ASSEMBLY_CHECK_SAMPLE_SIZE = 1024
ASSEMBLY_CHECK_RANDOM_STATE = 42

COMPACT_FEATURE_FILENAMES = {
    ("station_id",): "station_features.parquet",
    ("station_id", "hour"): "hour_features.parquet",
    ("station_id", "is_weekend", "hour"): "day_type_hour_features.parquet",
    ("interval_start",): "calendar_features.parquet",
}


def calculate_file_hash(path: Path, algorithm: str = "sha256") -> str:
    """Рассчитывает контрольную сумму файла."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, algorithm).hexdigest()


def load_model_metadata(
    data_dir: Path,
    expected_version: str,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Загружает метаданные и проверяет целостность набора данных."""
    manifest_path = data_dir / "manifest.json"

    if calculate_file_hash(manifest_path) != expected_version:
        raise ValueError("Версия модельных данных не совпадает.")

    with manifest_path.open("r", encoding="utf-8") as file:
        manifest = json.load(file)

    if manifest["format_version"] != MODEL_DATA_FORMAT_VERSION:
        raise ValueError("Неподдерживаемая версия формата данных.")

    model_info = manifest["model_data"]
    if (
        model_info["target_column"] != TARGET_COLUMN
        or model_info["key_columns"] != MODEL_KEY_COLUMNS
    ):
        raise ValueError(
            "Ключи или целевая переменная не соответствуют формату."
        )

    cutoffs = pd.to_datetime(manifest["periods"]["model_cutoffs"])
    expected_files = {"feature_schema.parquet", "block_plan.parquet"}

    for cutoff in cutoffs:
        block_name = cutoff.strftime("%Y-%m")
        expected_files.add(f"{block_name}/target.parquet")
        expected_files.update(
            f"{block_name}/{filename}"
            for filename in COMPACT_FEATURE_FILENAMES.values()
        )

    registered_files = [record["file"] for record in manifest["files"]]
    if (
        len(registered_files) != len(expected_files)
        or set(registered_files) != expected_files
    ):
        raise ValueError("Состав файлов не соответствует манифесту.")

    for record in manifest["files"]:
        path = data_dir / record["file"]
        if not path.is_file():
            raise FileNotFoundError(f"Отсутствует файл: {record['file']}")
        if path.stat().st_size != record["size_bytes"]:
            raise ValueError(f"Изменился размер файла: {record['file']}")
        if calculate_file_hash(path) != record["sha256"]:
            raise ValueError(
                f"Не совпадает контрольная сумма: {record['file']}"
            )

    feature_schema = pd.read_parquet(
        data_dir / "feature_schema.parquet",
        engine=PARQUET_ENGINE,
    ).set_index("feature_name")
    block_plan = pd.read_parquet(
        data_dir / "block_plan.parquet",
        engine=PARQUET_ENGINE,
    ).set_index("history_cutoff")

    if not feature_schema.index.is_unique or not block_plan.index.is_unique:
        raise ValueError(
            "Реестр или план блоков содержит повторяющиеся ключи."
        )
    reserved_columns = MODEL_KEY_COLUMNS + [TARGET_COLUMN]
    if not feature_schema.index.intersection(reserved_columns).empty:
        raise ValueError("Реестр признаков пересекается с ключами или target.")
    if len(feature_schema) != model_info["n_features"]:
        raise ValueError("Количество признаков не соответствует манифесту.")
    if len(block_plan) != model_info["n_blocks"]:
        raise ValueError("Количество блоков не соответствует манифесту.")
    if not np.array_equal(block_plan.index.to_numpy(), cutoffs.to_numpy()):
        raise ValueError("Границы истории не соответствуют манифесту.")
    if block_plan["n_target_rows"].sum() != model_info["n_observations"]:
        raise ValueError("Количество наблюдений не соответствует манифесту.")

    return manifest, feature_schema, block_plan


def load_model_block(
    data_dir: Path,
    cutoff: pd.Timestamp,
    feature_schema: pd.DataFrame,
    block_plan: pd.DataFrame,
    interval_minutes: int,
) -> tuple[pd.DataFrame, dict[tuple[str, ...], pd.DataFrame]]:
    """Загружает целевые наблюдения и компактные признаки одного блока."""
    if cutoff not in block_plan.index:
        raise ValueError("Исторический срез отсутствует в плане.")
    if interval_minutes <= 0:
        raise ValueError(
            "Продолжительность интервала должна быть положительной."
        )

    block_dir = data_dir / cutoff.strftime("%Y-%m")
    target = pd.read_parquet(
        block_dir / "target.parquet",
        engine=PARQUET_ENGINE,
    )
    expected_columns = MODEL_KEY_COLUMNS + [TARGET_COLUMN]
    plan = block_plan.loc[cutoff]

    if target.columns.tolist() != expected_columns:
        raise ValueError("Некорректный состав столбцов целевой таблицы.")
    if len(target) != plan["n_target_rows"]:
        raise ValueError(
            "Количество целевых наблюдений не соответствует плану."
        )
    if not target["history_cutoff"].eq(cutoff).all():
        raise ValueError("Некорректная граница истории целевого блока.")
    target_values = target[TARGET_COLUMN]
    if not np.isfinite(target_values).all() or not target_values.ge(0).all():
        raise ValueError("Целевая переменная содержит недопустимые значения.")

    compact_tables = {}
    for join_keys, filename in COMPACT_FEATURE_FILENAMES.items():
        table = pd.read_parquet(
            block_dir / filename,
            engine=PARQUET_ENGINE,
        ).set_index(list(join_keys))
        expected_schema = feature_schema.loc[
            feature_schema["join_keys"].eq(", ".join(join_keys))
        ]

        if not table.index.is_unique or not table.columns.is_unique:
            raise ValueError(f"Неуникальные ключи или признаки: {filename}")
        if table.columns.tolist() != expected_schema.index.tolist():
            raise ValueError(
                f"Состав признаков не соответствует реестру: {filename}"
            )
        actual_dtypes = table.dtypes.astype(str).to_dict()
        if actual_dtypes != expected_schema["dtype"].to_dict():
            raise ValueError(
                f"Типы признаков не соответствуют реестру: {filename}"
            )

        compact_tables[join_keys] = table

    station_index = compact_tables[("station_id",)].index
    target_intervals = pd.date_range(
        start=cutoff,
        end=plan["target_end"],
        freq=pd.Timedelta(minutes=interval_minutes),
        inclusive="left",
        name="interval_start",
    )
    calendar_index = compact_tables[("interval_start",)].index

    if not calendar_index.equals(target_intervals):
        raise ValueError("Календарные интервалы не соответствуют плану.")
    if len(station_index) != plan["n_known_stations"]:
        raise ValueError(
            "Количество известных станций не соответствует плану."
        )

    if not np.array_equal(
        target["station_id"].to_numpy(),
        np.repeat(station_index.to_numpy(), len(target_intervals)),
    ):
        raise ValueError("Нарушена сетка целевых станций.")
    if not np.array_equal(
        target["interval_start"].to_numpy(),
        np.tile(target_intervals.to_numpy(), len(station_index)),
    ):
        raise ValueError("Нарушена сетка целевых интервалов.")

    return target, compact_tables


def assemble_model_block(
    target: pd.DataFrame,
    compact_tables: dict[tuple[str, ...], pd.DataFrame],
    feature_schema: pd.DataFrame,
    cutoff: pd.Timestamp,
) -> pd.DataFrame:
    """Собирает модельный блок позиционным сопоставлением признаков."""
    target_columns = MODEL_KEY_COLUMNS + [TARGET_COLUMN]
    feature_names = feature_schema.index.tolist()
    expected_columns = target_columns + feature_names

    if target.columns.tolist() != target_columns:
        raise ValueError("Некорректный состав столбцов целевой таблицы.")
    if not target["history_cutoff"].eq(cutoff).all():
        raise ValueError("Некорректная граница истории целевого блока.")
    if not target["interval_start"].ge(cutoff).all():
        raise ValueError("Целевые интервалы предшествуют границе истории.")
    if len(set(expected_columns)) != len(expected_columns):
        raise ValueError(
            "Обнаружены повторяющиеся названия признаков или ключей."
        )
    if set(compact_tables) != set(COMPACT_FEATURE_FILENAMES):
        raise ValueError("Некорректный состав компактных таблиц.")

    column_data = {
        column: target[column].to_numpy(copy=False)
        for column in target_columns
    }
    target_key_values = {
        "station_id": target["station_id"].to_numpy(copy=False),
        "interval_start": target["interval_start"].to_numpy(copy=False),
        "hour": target["interval_start"].dt.hour.to_numpy(dtype=np.int8),
        "is_weekend": (target["interval_start"].dt.dayofweek >= 5).to_numpy(
            dtype=np.int8
        ),
    }

    for join_keys, table in compact_tables.items():
        if tuple(table.index.names) != join_keys or not table.index.is_unique:
            raise ValueError(f"Некорректные ключи таблицы: {join_keys}")
        if not table.columns.is_unique:
            raise ValueError(f"Повторяющиеся признаки таблицы: {join_keys}")
        expected_schema = feature_schema.loc[
            feature_schema["join_keys"].eq(", ".join(join_keys))
        ]
        if table.columns.tolist() != expected_schema.index.tolist():
            raise ValueError(f"Некорректный состав признаков: {join_keys}")

        if len(join_keys) == 1:
            key = join_keys[0]
            lookup_index = pd.Index(target_key_values[key], name=key)
        else:
            lookup_index = pd.MultiIndex.from_arrays(
                [target_key_values[key] for key in join_keys],
                names=list(join_keys),
            )

        positions = table.index.get_indexer(lookup_index)
        if (positions < 0).any():
            raise ValueError(f"Не найдены признаки для ключей {join_keys}.")

        for column in table.columns:
            source_values = table[column].to_numpy(copy=False)
            column_data[column] = source_values[positions]

        del lookup_index, positions

    if set(column_data) != set(expected_columns):
        raise ValueError("Состав собранных столбцов не соответствует реестру.")

    return pd.DataFrame(
        {column: column_data[column] for column in expected_columns},
        index=target.index,
        copy=False,
    )


def validate_model_block(
    model_block: pd.DataFrame,
    target: pd.DataFrame,
    compact_tables: dict[tuple[str, ...], pd.DataFrame],
    feature_schema: pd.DataFrame,
) -> pd.DataFrame:
    """Проверяет модельный блок и возвращает диагностику пропусков."""
    target_columns = MODEL_KEY_COLUMNS + [TARGET_COLUMN]
    feature_names = feature_schema.index.tolist()
    expected_columns = target_columns + feature_names

    if model_block.shape != (len(target), len(expected_columns)):
        raise ValueError(
            "Размер модельного блока не соответствует ожидаемому."
        )
    if model_block.columns.tolist() != expected_columns:
        raise ValueError("Столбцы модельного блока не соответствуют реестру.")
    if target.empty:
        raise ValueError("Целевой блок пуст.")

    pd.testing.assert_index_equal(model_block.index, target.index)
    for column in target_columns:
        pd.testing.assert_series_equal(
            model_block[column], target[column], check_exact=True
        )

    actual_dtypes = model_block.dtypes.loc[feature_names].astype(str)
    if actual_dtypes.to_dict() != feature_schema["dtype"].to_dict():
        raise ValueError("Типы модельных признаков не соответствуют реестру.")

    missing_records = []
    for feature_name, feature_info in feature_schema.iterrows():
        values = model_block[feature_name].to_numpy(copy=False)
        if np.isinf(values).any():
            raise ValueError(f"Бесконечные значения признака: {feature_name}")
        n_missing = int(np.isnan(values).sum())
        missing_records.append(
            {
                "feature_name": feature_name,
                "feature_group": feature_info["feature_group"],
                "n_missing_values": n_missing,
                "missing_pct": n_missing / len(values) * 100,
            }
        )

    rng = np.random.default_rng(ASSEMBLY_CHECK_RANDOM_STATE)
    sample_size = min(ASSEMBLY_CHECK_SAMPLE_SIZE, len(target))
    sample_positions = np.sort(
        rng.choice(len(target), size=sample_size, replace=False)
    )
    control_sample = target.iloc[sample_positions].reset_index(drop=True)

    # Календарная таблица содержит ключи hour и is_weekend.
    join_order = (
        ("interval_start",),
        ("station_id",),
        ("station_id", "hour"),
        ("station_id", "is_weekend", "hour"),
    )
    for join_keys in join_order:
        control_sample = control_sample.merge(
            compact_tables[join_keys],
            how="left",
            left_on=list(join_keys),
            right_index=True,
            validate="many_to_one",
            sort=False,
        )
        if len(control_sample) != sample_size:
            raise ValueError(
                "Контрольное объединение изменило количество строк."
            )

    actual_sample = model_block.iloc[sample_positions].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        actual_sample, control_sample[expected_columns], check_exact=True
    )

    return pd.DataFrame(missing_records).set_index("feature_name")
