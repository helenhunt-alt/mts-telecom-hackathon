"""Проверки загрузки и сборки компактных модельных данных."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from src.model_data import (
    COMPACT_FEATURE_FILENAMES,
    MODEL_DATA_FORMAT_VERSION,
    MODEL_KEY_COLUMNS,
    TARGET_COLUMN,
    assemble_model_block,
    calculate_file_hash,
    load_model_block,
    load_model_metadata,
    validate_model_block,
)

from data_preparation.src.config import PARQUET_COMPRESSION, PARQUET_ENGINE


@pytest.fixture
def model_example():
    """Две станции и четыре часа на границе буднего и выходного дня."""
    cutoff = pd.Timestamp("2014-07-04 22:00")
    intervals = pd.date_range(
        cutoff, periods=4, freq="h", name="interval_start"
    )
    stations = pd.Index([1, 2], dtype=np.int16, name="station_id")
    target = pd.DataFrame(
        {
            "station_id": np.repeat(stations.to_numpy(), len(intervals)),
            "interval_start": np.tile(intervals.to_numpy(), len(stations)),
            "history_cutoff": cutoff,
            TARGET_COLUMN: np.arange(8, dtype=np.float64) / 2,
        }
    )
    target["history_cutoff"] = target["history_cutoff"].astype("datetime64[ns]")
    hour_index = pd.MultiIndex.from_product(
        [stations, range(24)], names=["station_id", "hour"]
    )
    day_type_index = pd.MultiIndex.from_product(
        [stations, range(2), range(24)],
        names=["station_id", "is_weekend", "hour"],
    )
    compact = {
        ("station_id",): pd.DataFrame(
            {"station_mean": np.array([0.0, np.nan], dtype=np.float32)},
            index=stations,
        ),
        ("station_id", "hour"): pd.DataFrame(
            {"hour_mean": np.arange(48, dtype=np.float32)},
            index=hour_index,
        ),
        ("station_id", "is_weekend", "hour"): pd.DataFrame(
            {"day_type_mean": np.arange(96, dtype=np.float32)},
            index=day_type_index,
        ),
        ("interval_start",): pd.DataFrame(
            {
                "hour": intervals.hour.to_numpy(dtype=np.int8),
                "is_weekend": (intervals.dayofweek >= 5).astype(np.int8),
            },
            index=intervals,
        ),
    }
    records = []
    for keys, table in compact.items():
        for name in table.columns:
            records.append(
                {
                    "feature_name": name,
                    "feature_group": ", ".join(keys),
                    "source_column": name,
                    "join_keys": ", ".join(keys),
                    "dtype": str(table[name].dtype),
                }
            )
    schema = pd.DataFrame(records).set_index("feature_name")
    plan = pd.DataFrame(
        {
            "history_cutoff": [cutoff],
            "target_end": [intervals[-1] + pd.Timedelta(hours=1)],
            "n_known_stations": [len(stations)],
            "n_target_rows": [len(target)],
        }
    ).set_index("history_cutoff")
    return cutoff, target, compact, schema, plan


def test_assembly_preserves_values_and_types(model_example):
    cutoff, target, compact, schema, _ = model_example
    result = assemble_model_block(target, compact, schema, cutoff)

    assert result.columns.tolist() == (
        target.columns.tolist() + schema.index.tolist()
    )
    assert result["station_mean"].dtype == np.float32
    assert result["hour"].dtype == np.int8
    np.testing.assert_array_equal(
        result["hour_mean"], [22, 23, 0, 1, 46, 47, 24, 25]
    )
    np.testing.assert_array_equal(
        result["day_type_mean"], [22, 23, 24, 25, 70, 71, 72, 73]
    )
    np.testing.assert_array_equal(
        result["is_weekend"], [0, 0, 1, 1, 0, 0, 1, 1]
    )
    assert result["station_mean"].iloc[:4].eq(0).all()
    assert result["station_mean"].iloc[4:].isna().all()

    diagnostics = validate_model_block(result, target, compact, schema)
    assert diagnostics.loc["station_mean", "n_missing_values"] == 4
    assert diagnostics.loc["station_mean", "missing_pct"] == 50
    assert diagnostics["n_missing_values"].sum() == 4


def test_assembly_rejects_missing_key(model_example):
    cutoff, target, compact, schema, _ = model_example
    compact[("station_id",)] = compact[("station_id",)].iloc[:1]
    with pytest.raises(ValueError, match="Не найдены признаки"):
        assemble_model_block(target, compact, schema, cutoff)


def test_assembly_rejects_duplicate_key(model_example):
    cutoff, target, compact, schema, _ = model_example
    station_table = compact[("station_id",)]
    compact[("station_id",)] = pd.concat(
        [station_table, station_table.iloc[:1]]
    )
    with pytest.raises(ValueError, match="Некорректные ключи"):
        assemble_model_block(target, compact, schema, cutoff)


def test_assembly_rejects_wrong_cutoff(model_example):
    cutoff, target, compact, schema, _ = model_example
    with pytest.raises(ValueError, match="Некорректная граница истории"):
        assemble_model_block(
            target, compact, schema, cutoff + pd.Timedelta(hours=1)
        )


def test_assembly_rejects_missing_feature(model_example):
    cutoff, target, compact, schema, _ = model_example
    compact[("station_id",)] = compact[("station_id",)].drop(
        columns="station_mean"
    )
    with pytest.raises(ValueError, match="Некорректный состав признаков"):
        assemble_model_block(target, compact, schema, cutoff)


def test_validation_rejects_infinite_value(model_example):
    cutoff, target, compact, schema, _ = model_example
    result = assemble_model_block(target, compact, schema, cutoff)
    result.loc[0, "hour_mean"] = np.inf
    with pytest.raises(ValueError, match="Бесконечные значения"):
        validate_model_block(result, target, compact, schema)


def test_validation_rejects_wrong_mapping(model_example):
    cutoff, target, compact, schema, _ = model_example
    result = assemble_model_block(target, compact, schema, cutoff)
    result.loc[0, "hour_mean"] = 999.0
    with pytest.raises(AssertionError):
        validate_model_block(result, target, compact, schema)


@pytest.fixture
def saved_example(tmp_path: Path, model_example):
    """Сохраняет синтетический набор в действующем формате Parquet и JSON."""
    pytest.importorskip("pyarrow")
    cutoff, target, compact, schema, plan = model_example
    block_dir = tmp_path / cutoff.strftime("%Y-%m")
    block_dir.mkdir()

    tables = {
        tmp_path / "feature_schema.parquet": schema.reset_index(),
        tmp_path / "block_plan.parquet": plan.reset_index(),
        block_dir / "target.parquet": target,
    }
    for keys, filename in COMPACT_FEATURE_FILENAMES.items():
        tables[block_dir / filename] = compact[keys].reset_index()

    records = []
    for path, table in tables.items():
        table.to_parquet(
            path,
            engine=PARQUET_ENGINE,
            compression=PARQUET_COMPRESSION,
            index=False,
        )
        records.append(
            {
                "file": path.relative_to(tmp_path).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": calculate_file_hash(path),
            }
        )
    manifest = {
        "format_version": MODEL_DATA_FORMAT_VERSION,
        "periods": {"model_cutoffs": [cutoff.isoformat()]},
        "model_data": {
            "target_column": TARGET_COLUMN,
            "key_columns": MODEL_KEY_COLUMNS,
            "n_features": len(schema),
            "n_blocks": len(plan),
            "n_observations": len(target),
        },
        "files": records,
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path, calculate_file_hash(manifest_path), cutoff, model_example


def test_load_and_assemble_roundtrip(saved_example):
    data_dir, version, cutoff, example = saved_example
    (
        _, expected_target, expected_compact, expected_schema, expected_plan
    ) = example
    _, schema, plan = load_model_metadata(data_dir, version)
    pd.testing.assert_frame_equal(schema, expected_schema, check_exact=True)
    pd.testing.assert_frame_equal(plan, expected_plan, check_exact=True)
    target, compact = load_model_block(data_dir, cutoff, schema, plan, 60)
    pd.testing.assert_frame_equal(target, expected_target, check_exact=True)
    for keys, table in compact.items():
        pd.testing.assert_frame_equal(
            table, expected_compact[keys], check_exact=True, check_freq=False
        )
    restored = assemble_model_block(target, compact, schema, cutoff)
    expected = assemble_model_block(
        expected_target, expected_compact, schema, cutoff
    )
    pd.testing.assert_frame_equal(restored, expected, check_exact=True)


def test_rejects_wrong_manifest_version(saved_example):
    data_dir, _, _, _ = saved_example
    with pytest.raises(ValueError, match="Версия модельных данных не совпадает"):
        load_model_metadata(data_dir, "0" * 64)


def test_rejects_missing_file(saved_example):
    data_dir, version, cutoff, _ = saved_example
    (data_dir / cutoff.strftime("%Y-%m") / "target.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="Отсутствует файл"):
        load_model_metadata(data_dir, version)


def test_rejects_changed_file_size(saved_example):
    data_dir, version, cutoff, _ = saved_example
    path = data_dir / cutoff.strftime("%Y-%m") / "target.parquet"
    with path.open("ab") as file:
        file.write(b"x")
    with pytest.raises(ValueError, match="Изменился размер файла"):
        load_model_metadata(data_dir, version)


def test_rejects_changed_file_hash(saved_example):
    data_dir, version, cutoff, _ = saved_example
    path = data_dir / cutoff.strftime("%Y-%m") / "target.parquet"
    content = bytearray(path.read_bytes())
    content[-1] ^= 1
    path.write_bytes(content)
    with pytest.raises(ValueError, match="Не совпадает контрольная сумма"):
        load_model_metadata(data_dir, version)
