"""Проверки согласованных правил подготовки на синтетических данных"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_preparation.src import prepare
from data_preparation.src.config import (
    PROCESSED_DTYPES,
    RAW_COLUMNS,
    SOURCE_FILES,
)
from data_preparation.src.prepare import (
    calculate_active_sessions,
    transform_data,
)
from data_preparation.src.validation import validate_processed_data


def make_raw() -> pd.DataFrame:
    """Создаёт пример с дубликатами, пропусками и пересечениями."""
    device = "a" * 32
    other = "b" * 32
    records = [
        (15, "10:00", "10:30", 31.2, 121.2, device),
        (15, "10:00", "10:30", 31.2, 121.2, device),
        (16, "10:00", "10:30", 31.2, 121.2, device),
        (15, "10:10", "10:20", 31.1, 121.1, device),
        (15, "10:10", "10:40", 31.2, 121.2, device),
        (15, "10:20", "10:20", np.nan, np.nan, device),
        (15, "10:20", "10:20", np.nan, np.nan, device),
        (15, "10:30", "10:45", 31.2, 121.2, device),
        (15, "11:00", "11:15", 31.2, 121.2, device),
        (15, "10:20", "10:40", 31.2, 121.2, other),
    ]
    frame = pd.DataFrame(
        [(201406, *record) for record in records], columns=RAW_COLUMNS
    )
    for column in ("start time", "end time"):
        frame[column] = pd.to_datetime("2014-06-15 " + frame[column])
    frame["source_file"] = SOURCE_FILES[0]
    return frame


def test_transform_data() -> None:
    raw = make_raw()
    original = raw.copy(deep=True)
    result = transform_data(raw)
    validate_processed_data(
        result,
        expected_rows=9,
        expected_devices=2,
        expected_stations=2,
        expected_missing=2,
    )
    assert result.dtypes.astype(str).to_dict() == PROCESSED_DTYPES
    assert result["active_sessions_at_start"].tolist() == [
        0,
        0,
        2,
        2,
        3,
        3,
        0,
        1,
        0,
    ]
    assert result["duration_seconds"].tolist() == [
        1800,
        1800,
        600,
        1800,
        0,
        0,
        1200,
        900,
        900,
    ]
    assert result["source_date"].tolist() == [15, 16] + [15] * 7
    assert result.loc[0, "station_id"] == 2
    assert result.loc[2, "station_id"] == 1
    pd.testing.assert_frame_equal(raw, original)
    pd.testing.assert_frame_equal(result, transform_data(raw))


def test_different_source_month_preserved() -> None:
    """Сохраняет совпадающие сессии с разными исходными месяцами."""
    raw = make_raw().iloc[[0, 1]].copy().reset_index(drop=True)
    raw.loc[1, "month"] = 201407
    result = transform_data(raw)
    assert result["source_month"].tolist() == [201406, 201407]
    assert result["active_sessions_at_start"].tolist() == [0, 0]


def test_active_sessions_against_direct_count() -> None:
    """Сверяет бинарный поиск с прямым подсчётом на случайных данных."""
    rng = np.random.default_rng(42)
    start = rng.integers(0, 20, 200)
    end = start + rng.integers(0, 10, 200)
    device = rng.choice(["a", "b", "c"], 200)
    frame = pd.DataFrame(
        {
            "device_id": device,
            "start_time": pd.to_datetime(start, unit="s"),
            "end_time": pd.to_datetime(end, unit="s"),
        }
    )
    expected = [
        int(((device == current) & (start < time) & (end > time)).sum())
        for current, time in zip(device, start)
    ]
    assert calculate_active_sessions(frame).tolist() == expected


def test_partial_coordinates_rejected() -> None:
    raw = make_raw()
    raw.loc[0, "latitude"] = np.nan
    with pytest.raises(ValueError, match="неполные координатные пары"):
        transform_data(raw)


def test_negative_duration_rejected() -> None:
    raw = make_raw()
    raw.loc[0, "end time"] = raw.loc[0, "start time"] - pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="отрицательные длительности"):
        transform_data(raw)


def test_fractional_duration_rejected() -> None:
    raw = make_raw()
    raw.loc[0, "end time"] += pd.Timedelta(milliseconds=500)
    with pytest.raises(ValueError, match="duration_seconds"):
        transform_data(raw)


def test_basic_features_and_provenance() -> None:
    """Проверяет флаги, календарь и происхождение после сортировки."""
    raw = make_raw().iloc[[5, 0, 1, 3]].copy().reset_index(drop=True)
    raw["source_file"] = [
        SOURCE_FILES[1],
        SOURCE_FILES[0],
        SOURCE_FILES[1],
        SOURCE_FILES[0],
    ]
    # Одинаковые сессии из разных файлов - один полный дубль.
    raw.loc[3, "start time"] = pd.Timestamp("2014-06-16 00:00:00")
    raw.loc[3, "end time"] = pd.Timestamp("2014-06-16 00:00:01")
    result = transform_data(raw)
    assert result["source_file"].tolist() == [
        SOURCE_FILES[0],
        SOURCE_FILES[1],
        SOURCE_FILES[0],
    ]
    assert result["has_geo"].tolist() == [True, False, True]
    assert result["hour"].tolist() == [10, 10, 0]
    assert result["dow"].tolist() == [6, 6, 0]
    assert result["is_weekend"].tolist() == [True, True, False]
    assert result["is_zero_duration"].tolist() == [False, True, False]
    validate_processed_data(
        result,
        expected_rows=3,
        expected_devices=1,
        expected_stations=2,
        expected_missing=1,
    )


@pytest.mark.parametrize(
    "column, value",
    [
        ("has_geo", False),
        ("hour", 23),
        ("dow", 2),
        ("is_weekend", False),
        ("is_zero_duration", True),
        ("source_file", "unknown.xlsx"),
    ],
)
def test_invalid_basic_features_rejected(column: str, value: object) -> None:
    """Проверяет отклонение неверных производных полей."""
    result = transform_data(make_raw())
    result.loc[0, column] = value
    with pytest.raises(ValueError):
        validate_processed_data(
            result,
            expected_rows=9,
            expected_devices=2,
            expected_stations=2,
            expected_missing=2,
        )


def test_load_source_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Проверяет присвоение имени XLSX и порядок загрузки."""
    stems = [Path(name).stem for name in SOURCE_FILES[:2]]
    paths = [tmp_path / f"{stem}.parquet" for stem in sorted(stems)]
    expected_rows = {stem: 1 for stem in stems}
    for path in paths:
        path.touch()
    raw = make_raw().loc[[0], list(RAW_COLUMNS)].copy()
    monkeypatch.setattr(prepare, "EXPECTED_ROWS", expected_rows)
    monkeypatch.setattr(
        "data_preparation.src.validation.EXPECTED_ROWS", expected_rows
    )
    monkeypatch.setattr(pd, "read_parquet", lambda *args, **kwargs: raw.copy())
    result = prepare.load_interim_data(tmp_path)
    assert result["source_file"].tolist() == [
        path.with_suffix(".xlsx").name for path in paths
    ]
    assert tuple(result.columns) == (*RAW_COLUMNS, "source_file")
