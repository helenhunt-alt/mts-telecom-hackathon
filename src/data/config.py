"""Настройки общей подготовки данных."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_DIR / "data" / "raw"
INTERIM_DIR = PROJECT_DIR / "data" / "interim"
PROCESSED_PATH = PROJECT_DIR / "data" / "processed" / "sessions.parquet"

# Контрольные значения из аудита исходного датасета.
EXPECTED_ROWS = {
    "data_10.16~10.31": 577_102,
    "data_10.1~10.15": 464_572,
    "data_11.16~11.30": 586_945,
    "data_11.1~11.15": 520_530,
    "data_6.16~6.30": 617_629,
    "data_6.1~6.15": 611_506,
    "data_7.16~7.31": 635_362,
    "data_7.1~7.15": 620_830,
    "data_8.16~8.31": 591_942,
    "data_8.1~8.15": 590_585,
    "data_9.16~9.30": 573_139,
    "data_9.1~9.15": 562_779,
}
EXPECTED_TOTAL = sum(EXPECTED_ROWS.values())
EXPECTED_DEVICES = 9_739
EXPECTED_STATIONS = 3_042
EXPECTED_MISSING = 716_301

COLUMN_MAPPING = {
    "month": "source_month",
    "date": "source_date",
    "start time": "start_time",
    "end time": "end_time",
    "latitude": "latitude",
    "longitude": "longitude",
    "user id": "device_id",
}
RAW_COLUMNS = tuple(COLUMN_MAPPING)
SOURCE_FILE_COLUMN = "source_file"
SOURCE_FILES = tuple(f"{stem}.xlsx" for stem in EXPECTED_ROWS)
COORDINATE_COLUMNS = ["latitude", "longitude"]
DEDUPLICATION_COLUMNS = list(COLUMN_MAPPING.values())
PROCESSED_DTYPES = {
    "record_id": "int32",
    "device_id": "object",
    "active_sessions_at_start": "int32",
    "station_id": "Int16",
    "latitude": "float64",
    "longitude": "float64",
    "start_time": "datetime64[ns]",
    "end_time": "datetime64[ns]",
    "duration_seconds": "int32",
    "source_month": "int32",
    "source_date": "int8",
    "has_geo": "bool",
    "hour": "int8",
    "dow": "int8",
    "is_weekend": "bool",
    "is_zero_duration": "bool",
    "source_file": "object",
}
PROCESSED_COLUMNS = list(PROCESSED_DTYPES)
PARQUET_ENGINE = "pyarrow"
PARQUET_COMPRESSION = "snappy"
