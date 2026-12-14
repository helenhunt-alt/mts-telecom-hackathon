"""Конвертация исходных XLSX в промежуточный Parquet"""

import logging
from pathlib import Path
from time import perf_counter

import pandas as pd

from data_preparation.src.config import EXPECTED_ROWS, INTERIM_DIR, RAW_DIR
from data_preparation.src.validation import (
    find_input_files,
    validate_raw_structure,
    write_verified_parquet,
)

LOGGER = logging.getLogger(__name__)


def convert_to_parquet(
    source_file: Path, target_file: Path, expected_rows: int
) -> None:
    """Конвертирует один файл без изменения содержимого и порядка строк"""
    with pd.ExcelFile(source_file, engine="openpyxl") as workbook:
        if len(workbook.sheet_names) != 1:
            raise ValueError(f"Ожидался один лист: {source_file.name}")
        frame = pd.read_excel(workbook)
    validate_raw_structure(frame, expected_rows)
    write_verified_parquet(frame, target_file)


def convert_raw_data(raw_dir: Path, interim_dir: Path) -> None:
    """Преобразует все проверенные исходные файлы"""
    files = find_input_files(raw_dir, ".xlsx")
    started = perf_counter()
    for number, source_file in enumerate(files, start=1):
        convert_to_parquet(
            source_file,
            interim_dir / source_file.with_suffix(".parquet").name,
            EXPECTED_ROWS[source_file.stem],
        )
        LOGGER.info(
            "[%d/%d] %s — успешно", number, len(files), source_file.name
        )
    LOGGER.info("Конвертация завершена за %.2f с", perf_counter() - started)


def main() -> None:
    """Запускает первый этап подготовки"""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    convert_raw_data(RAW_DIR, INTERIM_DIR)


if __name__ == "__main__":
    main()
