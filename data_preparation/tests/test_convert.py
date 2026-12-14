"""Проверки конвертации Excel без изменения исходного содержания"""

from pathlib import Path

import pandas as pd
import pytest

from data_preparation.src.config import RAW_COLUMNS
from data_preparation.src.convert import convert_to_parquet


def test_convert(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    frame = pd.DataFrame(
        [
            (
                201406,
                1,
                pd.Timestamp("2014-06-01"),
                pd.Timestamp("2014-06-01 01:00"),
                31.1,
                121.1,
                "a" * 32,
            ),
        ],
        columns=RAW_COLUMNS,
    )
    source = tmp_path / "raw.xlsx"
    target = tmp_path / "interim.parquet"
    frame.to_excel(source, index=False)
    convert_to_parquet(source, target, 1)
    pd.testing.assert_frame_equal(
        pd.read_excel(source), pd.read_parquet(target)
    )


def test_wrong_schema(tmp_path: Path) -> None:
    source = tmp_path / "raw.xlsx"
    target = tmp_path / "interim.parquet"
    pd.DataFrame({"wrong": [1]}).to_excel(source, index=False)
    with pytest.raises(ValueError, match="схема"):
        convert_to_parquet(source, target, 1)
    assert not target.exists()
