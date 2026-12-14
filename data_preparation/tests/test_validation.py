"""Проверки безопасных преобразований и хранения"""

from pathlib import Path

import pandas as pd
import pytest

from data_preparation.src.validation import (
    checked_integer,
    write_verified_parquet,
)


@pytest.mark.parametrize("values", [[128], [-129], [1.5], [float("nan")]])
def test_integer_rejects_loss(values: list[float]) -> None:
    with pytest.raises(ValueError):
        checked_integer(pd.Series(values), "int8")


def test_parquet_roundtrip(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    frame = pd.DataFrame(
        {
            "record_id": pd.Series([1, 2], dtype="int32"),
            "station_id": pd.Series([1, pd.NA], dtype="Int16"),
            "device_id": pd.Series(["a", "b"], dtype=object),
            "start_time": pd.to_datetime(["2014-06-01", "2014-06-02"]),
        }
    )
    path = tmp_path / "sessions.parquet"
    write_verified_parquet(frame, path)
    pd.testing.assert_frame_equal(
        frame, pd.read_parquet(path), check_exact=True
    )
