"""Проверки целостности артефактов итогового решения."""

import json
from uuid import uuid4

import pytest
from src.model_data import calculate_file_hash
from src.solution import (
    load_solution_protocol,
    save_solution_manifest,
    solution_files,
)


def test_solution_manifest_checks_dataset_and_artifacts(tmp_path):
    """Обнаруживает замену модели, протокола или исходного датасета."""
    source = tmp_path / "sessions.parquet"
    source.write_bytes(b"synthetic input")
    local = tmp_path / "local"
    protocol = {
        "series_id": uuid4().hex,
        "source_md5": calculate_file_hash(source, "md5"),
        "final_test_start": "2014-11-01",
        "hourly_choice": "Поправка, 28",
    }
    for name in solution_files(protocol):
        path = local / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic artifact")
    (local / "results/protocol.json").write_text(json.dumps(protocol))
    save_solution_manifest(local, protocol)
    assert load_solution_protocol(local, source) == protocol
    model = local / "models/hourly_november.txt"
    model.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Изменился файл"):
        load_solution_protocol(local, source)
    model.write_bytes(b"synthetic artifact")
    source.write_bytes(b"changed input")
    with pytest.raises(ValueError, match="Исходный датасет"):
        load_solution_protocol(local, source)


def test_rule_does_not_require_model():
    """Для взвешенного правила файл бустинга не обязателен."""
    protocol = {"final_test_start": "2014-11-01", "hourly_choice": "Взвешенная сумма"}
    assert "models/hourly_november.txt" not in solution_files(protocol)


def test_monthly_station_predictions_match_archive(tmp_path, monkeypatch):
    """Сверяет выборку станции с архивом месячного ориентира."""
    import numpy as np
    import pandas as pd
    from src.solution import load_monthly_station_predictions

    cutoff = pd.Timestamp("2014-11-01")
    end = pd.Timestamp("2014-12-01")
    intervals = pd.date_range(cutoff, end, inclusive="left", freq="h")
    hours = len(intervals)
    week = np.arange(336, dtype=np.float64)
    indices = np.r_[np.arange(hours) % 168, 168 + np.arange(hours) % 168]
    models = tmp_path / "models"
    models.mkdir()
    np.savez(
        models / "monthly_reference.npz",
        station_ids=[1, 2], week=week, index=indices,
    )
    baseline = week[indices[hours:]]
    frame = pd.DataFrame({
        "station_id": 2, "history_cutoff": cutoff,
        "interval_start": intervals, "baseline": baseline,
        "candidate": baseline + 1, "selected": baseline,
    })
    monkeypatch.setattr(pd, "read_parquet", lambda *a, **k: frame.copy())
    protocol = {
        "final_test_start": cutoff.isoformat(),
        "final_test_end": end.isoformat(),
        "selected_monthly": "profile", "baseline": "profile",
    }
    result = load_monthly_station_predictions(tmp_path, 2, protocol)
    pd.testing.assert_frame_equal(result, frame)
    frame.loc[0, "baseline"] = -1
    with pytest.raises(AssertionError):
        load_monthly_station_predictions(tmp_path, 2, protocol)
