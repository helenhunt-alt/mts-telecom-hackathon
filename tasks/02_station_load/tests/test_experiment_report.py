"""Журнал методов и его перенос в изолированное хранилище MLflow."""

import json
from pathlib import Path
from uuid import uuid4

import pandas as pd
import pytest
from src.experiment_report import (
    EXPERIMENT_NAME,
    STORE_PATH,
    ExperimentReport,
    hourly_metrics,
    monthly_title,
    open_experiment,
    publish_report,
    write_json,
)
from src.tracking import PROTOCOL_PARAMETERS


@pytest.fixture
def journal_path(tmp_path: Path) -> Path:
    """Создаёт минимальный журнал без исходных сессий и обучения."""
    protocol = dict.fromkeys(PROTOCOL_PARAMETERS, "synthetic")
    protocol.update(
        series_id=uuid4().hex,
        protocol_version="1.0",
        environment={},
        selected_monthly="mean",
        hourly_choice=None,
        primary_metric="rmse",
    )
    write_json(tmp_path / "protocol.json", protocol)
    journal = ExperimentReport(tmp_path, protocol)
    journal.add(
        "mean",
        "Месяц · Среднее станции",
        horizon="month",
        group="profiles",
        parameters={"window_days": 30},
        features=["activity_mean_30d"],
        metrics={"rmse": 0.4, "positive_mae": float("nan")},
        november={"rmse": 0.5},
        selected=True,
        reference=True,
    )
    journal.add(
        "range",
        "Диапазон · P10–P90",
        horizon="month",
        group="ranges",
        parameters={"window_days": 60},
        features=["hour"],
        metrics={"interval_score": 0.6},
    )
    return journal.save(["protocol.json"])


def test_periods_and_empty_metrics(journal_path: Path):
    data = json.loads(journal_path.read_text(encoding="utf-8"))
    mean = data["methods"]["mean"]
    assert mean["metrics"] == {"rmse": 0.4, "november.rmse": 0.5}
    assert mean["tags"]["selected"] == "true"
    assert "november.rmse" not in data["methods"]["range"]["metrics"]
    assert (journal_path.parent / "experiments.csv").is_file()
    assert not (journal_path.parent / STORE_PATH).exists()


def test_hourly_metric_names():
    row = pd.Series(
        {
            "2014-08": 0.5,
            "RMSE": 0.4,
            "MAE": 0.2,
            "Bias": -0.1,
            "MAE при L > 0": 0.3,
            "RMSE при L > 2": 0.6,
            "Profile MAE": 0.15,
        }
    )
    values = hourly_metrics(row)
    assert values["rmse"] == 0.4
    assert values["fold_2014_08.rmse"] == 0.5
    assert values["profile_mae"] == 0.15


def test_component_titles():
    names = [f"feature_{i}" for i in range(91)]
    titles = {
        monthly_title(
            "two", {"family": "two", "names": names, "trees": (p, m)}
        )
        for p in (100, 200)
        for m in (100, 200)
    }
    assert len(titles) == 4
    assert all("91 признак" in title for title in titles)


def test_separate_storage_and_repeat(tmp_path: Path, journal_path: Path):
    """Повторный перенос готовой серии не создаёт дубликатов."""
    pytest.importorskip("mlflow")
    former = tmp_path / "mlruns" / "base_station_load" / "mlflow.db"
    former.parent.mkdir(parents=True)
    former.write_bytes(b"untouched")
    parent_id = publish_report(tmp_path, journal_path)
    assert publish_report(tmp_path, journal_path) == parent_id
    assert former.read_bytes() == b"untouched"
    assert (tmp_path / STORE_PATH / "mlflow.db").is_file()
    client, experiment_id = open_experiment(tmp_path)
    assert client.get_experiment(experiment_id).name == EXPERIMENT_NAME
    runs = client.search_runs([experiment_id])
    assert len(runs) == 3
    assert all(run.info.status == "FINISHED" for run in runs)
    by_key = {run.data.tags["method_id"]: run.data for run in runs}
    assert by_key["mean"].tags["mlflow.parentRunId"] == parent_id
    assert by_key["mean"].metrics["november.rmse"] == 0.5
    assert by_key["range"].params["primary_metric"] == "interval_score"
    assert by_key["summary"].metrics["month.rmse"] == 0.4


def test_public_export_is_not_replay_manifest(journal_path, tmp_path):
    """Публичный журнал содержит результаты, но не требует локальной диагностики."""
    from src.experiment_report import export_public_report

    public = export_public_report(journal_path, tmp_path / "reports")
    data = json.loads(public.read_text(encoding="utf-8"))
    assert data["format"] == "public_summary"
    assert "artifacts" not in data
    assert data["methods"]["mean"]["tags"]["role"] == "selected"
    assert data["methods"]["mean"]["tags"]["reference"] == "true"
    assert "details" not in data["methods"]["mean"]
    assert data["report_files"]["protocol.json"] == "experiments/protocol.json"
    assert (public.parent / "experiments.csv").is_file()
    assert not (tmp_path / "reports/evaluation").exists()


def test_test_period_details(journal_path):
    """Тестовые показатели и подпись сохраняются отдельно от валидации."""
    import numpy as np
    from src.evaluation import evaluate_fold, summarize_evaluation
    from src.model_data import TARGET_COLUMN

    data = json.loads(journal_path.read_text(encoding="utf-8"))
    report = ExperimentReport(journal_path.parent, data["protocol"])
    cutoff = pd.Timestamp("2014-11-01")
    target = pd.DataFrame({
        "station_id": [1, 1],
        "interval_start": pd.date_range(cutoff, periods=2, freq="h"),
        "history_cutoff": cutoff,
        TARGET_COLUMN: [0.0, 1.0],
    })
    groups = pd.DataFrame({
        "activity_group": ["Q1", "Q1"],
        "support_group": ["1–24", "1–24"],
        "coverage_group": ["Полная", "Полная"],
        "hour": [0, 1],
        "day_type": ["Выходной", "Выходной"],
        "target_group": ["0", "(0, 1]"],
        "is_known_gap_day": [False, False],
        "is_diagnostic_hour": [False, False],
    })
    test = summarize_evaluation([
        evaluate_fold(target, np.array([0.25, 1.25]), groups)
    ])
    report.add(
        "test_only", "Тест", horizon="month", group="models", parameters={},
        features=[], metrics={}, test_summary=test,
    )
    method = report.methods["test_only"]
    assert method["metrics"]["november.rmse"] == pytest.approx(0.25)
    assert "rmse" not in method["metrics"]
    assert method["details"]
    assert (journal_path.parent / "evaluation/test_only/november/signatures.json").is_file()
