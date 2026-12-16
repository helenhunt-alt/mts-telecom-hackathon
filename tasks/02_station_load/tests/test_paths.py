"""Проверки путей при запуске вне корня репозитория."""

from pathlib import Path

import pytest
from src.experiment_report import STORE_PATH

from data_preparation.src.config import PROCESSED_PATH
from src import paths


def test_task_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Проверяет изоляцию локальных результатов и общего входа."""
    task = Path(__file__).resolve().parents[1]
    project = task.parents[1]
    monkeypatch.chdir(tmp_path)

    assert paths.PROJECT_DIR == project
    assert paths.TASK_DIR == task
    assert paths.REPORTS_DIR == task / "reports"
    assert paths.LOCAL_DIR == task / "local"
    assert paths.DATA_DIR == task / "local" / "data"
    assert paths.MODELS_DIR == task / "local" / "models"
    assert paths.RESULT_DIR == task / "local" / "results"
    assert paths.MLFLOW_DIR == task / "local" / "mlruns"
    assert project / STORE_PATH == paths.MLFLOW_DIR
    assert (
        tmp_path / STORE_PATH
        == tmp_path / "tasks" / task.name / "local" / "mlruns"
    )
    assert (
        PROCESSED_PATH == project / "data" / "processed" / "sessions.parquet"
    )
