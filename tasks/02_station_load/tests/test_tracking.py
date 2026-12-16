"""Проверки регистрации модельных экспериментов."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from src.evaluation import evaluate_fold, summarize_evaluation
from src.tracking import (
    PROTOCOL_PARAMETERS,
    collect_environment,
    experiment_run,
    log_evaluation,
)


@pytest.fixture
def run_configuration() -> dict:
    """Возвращает синтетическую конфигурацию запуска."""
    protocol = dict.fromkeys(PROTOCOL_PARAMETERS, "synthetic")
    protocol.update(protocol_version="1.0", interval_minutes=60)
    return {
        "experiment_id": "1",
        "run_name": "synthetic_baseline",
        "tags": {"hypothesis_id": "H-test", "method": "mean"},
        "parameters": {"window_days": 30},
        "evaluation_protocol": protocol,
        "feature_names": ["historical_mean"],
        "environment": {"python_version": "test"},
    }


@pytest.fixture
def client() -> Mock:
    """Создаёт замену клиента без обращения к хранилищу."""
    result = Mock()
    result.create_run.return_value = SimpleNamespace(
        info=SimpleNamespace(run_id="synthetic-run")
    )
    return result


@pytest.fixture
def summary():
    """Формирует метрики с известной постоянной ошибкой."""
    cutoff = pd.Timestamp("2014-08-01")
    target = pd.DataFrame(
        {
            "station_id": [1, 1],
            "interval_start": pd.date_range(cutoff, periods=2, freq="h"),
            "history_cutoff": cutoff,
            "mean_active_sessions": [0.0, 1.0],
        }
    )
    groups = pd.DataFrame(
        {
            "activity_group": ["Q1", "Q1"],
            "support_group": ["1–24", "1–24"],
            "coverage_group": ["Полная", "Полная"],
            "hour": [0, 1],
            "day_type": ["Будний", "Будний"],
            "target_group": ["0", "(0, 1]"],
            "is_known_gap_day": [False, False],
            "is_diagnostic_hour": [False, False],
        }
    )
    evaluation = evaluate_fold(target, np.array([0.25, 1.25]), groups)
    return summarize_evaluation([evaluation])


def test_run_configuration_and_status(client, run_configuration):
    with experiment_run(client, **run_configuration) as run_id:
        assert run_id == "synthetic-run"
        client.set_terminated.assert_not_called()
    client.create_run.assert_called_once_with(
        experiment_id="1",
        run_name="synthetic_baseline",
        tags=run_configuration["tags"],
    )
    client.log_param.assert_any_call(
        run_id, "window_days", 30, synchronous=True
    )
    client.log_dict.assert_any_call(
        run_id, run_configuration["evaluation_protocol"],
        "evaluation_protocol.json",
    )
    client.set_terminated.assert_called_once_with(run_id, status="FINISHED")


@pytest.mark.parametrize(
    ("error", "status"), [(ValueError, "FAILED"), (KeyboardInterrupt, "KILLED")]
)
def test_failed_or_interrupted_run(client, run_configuration, error, status):
    with pytest.raises(error):
        with experiment_run(client, **run_configuration) as run_id:
            raise error("Контрольное прерывание")
    client.set_terminated.assert_called_once_with(run_id, status=status)


def test_disabled_tracking(run_configuration, summary):
    with experiment_run(None, **run_configuration) as run_id:
        assert run_id is None
        log_evaluation(None, run_id, summary, timings={})


def test_evaluation_logging(client, summary):
    artifacts = {}

    def capture_artifacts(run_id, directory, artifact_path):
        assert artifact_path == "evaluation"
        for path in Path(directory).glob("*.csv"):
            artifacts[path.name] = path.read_text(encoding="utf-8")

    client.log_artifacts.side_effect = capture_artifacts
    log_evaluation(client, "synthetic-run", summary, timings={"predict_seconds": 1})
    metrics = {call.args[1]: call.args[2] for call in client.log_metric.call_args_list}
    assert metrics["rmse"] == pytest.approx(0.25)
    assert metrics["fold_2014_08.rmse"] == pytest.approx(0.25)
    assert metrics["station.macro_rmse"] == pytest.approx(0.25)
    assert metrics["time.predict_seconds"] == 1
    assert set(artifacts) == {
        "overall.csv", "folds.csv", "groups.csv", "sensitivity.csv",
        "stations.csv", "station_summary.csv",
    }
    assert "station_id" in artifacts["stations.csv"]
    client.log_dict.assert_called_once_with(
        "synthetic-run",
        {key.isoformat(): value for key, value in summary.signatures.items()},
        "evaluation/signatures.json",
    )


def test_undefined_metrics_are_not_logged_as_zero(client, summary):
    summary.overall["positive_mae"] = np.nan
    log_evaluation(client, "synthetic-run", summary, timings={})
    keys = [call.args[1] for call in client.log_metric.call_args_list]
    assert "positive_mae" not in keys
    assert "rmse" in keys


def test_invalid_timing(client, summary):
    with pytest.raises(ValueError):
        log_evaluation(client, "synthetic-run", summary, timings={"fit": -1})
    client.log_metric.assert_not_called()


def test_environment_without_git(tmp_path):
    result = collect_environment(tmp_path)
    assert result["python_version"]
    assert "pandas" in result["packages"]
    assert result["git_commit"] is None
    assert result["git_worktree_dirty"] is None


def test_sqlite_integration(tmp_path, run_configuration, summary):
    """Проверяет реальный MLflow в отдельной временной базе."""
    mlflow = pytest.importorskip("mlflow")
    client = mlflow.MlflowClient(
        tracking_uri=f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}"
    )
    experiment_id = client.create_experiment(
        "synthetic", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    configuration = {**run_configuration, "experiment_id": experiment_id}
    run_ids = []
    for _ in range(2):
        with experiment_run(client, **configuration) as run_id:
            log_evaluation(client, run_id, summary, timings={"fit_seconds": 0.0})
            run_ids.append(run_id)
    assert run_ids[0] != run_ids[1]
    run = client.get_run(run_ids[0])
    assert run.info.status == "FINISHED"
    assert run.data.metrics["rmse"] == pytest.approx(0.25)
    assert run.data.params["window_days"] == "30"
    client.set_tag(run_ids[0], "hypothesis_id", "renamed")
    assert client.get_run(run_ids[0]).data.tags["hypothesis_id"] == "renamed"
    path = client.download_artifacts(run_ids[0], "configuration.json")
    assert json.loads(Path(path).read_text())["feature_names"] == ["historical_mean"]
    assert {item.path for item in client.list_artifacts(run_ids[0], "evaluation")} == {
        f"evaluation/{name}" for name in (
            "overall.csv", "folds.csv", "groups.csv", "sensitivity.csv",
            "stations.csv", "station_summary.csv", "signatures.json",
        )
    }
