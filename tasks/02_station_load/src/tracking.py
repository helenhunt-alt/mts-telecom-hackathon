"""Регистрация экспериментов оценки активности станций в MLflow."""

from __future__ import annotations

import math
import platform
import subprocess
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import pandas as pd

from .evaluation import EvaluationSummary

if TYPE_CHECKING:
    from mlflow import MlflowClient


PROTOCOL_PARAMETERS = (
    "model_data_version",
    "source_md5",
    "target_column",
    "interval_minutes",
    "validation_scheme",
    "primary_metric",
    "primary_aggregation",
    "primary_evaluation_subset",
)
ENVIRONMENT_PACKAGES = (
    "mlflow",
    "numpy",
    "pandas",
    "pyarrow",
    "scikit-learn",
    "lightgbm",
    "catboost",
)


def collect_environment(project_dir: Path) -> dict:
    """Фиксирует версии библиотек и состояние Git без изменения файлов."""
    packages = {}
    for package in ENVIRONMENT_PACKAGES:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            continue

    def read_git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "--no-optional-locks", *args],
            cwd=project_dir,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()

    try:
        commit = read_git("rev-parse", "HEAD")
        dirty = bool(read_git("status", "--porcelain"))
    except (OSError, subprocess.CalledProcessError):
        commit = None
        dirty = None

    return {
        "python_version": platform.python_version(),
        "packages": packages,
        "git_commit": commit,
        "git_worktree_dirty": dirty,
    }


@contextmanager
def experiment_run(
    client: MlflowClient | None,
    experiment_id: str | None,
    run_name: str,
    *,
    tags: dict[str, str],
    parameters: dict,
    evaluation_protocol: dict,
    feature_names: Sequence[str],
    environment: dict,
    resume_id: str | None = None,
) -> Iterator[str | None]:
    """Сохраняет конфигурацию и статус нового или прерванного запуска."""
    if client is None:
        yield None
        return
    if experiment_id is None:
        raise ValueError("Не выбран эксперимент MLflow.")
    if len(set(feature_names)) != len(feature_names):
        raise ValueError("В наборе признаков есть повторы.")

    common_parameters = {
        name: evaluation_protocol[name] for name in PROTOCOL_PARAMETERS
    }
    common_parameters["evaluation_protocol_version"] = evaluation_protocol[
        "protocol_version"
    ]
    common_parameters["n_features"] = len(feature_names)
    if set(parameters) & set(common_parameters):
        raise ValueError("Параметры запуска пересекаются с протоколом оценки.")

    if resume_id is None:
        run_id = client.create_run(
            experiment_id=experiment_id, run_name=run_name, tags=tags
        ).info.run_id
    else:
        previous = client.get_run(resume_id)
        if previous.info.experiment_id != experiment_id or any(
            previous.data.tags.get(key) != tags.get(key)
            for key in ("series_id", "method_id")
        ):
            raise ValueError("Запуск относится к другому расчёту.")
        run_id = resume_id

    try:
        for name, value in {**common_parameters, **parameters}.items():
            if isinstance(value, (str, int, float, bool)) or value is None:
                client.log_param(run_id, name, value, synchronous=True)

        client.log_dict(
            run_id, evaluation_protocol, "evaluation_protocol.json"
        )
        client.log_dict(
            run_id,
            {"parameters": parameters, "feature_names": list(feature_names)},
            "configuration.json",
        )
        client.log_dict(run_id, environment, "environment.json")
        yield run_id
    except KeyboardInterrupt:
        client.set_terminated(run_id, status="KILLED")
        raise
    except BaseException:
        client.set_terminated(run_id, status="FAILED")
        raise
    else:
        client.set_terminated(run_id, status="FINISHED")


def log_metrics(
    client: MlflowClient,
    run_id: str,
    values: pd.Series | dict[str, float],
    prefix: str = "",
) -> None:
    """Регистрирует только определённые конечные числовые метрики."""
    for name, value in values.items():
        number = float(value)
        if math.isfinite(number):
            client.log_metric(
                run_id, f"{prefix}{name}", number, synchronous=True
            )


def log_evaluation(
    client: MlflowClient | None,
    run_id: str | None,
    summary: EvaluationSummary,
    *,
    timings: dict[str, float],
) -> None:
    """Сохраняет итоговые метрики, диагностику и подписи выборок."""
    if client is None and run_id is None:
        return
    if client is None or run_id is None:
        raise ValueError("Не согласованы клиент и идентификатор запуска.")
    log_metrics(client, run_id, evaluation_metrics(summary, timings))
    with TemporaryDirectory() as directory:
        signatures = save_evaluation(summary, Path(directory))
        client.log_artifacts(run_id, directory, artifact_path="evaluation")
    client.log_dict(run_id, signatures, "evaluation/signatures.json")


def evaluation_metrics(
    summary: EvaluationSummary, timings: dict[str, float]
) -> dict[str, float]:
    """Объединяет метрики периода, месяцев и хронометража."""
    metrics = summary.overall.to_dict()
    for name, value in summary.station_summary.items():
        metrics[f"station.{name}"] = value
    for cutoff, values in summary.folds.iterrows():
        for name, value in values.items():
            metrics[f"fold_{cutoff:%Y_%m}.{name}"] = value
    for name, value in timings.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError("Некорректное время вычислений.")
        metrics[f"time.{name}"] = value
    return metrics


def save_evaluation(
    summary: EvaluationSummary, directory: Path
) -> dict[str, str]:
    """Сохраняет таблицы диагностики и возвращает подписи выборок."""
    directory.mkdir(parents=True, exist_ok=True)
    tables = {
        "overall": summary.overall.to_frame("value"),
        "folds": summary.folds,
        "groups": summary.groups,
        "sensitivity": summary.sensitivity,
        "stations": summary.stations,
        "station_summary": summary.station_summary.to_frame("value"),
    }
    for name, table in tables.items():
        table.to_csv(directory / f"{name}.csv", encoding="utf-8")
    return {
        cutoff.isoformat(): signature
        for cutoff, signature in summary.signatures.items()
    }
