"""Локальный журнал оценки загруженности и его перенос в MLflow."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

import pandas as pd

from .paths import MLFLOW_DIR, PROJECT_DIR, RESULT_DIR
from .tracking import (
    evaluation_metrics,
    experiment_run,
    log_metrics,
    save_evaluation,
)

if TYPE_CHECKING:
    from mlflow import MlflowClient

    from .evaluation import EvaluationSummary


EXPERIMENT_NAME = "Загруженность базовых станций"
STORE_PATH = MLFLOW_DIR.relative_to(PROJECT_DIR)
REPORT_NAME = "Оценка активности сети"
HOURLY_METRICS = {
    "RMSE": "rmse",
    "MAE": "mae",
    "Bias": "bias",
    "MAE при L > 0": "positive_mae",
    "RMSE при L > 2": "high_rmse",
    "Profile MAE": "profile_mae",
}


def feature_count(size: int) -> str:
    """Согласует подпись с числом признаков модели."""
    unit = "признаков"
    if not 11 <= size % 100 <= 14:
        if size % 10 == 1:
            unit = "признак"
        elif 2 <= size % 10 <= 4:
            unit = "признака"
    return f"{size} {unit}"


def monthly_title(name: str, spec: dict) -> str:
    """Расшифровывает конфигурацию модели месячной оценки."""
    features = feature_count(len(spec["names"]))
    if spec["family"] == "two":
        probability, level = spec["trees"]
        return f"CatBoost · два этапа · {features} · {probability} + {level} деревьев"
    if spec["family"] == "ridge":
        return f"Ridge · {features}"
    if spec["family"] == "lgb":
        return f"LightGBM · {features}"
    details = {
        "cat_support": "расширенная история",
        "cat_extended": "недельная динамика",
        "cat_residual": "поправка к ориентиру",
        "cat_no_history": "без истории активности и событий",
        "cat_no_neighbors": "без признаков окружения",
        "cat_91": "без длительностей",
    }
    label = details.get(name)
    if "params" in spec:
        params = spec["params"]
        label = f"глубина {params['depth']} · {params['iterations']} деревьев"
    title = f"CatBoost · {features}"
    return f"{title} · {label}" if label else title


def hourly_title(name: str) -> str:
    """Уточняет алгоритм и размер набора признаков для почасовой оценки."""
    model, _, count = name.partition(", ")
    if not count:
        return name
    model = {
        "Линейная": "Линейная регрессия",
        "Поправка": "LightGBM · поправка к правилу",
    }.get(model, model)
    return (
        f"{model} · {feature_count(int(count))}" if count.isdigit() else name
    )


def hourly_metrics(row: pd.Series) -> dict[str, float]:
    """Приводит названия метрик обоих горизонтов к одной схеме."""
    values = {key: row[label] for label, key in HOURLY_METRICS.items()}
    for month in row.index:
        if len(month) == 7 and month[4] == "-" and month[:4].isdigit():
            values[f"fold_{month.replace('-', '_')}.rmse"] = row[month]
    return values


def write_json(path: Path, data: dict) -> None:
    """Записывает файл только после успешной сериализации."""
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)
    path.write_text(text, encoding="utf-8")


class ExperimentReport:
    """Собирает показатели выполненных расчётов без обращения к MLflow."""

    def __init__(self, directory: Path, protocol: dict):
        self.directory = directory
        self.protocol = protocol
        self.series_id = UUID(protocol["series_id"]).hex
        self.methods: dict[str, dict] = {}

    def add(
        self,
        key: str,
        title: str,
        *,
        horizon: str,
        group: str,
        parameters: dict,
        features: list[str],
        metrics: dict,
        november: dict | None = None,
        selected: bool = False,
        reference: bool = False,
        admitted: bool | None = None,
        summary: EvaluationSummary | None = None,
        timings: dict | None = None,
        test_summary: EvaluationSummary | None = None,
        purpose: str | None = None,
        hypothesis_ids: tuple[str, ...] = (),
    ) -> None:
        """Хранит один метод с раздельными результатами двух периодов."""
        if (
            key in self.methods
            or Path(key).name != key
            or key in {"", "..", "summary"}
        ):
            raise ValueError(
                f"Недопустимый или повторный ключ метода {key!r}."
            )
        values = dict(metrics)
        if summary is not None:
            values.update(evaluation_metrics(summary, timings or {}))
            folder = self.directory / "evaluation" / key
            signatures = save_evaluation(summary, folder)
            write_json(folder / "signatures.json", signatures)
        if test_summary is not None:
            if november is not None:
                raise ValueError("Передайте один источник тестовых метрик.")
            november = evaluation_metrics(test_summary, {})
            folder = self.directory / "evaluation" / key / "november"
            signatures = save_evaluation(test_summary, folder)
            write_json(folder / "signatures.json", signatures)
        if november is not None:
            values.update({f"november.{k}": v for k, v in november.items()})
        tags = {
            "view": "comparison"
            if group in {"profiles", "models", "rules"} and "rmse" in values
            else group,
            "horizon": horizon,
            "group": group,
            "selected": str(selected).lower(),
            "reference": str(reference).lower(),
            "november": str(november is not None).lower(),
        }
        tags["role"] = (
            "selected" if selected else "reference" if reference
            else "candidate" if admitted is not None else "control"
        )
        tags["purpose"] = purpose or group
        tags["hypothesis_ids"] = ",".join(sorted(set(hypothesis_ids)))
        if admitted is not None:
            tags["admitted"] = str(admitted).lower()
        self.methods[key] = {
            "title": title,
            "tags": tags,
            "parameters": parameters,
            "features": list(features),
            "metrics": {
                k: float(v)
                for k, v in values.items()
                if pd.notna(v) and math.isfinite(float(v))
            },
            "details": summary is not None or test_summary is not None,
        }

    def save(self, files: list[str]) -> Path:
        """Сохраняет компактную таблицу и данные для повторной загрузки."""
        rows = []
        for key, method in self.methods.items():
            tags, values = method["tags"], method["metrics"]
            rows.append(
                {
                    "ID": key,
                    "Метод": method["title"],
                    "Горизонт": tags["horizon"],
                    "Группа": tags["group"],
                    "Роль": tags["role"],
                    "Назначение": tags["purpose"],
                    "Исследовательские проверки": tags["hypothesis_ids"],
                    "Ориентир": "Да" if tags["reference"] == "true" else "",
                    "Допущен": {"true": "Да", "false": "Нет"}.get(
                        tags.get("admitted"), ""
                    ),
                    "Выбран": "Да" if tags["selected"] == "true" else "",
                    "RMSE за август–октябрь": values.get("rmse"),
                    "Снижение RMSE, %": values.get("gain_pct"),
                    "MAE при L > 0": values.get("positive_mae"),
                    "MAE профиля": values.get("profile_mae"),
                    "RMSE за ноябрь": values.get("november.rmse"),
                    "Interval Score": values.get("interval_score"),
                    "Interval Score за ноябрь": values.get("november.interval_score"),
                    "Покрытие, %": values.get("coverage_pct"),
                    "Покрытие за ноябрь, %": values.get("november.coverage_pct"),
                }
            )
        frame = pd.DataFrame(rows)
        if frame["Метод"].duplicated().any():
            raise ValueError("Названия методов должны различаться.")
        frame.to_csv(
            self.directory / "experiments.csv",
            index=False,
            encoding="utf-8-sig",
        )
        artifact_names = ["experiments.csv", *files]
        for name in artifact_names:
            if not (self.directory / name).is_file():
                raise FileNotFoundError(name)
        manifest = self.directory / "experiments.json"
        write_json(
            manifest,
            {
                "series_id": self.series_id,
                "methods": self.methods,
                "artifacts": artifact_names,
                "protocol": self.protocol,
            },
        )
        return manifest



PUBLIC_EXPERIMENT_FILES = {"experiments.csv", "protocol.json", "hypotheses.csv"}
PUBLIC_EXCLUDED_FILES = {"solution_manifest.json"}


def export_public_report(manifest: Path, reports_dir: Path) -> Path:
    """Копирует отчётные файлы и создаёт информационную версию журнала."""
    data = json.loads(manifest.read_text(encoding="utf-8"))
    source = manifest.parent.resolve()
    public_paths = {}
    for name in data["artifacts"]:
        if Path(name).name != name or name in {"", ".."}:
            raise ValueError(f"Недопустимое имя файла: {name}.")
        if name in PUBLIC_EXCLUDED_FILES:
            continue
        if name in PUBLIC_EXPERIMENT_FILES:
            folder = "experiments"
        elif name.endswith(".png"):
            folder = "figures"
        elif name.endswith(".csv"):
            folder = "tables"
        elif name == "findings.md":
            folder = ""
        else:
            continue
        original = source / name
        if not original.is_file():
            raise FileNotFoundError(original)
        public_paths[name] = (Path(folder) / name).as_posix()
    for name, relative in public_paths.items():
        destination = reports_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, destination)
    public = {
        "format": "public_summary",
        "series_id": data["series_id"],
        "protocol": data["protocol"],
        "methods": {
            key: {k: v for k, v in method.items() if k != "details"}
            for key, method in data["methods"].items()
        },
        "report_files": public_paths,
    }
    destination = reports_dir / "experiments" / "experiments.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, public)
    return destination

def open_experiment(project_dir: Path) -> tuple[MlflowClient, str]:
    """Открывает отдельную локальную базу и каталог артефактов задачи."""
    from mlflow import MlflowClient

    directory = (project_dir / STORE_PATH).resolve()
    artifacts = directory / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    uri = f"sqlite:///{(directory / 'mlflow.db').as_posix()}"
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        experiment_id = client.create_experiment(
            EXPERIMENT_NAME, artifact_location=artifacts.as_uri()
        )
    else:
        if (
            experiment.lifecycle_stage != "active"
            or experiment.artifact_location.rstrip("/") != artifacts.as_uri()
        ):
            raise ValueError(
                "Проверьте расположение локального хранилища MLflow."
            )
        experiment_id = experiment.experiment_id
    return client, experiment_id


def publish_report(project_dir: Path, manifest: Path) -> str:
    """Переносит готовый расчёт в MLflow, пропуская завершённые записи."""
    data = json.loads(manifest.read_text(encoding="utf-8"))
    directory = manifest.parent.resolve()
    series_id = UUID(data["series_id"]).hex
    protocol = data["protocol"]
    artifacts = [directory / name for name in data["artifacts"]]
    if any(
        p.resolve().parent != directory or not p.is_file() for p in artifacts
    ):
        raise ValueError(
            "Не все файлы отчёта доступны в каталоге результатов."
        )
    if (
        json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
        != protocol
    ):
        raise ValueError("Протокол и журнал относятся к разным расчётам.")
    if series_id != protocol["series_id"]:
        raise ValueError("Идентификаторы расчёта не совпадают.")
    model_artifacts = []
    if "solution_manifest.json" in data["artifacts"]:
        from .solution import verify_solution_files

        local_dir = directory.parent
        model_artifacts = [
            path for path in verify_solution_files(local_dir, protocol)
            if path.parent == local_dir / "models"
        ]
    client, experiment_id = open_experiment(project_dir)
    runs = client.search_runs(
        [experiment_id], filter_string=f"tags.series_id = '{series_id}'"
    )
    existing = {run.data.tags["method_id"]: run for run in runs}
    parent = existing.get("summary")
    if parent and parent.info.status == "FINISHED":
        if all(
            key in existing and existing[key].info.status == "FINISHED"
            for key in data["methods"]
        ):
            return parent.info.run_id
        raise ValueError("В MLflow отсутствует часть методов этого расчёта.")
    common = {"series_id": series_id}
    metadata = {
        "experiment_id": experiment_id,
        "environment": protocol["environment"],
    }
    with experiment_run(
        client,
        run_name=REPORT_NAME,
        evaluation_protocol=protocol,
        **metadata,
        tags={**common, "method_id": "summary", "group": "summary"},
        parameters={
            "monthly_choice": protocol["selected_monthly"],
            "hourly_choice": protocol["hourly_choice"] or "off",
        },
        feature_names=[],
        resume_id=parent.info.run_id if parent else None,
    ) as parent_id:
        for key, method in data["methods"].items():
            previous = existing.get(key)
            if previous and previous.info.status == "FINISHED":
                continue
            tags = {
                **common,
                **method["tags"],
                "method_id": key,
                "mlflow.parentRunId": parent_id,
            }
            method_protocol = protocol
            if tags["group"] == "ranges":
                method_protocol = {
                    **protocol,
                    "primary_metric": "interval_score",
                }
            with experiment_run(
                client,
                evaluation_protocol=method_protocol,
                run_name=method["title"],
                **metadata,
                tags=tags,
                parameters=method["parameters"],
                feature_names=method["features"],
                resume_id=previous.info.run_id if previous else None,
            ) as run_id:
                log_metrics(client, run_id, method["metrics"])
                if method["details"]:
                    folder = (directory / "evaluation" / key).resolve()
                    if folder.parent != directory / "evaluation":
                        raise ValueError("Недопустимый каталог диагностики.")
                    client.log_artifacts(
                        run_id, str(folder), artifact_path="evaluation"
                    )
                recorded = client.get_run(run_id).data.metrics
                for metric, value in method["metrics"].items():
                    if not math.isclose(
                        recorded[metric], value, rel_tol=1e-10, abs_tol=1e-12
                    ):
                        raise ValueError(
                            f"Расхождение метрики {metric} для {key}."
                        )
        for path in artifacts:
            client.log_artifact(parent_id, str(path), artifact_path="report")
        for path in model_artifacts:
            client.log_artifact(parent_id, str(path), artifact_path="models")
        for method in data["methods"].values():
            tags = method["tags"]
            if tags["reference"] == "true":
                metrics = {
                    k: v for k, v in method["metrics"].items()
                    if k in {"rmse", "november.rmse"}
                }
                log_metrics(
                    client, parent_id, metrics,
                    prefix=tags["horizon"] + ".reference.",
                )
            if tags["selected"] == "true" and tags["group"] == "ranges":
                metrics = {
                    k: v for k, v in method["metrics"].items()
                    if k in {"coverage_pct", "positive_coverage_pct", "mean_width", "interval_score",
                             "november.coverage_pct", "november.positive_coverage_pct",
                             "november.mean_width", "november.interval_score"}
                }
                log_metrics(client, parent_id, metrics, prefix="range.")
            elif tags["selected"] == "true":
                metrics = {
                    k: v
                    for k, v in method["metrics"].items()
                    if k in {"rmse", "november.rmse", "gain_pct"}
                }
                log_metrics(
                    client, parent_id, metrics, prefix=tags["horizon"] + "."
                )
    return parent_id


if __name__ == "__main__":
    identifier = publish_report(PROJECT_DIR, RESULT_DIR / "experiments.json")
    print(f"{EXPERIMENT_NAME} · {identifier}")
