"""Единая оценка качества моделей наблюдаемой активности станций."""

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .model_data import MODEL_KEY_COLUMNS, TARGET_COLUMN

PRIMARY_METRIC = "rmse"
GROUP_COLUMNS = (
    "activity_group",
    "support_group",
    "coverage_group",
    "hour",
    "day_type",
    "target_group",
    "is_known_gap_day",
    "is_diagnostic_hour",
)


@dataclass(frozen=True)
class FoldEvaluation:
    """Достаточные статистики одного оценочного блока."""

    cutoff: pd.Timestamp
    signature: str
    overall: pd.DataFrame
    groups: pd.DataFrame
    sensitivity: pd.DataFrame
    stations: pd.DataFrame
    profiles: pd.DataFrame


@dataclass(frozen=True)
class EvaluationSummary:
    """Метрики эксперимента на объединённых оценочных блоках."""

    overall: pd.Series
    folds: pd.DataFrame
    groups: pd.DataFrame
    sensitivity: pd.DataFrame
    stations: pd.DataFrame
    station_summary: pd.Series
    signatures: dict[pd.Timestamp, str]


def _error_statistics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    """Проверяет входные значения и формирует слагаемые метрик."""
    actual = np.asarray(y_true, dtype=np.float64)
    predicted = np.asarray(y_pred, dtype=np.float64)

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Ожидаются одномерные массивы.")
    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("Размеры массивов не совпадают или набор пуст.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError(
            "Фактические значения и предсказания должны быть конечными."
        )
    if (actual < 0).any() or (predicted < 0).any():
        raise ValueError("Активность не может быть отрицательной.")

    errors = predicted - actual
    absolute = np.abs(errors)
    squared = np.square(errors)
    positive = actual > 0

    return pd.DataFrame(
        {
            "n_observations": np.ones(actual.size, dtype=np.int64),
            "n_zero": (~positive).astype(np.int64),
            "n_positive": positive.astype(np.int64),
            "sum_error": errors,
            "sum_absolute_error": absolute,
            "sum_squared_error": squared,
            "sum_zero_absolute_error": np.where(positive, 0, absolute),
            "sum_positive_absolute_error": np.where(positive, absolute, 0),
            "sum_positive_squared_error": np.where(positive, squared, 0),
        },
        copy=False,
    )


def _metrics_from_statistics(statistics: pd.DataFrame) -> pd.DataFrame:
    """Восстанавливает метрики из аддитивных статистик."""
    counts = statistics[["n_observations", "n_zero", "n_positive"]]
    result = counts.astype(np.int64).copy()
    total = counts["n_observations"].replace(0, np.nan)
    zero = counts["n_zero"].replace(0, np.nan)
    positive = counts["n_positive"].replace(0, np.nan)

    result["rmse"] = np.sqrt(statistics["sum_squared_error"] / total)
    result["mae"] = statistics["sum_absolute_error"] / total
    result["bias"] = statistics["sum_error"] / total
    result["zero_mae"] = statistics["sum_zero_absolute_error"] / zero
    result["positive_mae"] = statistics["sum_positive_absolute_error"] / positive
    result["positive_rmse"] = np.sqrt(
        statistics["sum_positive_squared_error"] / positive
    )
    return result


def calculate_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, int | float]:
    """Рассчитывает регрессионные метрики для одного набора."""
    statistics = _error_statistics(y_true, y_pred).sum().to_frame().T
    metrics = _metrics_from_statistics(statistics).iloc[0].to_dict()
    for name in ("n_observations", "n_zero", "n_positive"):
        metrics[name] = int(metrics[name])
    return metrics


def evaluate_fold(
    target: pd.DataFrame,
    y_pred: np.ndarray,
    observation_groups: pd.DataFrame,
) -> FoldEvaluation:
    """Оценивает один блок; предсказания передаются в порядке строк target."""
    if not target.index.equals(observation_groups.index):
        raise ValueError(
            "Индексы наблюдений и диагностических групп не совпадают."
        )
    if isinstance(y_pred, pd.Series) and not y_pred.index.equals(
        target.index
    ):
        raise ValueError("Индекс предсказаний не совпадает с целевым набором.")
    if target[MODEL_KEY_COLUMNS].isna().any().any():
        raise ValueError("Ключи содержат пропуски.")
    if target.duplicated(MODEL_KEY_COLUMNS).any():
        raise ValueError("Обнаружены повторяющиеся ключи наблюдений.")
    if target["history_cutoff"].nunique() != 1:
        raise ValueError("Ожидается один исторический срез.")
    cutoff = pd.Timestamp(target["history_cutoff"].iloc[0])
    if target["interval_start"].lt(cutoff).any():
        raise ValueError("Целевые интервалы предшествуют границе истории.")
    if not set(GROUP_COLUMNS).issubset(observation_groups.columns):
        raise ValueError("Отсутствуют диагностические группы.")
    groups = observation_groups[list(GROUP_COLUMNS)].reset_index(drop=True)
    if groups.isna().any().any():
        raise ValueError("Диагностические группы содержат пропуски.")
    for column in ("is_known_gap_day", "is_diagnostic_hour"):
        if not pd.api.types.is_bool_dtype(groups[column]):
            raise ValueError(f"Ожидается логический столбец {column}.")

    errors = _error_statistics(target[TARGET_COLUMN].to_numpy(), y_pred)
    overall = errors.sum().to_frame().T
    overall.index = pd.Index(["all_eligible"], name="evaluation_subset")

    group_tables = []
    for column in GROUP_COLUMNS:
        statistics = errors.groupby(
            groups[column], sort=True, observed=True
        ).sum()
        statistics.index = pd.MultiIndex.from_arrays(
            [[column] * len(statistics), statistics.index.astype(str)],
            names=["group_type", "group"],
        )
        group_tables.append(statistics)

    sensitivity = pd.concat(
        [
            overall,
            errors.loc[~groups["is_known_gap_day"]].sum().to_frame().T,
            errors.loc[~groups["is_diagnostic_hour"]].sum().to_frame().T,
        ],
        ignore_index=True,
    )
    sensitivity.index = pd.Index(
        ["all_eligible", "without_gap_day", "without_diagnostic_hours"],
        name="evaluation_subset",
    )

    station_ids = target["station_id"].reset_index(drop=True)
    hours = target["interval_start"].dt.hour.reset_index(drop=True).rename("hour")
    stations = errors.groupby(station_ids, sort=True, observed=True).sum()
    profiles = errors[["n_observations", "sum_error"]].groupby(
        [station_ids, hours], sort=True, observed=True
    ).sum()

    # Идентифицируем состав, порядок, target и диагностические группы.
    digest = hashlib.sha256()
    for frame in (target[MODEL_KEY_COLUMNS + [TARGET_COLUMN]], groups):
        row_hashes = pd.util.hash_pandas_object(frame, index=False)
        digest.update(row_hashes.to_numpy().tobytes())

    return FoldEvaluation(
        cutoff=cutoff,
        signature=digest.hexdigest(),
        overall=overall,
        groups=pd.concat(group_tables),
        sensitivity=sensitivity,
        stations=stations,
        profiles=profiles,
    )


def _pool_statistics(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Суммирует статистики совпадающих групп разных фолдов."""
    combined = pd.concat(tables)
    return combined.groupby(
        level=list(range(combined.index.nlevels)), sort=True
    ).sum()


def _profile_errors(profiles: pd.DataFrame) -> pd.Series:
    """Абсолютная ошибка среднего для каждой пары станции и часа."""
    return (profiles["sum_error"] / profiles["n_observations"]).abs()


def _summarize_stations(stations: pd.DataFrame) -> pd.Series:
    """Рассчитывает диагностические показатели по станциям."""
    return pd.Series(
        {
            "n_stations": len(stations),
            "macro_rmse": stations["rmse"].mean(),
            "median_station_rmse": stations["rmse"].median(),
            "p90_station_rmse": stations["rmse"].quantile(0.9),
            "mean_absolute_station_bias": stations["bias"].abs().mean(),
        }
    )


def summarize_evaluation(
    evaluations: list[FoldEvaluation],
) -> EvaluationSummary:
    """Объединяет фолды без хранения развёрнутых предсказаний."""
    if not evaluations:
        raise ValueError("Отсутствуют оценочные блоки.")
    cutoffs = [evaluation.cutoff for evaluation in evaluations]
    if len(set(cutoffs)) != len(cutoffs):
        raise ValueError("Оценочные блоки повторяются.")

    overall = _metrics_from_statistics(
        _pool_statistics([evaluation.overall for evaluation in evaluations])
    ).iloc[0]
    fold_metrics = pd.concat(
        [
            _metrics_from_statistics(evaluation.overall).assign(
                history_cutoff=evaluation.cutoff,
                profile_mae=_profile_errors(evaluation.profiles).mean(),
                **_summarize_stations(
                    _metrics_from_statistics(evaluation.stations)
                ).to_dict(),
            )
            for evaluation in evaluations
        ],
        ignore_index=True,
    ).set_index("history_cutoff").sort_index()

    # Абсолютная ошибка профиля считается ДО объединения фолдов.
    profile_errors = pd.concat(
        [_profile_errors(evaluation.profiles) for evaluation in evaluations]
    )
    overall["profile_mae"] = profile_errors.mean()

    stations = _metrics_from_statistics(
        _pool_statistics([evaluation.stations for evaluation in evaluations])
    )
    station_profiles = profile_errors.groupby(level="station_id").mean()
    stations["profile_mae"] = station_profiles
    station_summary = _summarize_stations(stations)
    station_summary["profile_mae"] = overall["profile_mae"]

    return EvaluationSummary(
        overall=overall,
        folds=fold_metrics,
        groups=_metrics_from_statistics(
            _pool_statistics([evaluation.groups for evaluation in evaluations])
        ),
        sensitivity=_metrics_from_statistics(
            _pool_statistics([evaluation.sensitivity for evaluation in evaluations])
        ),
        stations=stations,
        station_summary=station_summary,
        signatures={
            evaluation.cutoff: evaluation.signature
            for evaluation in evaluations
        },
    )


def relative_improvement_pct(reference: float, candidate: float) -> float:
    """Считает относительное снижение ошибки с обработкой нулевой базы."""
    if (
        not np.isfinite([reference, candidate]).all()
        or min(reference, candidate) < 0
    ):
        raise ValueError("Ошибки должны быть конечными и неотрицательными.")
    if reference == 0:
        return 0.0 if candidate == 0 else -np.inf
    return 100 * (reference - candidate) / reference


def compare_evaluations(
    baseline: EvaluationSummary,
    candidate: EvaluationSummary,
    criteria: dict[str, int | float],
) -> pd.DataFrame:
    """Проверяет согласованные критерии практического преимущества."""
    if baseline.signatures != candidate.signatures:
        raise ValueError("Модели оценены на разных наблюдениях или группах.")
    fold_improvements = [
        relative_improvement_pct(
            baseline.folds.loc[cutoff, "rmse"],
            candidate.folds.loc[cutoff, "rmse"],
        )
        for cutoff in baseline.folds.index
    ]
    min_folds = criteria["min_improved_folds"]
    if not 1 <= min_folds <= len(fold_improvements):
        raise ValueError("Некорректное требование к числу улучшенных фолдов.")

    rmse_improvement = relative_improvement_pct(
        baseline.overall["rmse"], candidate.overall["rmse"]
    )
    positive_mae_improvement = (
        relative_improvement_pct(
            baseline.overall["positive_mae"], candidate.overall["positive_mae"]
        )
        if baseline.overall["n_positive"] > 0
        else np.nan
    )
    profile_improvement = relative_improvement_pct(
        baseline.overall["profile_mae"], candidate.overall["profile_mae"]
    )
    checks = pd.DataFrame.from_records(
        [
            (
                "rmse_improvement_pct",
                rmse_improvement,
                criteria["min_rmse_improvement_pct"],
            ),
            (
                "n_improved_folds",
                sum(value > 0 for value in fold_improvements),
                min_folds,
            ),
            (
                "worst_fold_improvement_pct",
                min(fold_improvements),
                -criteria["max_fold_rmse_degradation_pct"],
            ),
            (
                "positive_mae_improvement_pct",
                positive_mae_improvement,
                -criteria["max_positive_mae_degradation_pct"],
            ),
            (
                "profile_mae_improvement_pct",
                profile_improvement,
                -criteria["max_profile_mae_degradation_pct"],
            ),
        ],
        columns=["criterion", "actual", "minimum"],
    ).set_index("criterion")
    checks["passed"] = checks["actual"].ge(checks["minimum"]) | np.isclose(
        checks["actual"], checks["minimum"], rtol=0, atol=1e-10
    )
    return checks


def compare_station_errors(
    baseline: EvaluationSummary,
    candidate: EvaluationSummary,
) -> pd.DataFrame:
    """Сопоставляет объединённые ошибки отдельных станций."""
    if baseline.signatures != candidate.signatures:
        raise ValueError("Модели оценены на разных наблюдениях или группах.")
    result = pd.DataFrame(
        {
            "baseline_rmse": baseline.stations["rmse"],
            "candidate_rmse": candidate.stations["rmse"],
        }
    )
    result["rmse_reduction"] = (
        result["baseline_rmse"] - result["candidate_rmse"]
    )
    result["improved"] = result["rmse_reduction"].gt(0)
    return result
