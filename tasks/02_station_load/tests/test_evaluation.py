"""Проверки единого расчёта метрик и сравнения экспериментов."""

import numpy as np
import pandas as pd
import pytest
from src.evaluation import (
    calculate_regression_metrics,
    compare_evaluations,
    compare_station_errors,
    evaluate_fold,
    relative_improvement_pct,
    summarize_evaluation,
)
from src.model_data import TARGET_COLUMN

CRITERIA = {
    "min_rmse_improvement_pct": 2.0,
    "min_improved_folds": 2,
    "max_fold_rmse_degradation_pct": 2.0,
    "max_positive_mae_degradation_pct": 2.0,
    "max_profile_mae_degradation_pct": 2.0,
}


def make_example(month: int, actual: list[float]):
    """Создаёт небольшой целевой блок с диагностическими группами."""
    cutoff = pd.Timestamp(2014, month, 1)
    n_rows = len(actual)
    target = pd.DataFrame(
        {
            "station_id": np.ones(n_rows, dtype=np.int16),
            "interval_start": pd.date_range(cutoff, periods=n_rows, freq="D"),
            "history_cutoff": cutoff,
            TARGET_COLUMN: actual,
        }
    )
    groups = pd.DataFrame(
        {
            "activity_group": pd.Categorical(
                ["Q1"] * n_rows, categories=["Q1", "Q2"]
            ),
            "support_group": "1–24",
            "coverage_group": "Полная",
            "hour": target["interval_start"].dt.hour,
            "day_type": np.where(
                target["interval_start"].dt.dayofweek >= 5,
                "Выходной",
                "Будний",
            ),
            "target_group": np.where(
                target[TARGET_COLUMN] == 0, "0", "Положительная"
            ),
            "is_known_gap_day": np.arange(n_rows) == 0,
            "is_diagnostic_hour": False,
        },
        index=target.index,
    )
    return target, groups


def make_evaluation(month, actual, predicted):
    """Формирует результат одного синтетического фолда."""
    target, groups = make_example(month, actual)
    return evaluate_fold(target, np.asarray(predicted), groups)


def test_known_metrics():
    metrics = calculate_regression_metrics([0, 0, 1, 3], [0, 1, 2, 1])
    assert metrics == pytest.approx(
        {
            "n_observations": 4,
            "n_zero": 2,
            "n_positive": 2,
            "rmse": np.sqrt(1.5),
            "mae": 1,
            "bias": 0,
            "zero_mae": 0.5,
            "positive_mae": 1.5,
            "positive_rmse": np.sqrt(2.5),
        }
    )


@pytest.mark.parametrize(
    "actual,predicted",
    [
        ([], []),
        ([1], [1, 2]),
        ([[1]], [1]),
        ([np.nan], [1]),
        ([1], [np.inf]),
        ([-1], [1]),
        ([1], [-1]),
    ],
)
def test_invalid_metrics(actual, predicted):
    with pytest.raises(ValueError):
        calculate_regression_metrics(actual, predicted)


def test_undefined_group_metrics():
    zero = calculate_regression_metrics([0, 0], [1, 1])
    positive = calculate_regression_metrics([1, 1], [0, 0])
    assert np.isnan(zero["positive_mae"])
    assert np.isnan(zero["positive_rmse"])
    assert np.isnan(positive["zero_mae"])


def test_pooling_matches_direct_metrics():
    first = make_evaluation(8, [0, 2], [1, 3])
    second = make_evaluation(9, [0, 1, 3], [0, 1, 0])
    summary = summarize_evaluation([first, second])
    expected = calculate_regression_metrics([0, 2, 0, 1, 3], [1, 3, 0, 1, 0])
    for key, value in expected.items():
        assert summary.overall[key] == pytest.approx(value)
    assert summary.stations.loc[1, "rmse"] == pytest.approx(expected["rmse"])
    assert summary.station_summary["macro_rmse"] == pytest.approx(expected["rmse"])
    for _, group in summary.groups.groupby(level="group_type"):
        assert group["n_observations"].sum() == 5
    assert summary.sensitivity.loc["without_gap_day", "n_observations"] == 3
    assert summary.sensitivity.loc[
        "without_gap_day", "rmse"
    ] == pytest.approx(np.sqrt(10 / 3))


def test_profile_error_does_not_cancel_between_folds():
    first = make_evaluation(8, [2, 2], [3, 3])
    second = make_evaluation(9, [2], [1])
    summary = summarize_evaluation([first, second])
    assert summary.overall["profile_mae"] == 1
    assert summary.overall["bias"] == pytest.approx(1 / 3)


def test_profile_averages_before_absolute_error_within_fold():
    evaluation = make_evaluation(8, [2, 2], [1, 3])
    summary = summarize_evaluation([evaluation])
    assert summary.overall["profile_mae"] == 0
    assert summary.overall["mae"] == 1


def test_empty_sensitivity_subset():
    summary = summarize_evaluation([make_evaluation(8, [0], [1])])
    assert summary.sensitivity.loc["without_gap_day", "n_observations"] == 0
    assert np.isnan(summary.sensitivity.loc["without_gap_day", "rmse"])


def test_duplicate_fold_rejected():
    evaluation = make_evaluation(8, [1], [1])
    with pytest.raises(ValueError, match="повторяются"):
        summarize_evaluation([evaluation, evaluation])


def test_misaligned_groups_rejected():
    target, groups = make_example(8, [0, 1])
    with pytest.raises(ValueError, match="Индексы"):
        evaluate_fold(target, np.zeros(2), groups.iloc[::-1])


def test_misaligned_prediction_series_rejected():
    target, groups = make_example(8, [0, 1])
    with pytest.raises(ValueError, match="Индекс предсказаний"):
        evaluate_fold(target, pd.Series([0, 1], index=[1, 0]), groups)


def test_duplicate_target_keys_rejected():
    target, groups = make_example(8, [0, 1])
    target.loc[1, "interval_start"] = target.loc[0, "interval_start"]
    with pytest.raises(ValueError, match="повторяющиеся ключи"):
        evaluate_fold(target, np.zeros(2), groups)


def test_zero_reference_error():
    assert relative_improvement_pct(0, 0) == 0
    assert relative_improvement_pct(0, 1) == -np.inf


def test_comparison_rejects_different_observations():
    baseline = summarize_evaluation([make_evaluation(8, [1, 2], [0, 0])])
    candidate = summarize_evaluation([make_evaluation(8, [1, 3], [1, 1])])
    with pytest.raises(ValueError, match="разных наблюдениях"):
        compare_evaluations(baseline, candidate, CRITERIA)


def test_candidate_passes_all_criteria():
    baseline = summarize_evaluation([
        make_evaluation(month, [2, 2], [1, 1]) for month in (8, 9, 10)
    ])
    candidate = summarize_evaluation([
        make_evaluation(month, [2, 2], [1.02, 1.02]) for month in (8, 9, 10)
    ])
    checks = compare_evaluations(baseline, candidate, CRITERIA)
    assert checks["passed"].all()
    assert checks.loc["rmse_improvement_pct", "actual"] == pytest.approx(2)
    assert compare_station_errors(baseline, candidate)["improved"].all()


def test_bad_fold_fails_despite_pooled_improvement():
    baseline = summarize_evaluation([
        make_evaluation(month, [2, 2], [1, 1]) for month in (8, 9, 10)
    ])
    candidate = summarize_evaluation([
        make_evaluation(8, [2, 2], [2, 2]),
        make_evaluation(9, [2, 2], [2, 2]),
        make_evaluation(10, [2, 2], [0.5, 0.5]),
    ])
    checks = compare_evaluations(baseline, candidate, CRITERIA)
    assert checks.loc["rmse_improvement_pct", "passed"]
    assert not checks.loc["worst_fold_improvement_pct", "passed"]



def test_macro_rmse_differs_from_pooled_rmse():
    target, groups = make_example(8, [2, 2, 2])
    target.loc[2, "station_id"] = 2
    evaluation = evaluate_fold(target, np.array([2, 2, 0]), groups)
    summary = summarize_evaluation([evaluation])
    assert summary.overall["rmse"] == pytest.approx(np.sqrt(4 / 3))
    assert summary.station_summary["macro_rmse"] == 1
    assert summary.folds.iloc[0]["macro_rmse"] == 1
    assert summary.station_summary["mean_absolute_station_bias"] == 1


def test_comparison_rejects_different_groups():
    target, groups = make_example(8, [1, 2])
    baseline = summarize_evaluation([
        evaluate_fold(target, np.array([0, 0]), groups)
    ])
    groups["activity_group"] = "Q2"
    candidate = summarize_evaluation([
        evaluate_fold(target, np.array([1, 1]), groups)
    ])
    with pytest.raises(ValueError, match="разных наблюдениях"):
        compare_evaluations(baseline, candidate, CRITERIA)


def test_undefined_positive_criterion_does_not_pass():
    baseline = summarize_evaluation([
        make_evaluation(month, [0], [1]) for month in (8, 9, 10)
    ])
    candidate = summarize_evaluation([
        make_evaluation(month, [0], [0]) for month in (8, 9, 10)
    ])
    checks = compare_evaluations(baseline, candidate, CRITERIA)
    assert np.isnan(checks.loc["positive_mae_improvement_pct", "actual"])
    assert not checks.loc["positive_mae_improvement_pct", "passed"]
