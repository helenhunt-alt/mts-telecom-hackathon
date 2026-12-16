"""Проверки расширенного отбора и восстановления почасовых моделей."""

import numpy as np
import pandas as pd
import pytest
from src.hourly import HOURLY_FEATURE_NAMES, HOURLY_REFERENCE
from src.solution import (
    HOURLY_LINEAR_WIDTHS,
    HOURLY_METHOD_WIDTHS,
    hourly_feature_indices,
    predict_hourly_method,
    select_hourly_method,
    solution_files,
)

CRITERIA = {
    "min_rmse_improvement_pct": 2.0,
    "min_improved_folds": 2,
    "max_fold_rmse_degradation_pct": 2.0,
    "max_positive_mae_degradation_pct": 2.0,
    "max_profile_mae_degradation_pct": 2.0,
}
MONTHS = ["2014-08", "2014-09", "2014-10"]


@pytest.mark.parametrize("method", list(HOURLY_LINEAR_WIDTHS))
def test_linear_candidate_can_win(method):
    """Линейный метод может победить по тем же пяти условиям."""
    table = pd.DataFrame(
        [[1] * 6, [0.9] * 6, [0.95] * 6],
        index=[HOURLY_REFERENCE, method, "LightGBM, 28"],
        columns=["RMSE", *MONTHS, "MAE при L > 0", "Profile MAE"],
    )
    candidates = [method, "LightGBM, 28"]
    assert select_hourly_method(table, candidates, MONTHS, CRITERIA) == (
        method, candidates
    )
    table.loc[method, MONTHS[-1]] = 1.03
    assert select_hourly_method(table, candidates, MONTHS, CRITERIA) == (
        "LightGBM, 28", ["LightGBM, 28"]
    )
    table.loc["LightGBM, 28", "Profile MAE"] = np.nan
    assert select_hourly_method(table, candidates, MONTHS, CRITERIA) == (
        HOURLY_REFERENCE, []
    )


@pytest.mark.parametrize("method,width", HOURLY_LINEAR_WIDTHS.items())
def test_linear_model_archive(tmp_path, method, width):
    """Проверяет прогноз по сохранённым коэффициентам и тип артефакта."""
    x = np.arange(112, dtype=np.float32).reshape(4, 28) / 10
    weights = np.linspace(-1, 1, width + 1)
    path = tmp_path / "hourly_november.npz"
    np.savez(path, method=method, weights=weights)
    with np.load(path) as restored:
        assert restored["method"].item() == method
        actual = predict_hourly_method(
            x, method, linear_weights=restored["weights"]
        )
    expected = (weights[0] + x[:, :width] @ weights[1:]).clip(min=0)
    np.testing.assert_array_equal(actual, expected)
    assert "models/hourly_november.npz" in solution_files({
        "final_test_start": "2014-11-01", "hourly_choice": method,
    })
    with pytest.raises(ValueError, match="коэффициенты"):
        predict_hourly_method(x, method, linear_weights=weights[:-1])


@pytest.mark.parametrize("method", list(HOURLY_METHOD_WIDTHS))
def test_boosting_feature_mapping(method):
    """Проверяет восстановление всех вариантов бустинга и порядок признаков."""
    lightgbm = pytest.importorskip("lightgbm")
    from src.hourly import fixed_rules

    rng = np.random.default_rng(42)
    x = rng.random((100, 28), dtype=np.float32)
    y = rng.random(len(x))
    columns = hourly_feature_indices(method)
    names = [HOURLY_FEATURE_NAMES[i] for i in columns]
    model = lightgbm.LGBMRegressor(n_estimators=5, n_jobs=1, verbosity=-1)
    model.fit(x[:, columns], y, feature_name=names)
    booster = lightgbm.Booster(model_str=model.booster_.model_to_string())
    expected = booster.predict(x[:, columns], num_threads=1)
    if method == "Поправка, 28":
        expected += fixed_rules(x)[HOURLY_REFERENCE]
    np.testing.assert_array_equal(
        predict_hourly_method(x, method, booster=booster, n_threads=1),
        expected.clip(min=0),
    )
