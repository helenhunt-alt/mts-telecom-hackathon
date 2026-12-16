"""Проверка артефактов и воспроизведение итоговых оценок."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from .experiment_report import write_json
from .hourly import (
    HOURLY_FEATURE_NAMES,
    HOURLY_REFERENCE,
    HourlyEventData,
    build_hourly_features,
    fixed_rules,
)
from .model_data import calculate_file_hash

if TYPE_CHECKING:
    from lightgbm import Booster

MANIFEST_NAME = "solution_manifest.json"
FORMAT_VERSION = 1
HOURLY_LAG_COLUMNS = (0, 1, 3, 5, 6, 9, 10, 12, 13, 14)
HOURLY_LINEAR_WIDTHS = {"Линейная, 12": 12, "Ridge, 28": 28}
HOURLY_METHOD_WIDTHS = {
    "LightGBM, 3": 3,
    "LightGBM, 7": 7,
    "Лаги без состояния": len(HOURLY_LAG_COLUMNS),
    "LightGBM, 12": 12,
    "LightGBM, 28": 28,
    "Поправка, 28": 28,
}


def hourly_feature_indices(method: str) -> list[int]:
    """Возвращает порядок признаков конкретной почасовой модели."""
    if method == "Лаги без состояния":
        return list(HOURLY_LAG_COLUMNS)
    width = HOURLY_LINEAR_WIDTHS.get(method, HOURLY_METHOD_WIDTHS.get(method))
    if width is None:
        raise ValueError(f"Неизвестный почасовой метод: {method}.")
    return list(range(width))


def select_hourly_method(
    table: pd.DataFrame,
    candidates: list[str],
    months: list[str],
    criteria: dict,
) -> tuple[str, list[str]]:
    """Выбирает метод по пяти условиям на общей валидационной выборке."""
    reference = table.loc[HOURLY_REFERENCE]
    metrics = ["RMSE", *months, "MAE при L > 0", "Profile MAE"]
    if not np.isfinite(reference[metrics].to_numpy(dtype=float)).all():
        raise ValueError("Не определены метрики почасового ориентира.")
    eligible = []
    for name in candidates:
        values = table.loc[name]
        if not np.isfinite(values[metrics].to_numpy(dtype=float)).all():
            continue
        if (
            values.RMSE <= (1 - criteria["min_rmse_improvement_pct"] / 100) * reference.RMSE
            and (values[months] < reference[months]).sum() >= criteria["min_improved_folds"]
            and (values[months] <= (1 + criteria["max_fold_rmse_degradation_pct"] / 100) * reference[months]).all()
            and values["MAE при L > 0"] <= (1 + criteria["max_positive_mae_degradation_pct"] / 100) * reference["MAE при L > 0"]
            and values["Profile MAE"] <= (1 + criteria["max_profile_mae_degradation_pct"] / 100) * reference["Profile MAE"]
        ):
            eligible.append(name)
    if not eligible:
        return HOURLY_REFERENCE, eligible
    return table.loc[eligible, "RMSE"].idxmin(), eligible


def solution_files(protocol: dict) -> list[str]:
    """Определяет файлы итогового решения на тестовом периоде."""
    month = pd.Timestamp(protocol["final_test_start"]).strftime("%Y-%m")
    files = [
        "results/protocol.json",
        f"results/monthly/predictions_{month}.parquet",
        "models/monthly_reference.npz",
    ]
    choice = protocol["hourly_choice"]
    if choice in HOURLY_METHOD_WIDTHS:
        files.append("models/hourly_november.txt")
    elif choice in HOURLY_LINEAR_WIDTHS:
        files.append("models/hourly_november.npz")
    elif choice not in (None, HOURLY_REFERENCE):
        raise ValueError(f"Неизвестный итоговый почасовой метод: {choice}.")
    return files


def save_solution_manifest(local_dir: Path, protocol: dict) -> Path:
    """Связывает файлы итогового решения с завершённым расчётом."""
    files = {
        name: calculate_file_hash(local_dir / name)
        for name in solution_files(protocol)
    }
    path = local_dir / "results" / MANIFEST_NAME
    write_json(
        path,
        {
            "format_version": FORMAT_VERSION,
            "series_id": protocol["series_id"],
            "source_md5": protocol["source_md5"],
            "files": files,
        },
    )
    return path


def verify_solution_files(local_dir: Path, protocol: dict) -> list[Path]:
    """Проверяет состав и контрольные суммы файлов одного расчёта."""
    manifest_path = local_dir / "results" / MANIFEST_NAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["format_version"] != FORMAT_VERSION:
        raise ValueError("Неподдерживаемая версия комплекта решения.")
    if manifest["series_id"] != protocol["series_id"]:
        raise ValueError("Артефакты и протокол относятся к разным расчётам.")
    if set(manifest["files"]) != set(solution_files(protocol)):
        raise ValueError("Некорректный состав файлов решения.")
    if manifest["source_md5"] != protocol["source_md5"]:
        raise ValueError("Исходный датасет не соответствует расчёту.")
    paths = []
    for name, digest in manifest["files"].items():
        path = local_dir / name
        if calculate_file_hash(path) != digest:
            raise ValueError(f"Изменился файл итогового решения: {name}.")
        paths.append(path)
    return paths


def load_solution_protocol(local_dir: Path, data_path: Path) -> dict:
    """Проверяет версию исходных данных и целостность итоговых файлов."""
    protocol_path = local_dir / "results" / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    verify_solution_files(local_dir, protocol)
    if calculate_file_hash(data_path, "md5") != protocol["source_md5"]:
        raise ValueError("Исходный датасет не соответствует расчёту.")
    return protocol


def load_monthly_station_predictions(
    local_dir: Path, station_id: int, protocol: dict
) -> pd.DataFrame:
    """Загружает оценки станции и сверяет ориентир с архивом профиля."""
    cutoff = pd.Timestamp(protocol["final_test_start"])
    end = pd.Timestamp(protocol["final_test_end"])
    path = local_dir / "results" / "monthly" / f"predictions_{cutoff:%Y-%m}.parquet"
    frame = pd.read_parquet(path, filters=[("station_id", "=", station_id)])
    frame = frame.sort_values("interval_start").reset_index(drop=True)
    expected = pd.date_range(cutoff, end, inclusive="left", freq="h")
    if (not frame["station_id"].eq(station_id).all()
            or not frame["history_cutoff"].eq(cutoff).all()
            or not pd.DatetimeIndex(frame["interval_start"]).equals(expected)):
        raise ValueError("Ключи месячных прогнозов не соответствуют протоколу.")
    with np.load(local_dir / "models" / "monthly_reference.npz") as archive:
        positions = np.flatnonzero(archive["station_ids"] == station_id)
        if len(positions) != 1:
            raise ValueError("Станция отсутствует в архиве ориентира.")
        start = int(positions[0]) * len(expected)
        indices = archive["index"][start : start + len(expected)]
        reference = archive["week"][indices]
    np.testing.assert_array_equal(reference, frame["baseline"].to_numpy())
    selected_column = (
        "baseline" if protocol["selected_monthly"] == protocol["baseline"]
        else "candidate"
    )
    np.testing.assert_array_equal(frame["selected"], frame[selected_column])
    return frame


def predict_hourly_method(
    features: np.ndarray,
    method: str,
    *,
    booster: Booster | None = None,
    linear_weights: np.ndarray | None = None,
    n_threads: int = 4,
) -> np.ndarray:
    """Применяет правило или обученную модель без дообучения."""
    if features.ndim != 2 or features.shape[1] != len(HOURLY_FEATURE_NAMES):
        raise ValueError("Ожидается матрица из 28 почасовых признаков.")
    if method == HOURLY_REFERENCE:
        return fixed_rules(features)[HOURLY_REFERENCE]
    columns = hourly_feature_indices(method)
    if method in HOURLY_LINEAR_WIDTHS:
        weights = np.asarray(linear_weights, dtype=np.float64)
        if weights.shape != (len(columns) + 1,) or not np.isfinite(weights).all():
            raise ValueError("Некорректные коэффициенты линейной модели.")
        prediction = weights[0] + features[:, :len(columns)] @ weights[1:]
    else:
        if booster is None:
            raise ValueError("Нужна обученная модель LightGBM.")
        if list(booster.feature_name()) != [HOURLY_FEATURE_NAMES[j] for j in columns]:
            raise ValueError("Признаки модели не соответствуют протоколу.")
        prediction = booster.predict(features[:, columns], num_threads=n_threads)
        if method == "Поправка, 28":
            prediction += fixed_rules(features)[HOURLY_REFERENCE]
    if not np.isfinite(prediction).all():
        raise ValueError("Модель вернула некорректный прогноз.")
    return prediction.clip(min=0)


def replay_station_hourly(
    data: HourlyEventData,
    days: pd.DatetimeIndex,
    station_id: int,
    protocol: dict,
    models_dir: Path,
    *,
    n_threads: int = 4,
) -> np.ndarray | None:
    """Воспроизводит ноябрьский прогноз одной станции по общей истории сети."""
    method = protocol["hourly_choice"]
    if method is None:
        return None
    if list(protocol["hourly_columns"]) != list(HOURLY_FEATURE_NAMES):
        raise ValueError("Состав почасовых признаков изменился.")
    positions = np.flatnonzero(data.station_ids == station_id)
    if len(positions) != 1:
        raise ValueError("Неизвестная или повторяющаяся станция.")
    left = days.get_loc(pd.Timestamp(protocol["final_test_start"]))
    right = len(days)
    test_end = pd.Timestamp(protocol["final_test_end"])
    if days[-1] + pd.Timedelta(days=1) != test_end:
        raise ValueError("Временная шкала не соответствует протоколу.")
    # Доли продолжения сессий оцениваются по всей сети, не по одной станции.
    counts = data.states.sum(axis=(0, 2), dtype=np.int64)
    one = HourlyEventData(
        data.station_ids[positions],
        data.first_known_hour[positions],
        data.load[positions],
        data.incoming[positions],
        data.states[positions],
        data.carry_by_day,
        data.n_starts[positions],
        data.n_ends[positions],
    )
    x, _ = build_hourly_features(
        one,
        days,
        counts,
        left,
        right,
        window_days=protocol["hourly_window_days"],
        alpha=protocol["smoothing"],
    )
    booster = None
    linear_weights = None
    if method in HOURLY_LINEAR_WIDTHS:
        with np.load(models_dir / "hourly_november.npz") as archive:
            if archive["method"].item() != method:
                raise ValueError("Линейная модель не соответствует протоколу.")
            linear_weights = archive["weights"]
    elif method != HOURLY_REFERENCE:
        from lightgbm import Booster

        booster = Booster(model_file=str(models_dir / "hourly_november.txt"))
    return predict_hourly_method(
        x, method, booster=booster, linear_weights=linear_weights, n_threads=n_threads
    ).reshape(right - left, 24)
