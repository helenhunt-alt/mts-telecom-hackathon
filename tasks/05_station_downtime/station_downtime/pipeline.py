"""Точные интервалы отсутствия сессий, каузальные признаки и временная оценка.

Нулевой интервал — наблюдаемое отсутствие сессий положительной длительности.
Причина и техническое состояние оборудования по этим данным неизвестны.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

SECOND = 1_000_000_000
DAY = 86400 * SECOND
QUALITY_STEP = 900 * SECOND


@dataclass(frozen=True)
class PipelineConfig:
    """Три пользовательские настройки. Порог — вероятность, а не precision."""

    feature_window_minutes: int = 15
    long_downtime_hours: float = 3.0
    alert_threshold: float = 0.4

    def __post_init__(self):
        if not isinstance(self.feature_window_minutes, (int, np.integer)) or self.feature_window_minutes not in (5, 15, 30, 60):
            raise ValueError("Окно признаков должно быть 5, 15, 30 или 60 минут.")
        if not np.isfinite(self.long_downtime_hours) or self.long_downtime_hours <= 0:
            raise ValueError("Граница длительности должна быть положительным числом часов.")
        if not np.isfinite(self.alert_threshold) or not 0 <= self.alert_threshold <= 1:
            raise ValueError("Порог оповещения должен находиться от 0 до 1.")
        object.__setattr__(self, "feature_window_minutes", int(self.feature_window_minutes))
        object.__setattr__(self, "long_downtime_hours", float(self.long_downtime_hours))
        object.__setattr__(self, "alert_threshold", float(self.alert_threshold))

    @property
    def tag(self) -> str:
        hours = str(float(self.long_downtime_hours)).replace(".", "p")
        threshold = str(float(self.alert_threshold)).replace(".", "p")
        return f"w{self.feature_window_minutes}_long{hours}_prob{threshold}"


@dataclass
class PreparedData:
    sessions: dict[int, tuple[np.ndarray, np.ndarray]]
    profiles: pd.DataFrame
    edges: np.ndarray
    network_usable: np.ndarray
    network_starts: np.ndarray
    train_end: pd.Timestamp
    validation_end: pd.Timestamp
    observation_start: pd.Timestamp
    observation_end: pd.Timestamp
    source_path: Path


@dataclass
class ComparisonResult:
    validation: pd.DataFrame
    test: pd.DataFrame
    coverage: pd.DataFrame
    common_validation: pd.DataFrame
    profiles: pd.DataFrame
    output_dir: Path


def timestamp_ns(values: pd.Series) -> np.ndarray:
    return values.to_numpy(dtype="datetime64[ns]").view("int64")


def mean_activity(starts, ends, edges) -> np.ndarray:
    """Секунды каждой сессии учитываются отдельно, включая пересечения."""
    boundaries = (edges - edges[0]) / SECOND

    def integral(events):
        relative = np.sort((events - edges[0]) / SECOND)
        prefix = np.r_[0.0, np.cumsum(relative)]
        count = np.searchsorted(relative, boundaries, side="left")
        return boundaries * count - prefix[count]

    positive = ends > starts
    seconds = np.diff(integral(starts[positive]) - integral(ends[positive]))
    return np.maximum(seconds, 0) / np.diff(boundaries)


def historical_reference(values, slots, weekend=None, minimum=7):
    """Предыдущие 28 календарных дней, исключая текущий день целиком."""
    grid = pd.DataFrame(np.asarray(values).reshape(-1, slots))
    if weekend is None:
        return grid.shift(1).rolling(28, min_periods=minimum).mean().to_numpy().ravel()
    result = np.full(grid.shape, np.nan)
    for kind in (False, True):
        masked = grid.copy()
        masked.loc[weekend != kind] = np.nan
        selected = weekend == kind
        result[selected] = masked.shift(1).rolling(
            28, min_periods=minimum
        ).mean().to_numpy()[selected]
    return result.ravel()


def exact_zero_gaps(starts, ends, observation_start, observation_end):
    """Промежутки между объединёнными активными интервалами в наносекундах.

    Соприкасающиеся интервалы разрыва не создают. Начальный неизвестный
    промежуток до первого наблюдаемого подключения не выдаётся как событие.
    Последний промежуток после последней сессии цензурирован справа.
    """
    positive = (ends > starts) & (starts < observation_end) & (ends > observation_start)
    starts = np.maximum(starts[positive], observation_start)
    ends = np.minimum(ends[positive], observation_end)
    if len(starts) == 0:
        return np.array([], dtype="int64"), np.array([], dtype="int64"), np.array([], dtype=bool)
    order = np.argsort(starts, kind="stable")
    starts, ends = starts[order], ends[order]
    covered_end = np.maximum.accumulate(ends)
    gap = starts[1:] > covered_end[:-1]
    begin = covered_end[:-1][gap]
    finish = starts[1:][gap]
    censored = np.zeros(len(begin), dtype=bool)
    if covered_end[-1] < observation_end:
        begin = np.r_[begin, covered_end[-1]]
        finish = np.r_[finish, observation_end]
        censored = np.r_[censored, True]
    return begin, finish, censored


def censor_at_network_gaps(begin, finish, censored, quality_edges, network_usable):
    """Сохраняет наблюдаемый префикс до первой неопределённости регистрации.

    Это проверка пригодности будущей метки. Признаки в момент прогноза
    используют только уже завершившийся интервал контроля регистрации.
    """
    invalid_starts = quality_edges[:-1][~network_usable]
    invalid_ends = quality_edges[1:][~network_usable]
    observed_end = finish.copy()
    result_censored = censored.copy()
    if len(invalid_starts):
        position = np.searchsorted(invalid_ends, begin, side="right")
        exists = position < len(invalid_starts)
        indices = np.flatnonzero(exists)
        intersects = invalid_starts[position[indices]] < finish[indices]
        indices = indices[intersects]
        observed_end[indices] = np.maximum(begin[indices], invalid_starts[position[indices]])
        result_censored[indices] = True
    return observed_end, result_censored


def prepare_data(data_path, train_end="2014-10-01", validation_end="2014-11-01"):
    """Читает исходный Parquet и выбирает когорту на обучающем периоде."""
    data_path = Path(data_path).resolve()
    frame = pd.read_parquet(data_path, columns=["station_id", "start_time", "end_time"])
    if frame[["start_time", "end_time"]].isna().any().any():
        raise ValueError("Временные метки содержат пропуски.")
    if (frame.end_time < frame.start_time).any():
        raise ValueError("Есть сессии с отрицательной длительностью.")
    start = frame.start_time.min().ceil("D")
    end = frame.start_time.max().floor("D")
    train_end, validation_end = pd.Timestamp(train_end), pd.Timestamp(validation_end)
    if not start < train_end < validation_end < end:
        raise ValueError("Нужны последовательные непустые train, validation и test.")
    number_windows = (end.value - start.value) // QUALITY_STEP
    edges = start.value + np.arange(number_windows + 1, dtype="int64") * QUALITY_STEP
    network_starts = np.diff(np.searchsorted(np.sort(timestamp_ns(frame.start_time)), edges))
    reference = historical_reference(network_starts, 96)
    ratio = np.divide(network_starts, reference, out=np.full(len(reference), np.nan), where=reference > 0)
    usable = (network_starts > 0) & ~(ratio < 0.10)
    train_windows = (train_end.value - start.value) // QUALITY_STEP
    train_days = int(train_windows // 96)
    good_days = usable[:train_windows].reshape(train_days, 96).mean(axis=1) >= .9
    if good_days.sum() < 90:
        raise ValueError("Для текущего критерия регулярности нужно ≥90 пригодных дней train.")
    profiles, selected = [], {}
    for station, rows in frame.dropna(subset=["station_id"]).groupby("station_id", sort=True):
        starts, ends = timestamp_ns(rows.start_time), timestamp_ns(rows.end_time)
        active = mean_activity(starts, ends, edges)[:train_windows] > 1e-8
        occupancy = float(active[usable[:train_windows]].mean())
        daily = (active & usable[:train_windows]).reshape(train_days, 96).any(axis=1)
        active_days = float(daily[good_days].mean())
        regular = occupancy >= .8 and active_days >= .9
        profiles.append({"station_id": int(station), "regular": regular,
                         "train_active_window_fraction": occupancy,
                         "train_active_day_fraction": active_days})
        if regular:
            selected[int(station)] = (starts, ends)
    if not selected:
        raise ValueError("Нет станций с достаточным покрытием обучающего периода.")
    return PreparedData(selected, pd.DataFrame(profiles), edges, usable, network_starts,
                        train_end, validation_end, start, end, data_path)


BASE_FEATURES = [
    "previous_window_activity", "previous_activity_ratio", "recent_activity_mean",
    "recent_zero_fraction", "expected_activity", "past_active_fraction",
    "hour", "minute", "dow", "is_weekend", "previous_network_starts",
]
HISTORY_FEATURES = ["past_event_count", "past_duration_median", "past_label_count", "past_long_fraction"]
FEATURES = BASE_FEATURES + HISTORY_FEATURES


def add_causal_history(events):
    """Для текущего прогноза доступны только более ранние известные метки."""
    features = pd.DataFrame(np.nan, index=events.index, columns=HISTORY_FEATURES)
    for _, rows in events.groupby("station_id", sort=False):
        query = rows[["prediction_time"]].copy().sort_values("prediction_time")
        query["prediction_time"] = query.prediction_time.astype("datetime64[ns]")
        query["_row"] = query.index
        for label_time, target, columns in [
            ("duration_available_at", "duration_hours", HISTORY_FEATURES[:2]),
            ("long_available_at", "target_long", HISTORY_FEATURES[2:]),
        ]:
            known = rows.loc[rows[label_time].notna()].sort_values(label_time)
            if known.empty:
                continue
            count = np.arange(1, len(known) + 1)
            values = known[target].to_numpy(dtype=float)
            statistic = pd.Series(values).rolling(20, min_periods=3).median().to_numpy()
            if target == "target_long":
                statistic = (values.cumsum() + 3) / (count + 20)
            past = pd.DataFrame({"available_at": known[label_time].to_numpy(dtype="datetime64[ns]"),
                                 columns[0]: count, columns[1]: statistic})
            matched = pd.merge_asof(query, past, left_on="prediction_time", right_on="available_at",
                                    allow_exact_matches=False)
            features.loc[matched._row, columns] = matched[columns].to_numpy()
    return pd.concat([events, features.astype("float32")], axis=1)


def build_events(prepared: PreparedData, config: PipelineConfig):
    """Точные события и признаки, известные при окончании последней сессии."""
    step = config.feature_window_minutes * 60 * SECOND
    number_windows = (prepared.observation_end.value - prepared.observation_start.value) // step
    edges = prepared.observation_start.value + np.arange(number_windows + 1, dtype="int64") * step
    slots = 1440 // config.feature_window_minutes
    weekend = pd.date_range(prepared.observation_start, prepared.observation_end,
                            freq="D", inclusive="left").dayofweek >= 5
    # Окно для исторической нормы пригодно, только если все пересекаемые
    # интервалы контроля регистрации пригодны. Окно 5 мин наследует статус 15 мин.
    first_quality = np.searchsorted(prepared.edges, edges[:-1], side="right") - 1
    last_quality = np.searchsorted(prepared.edges, edges[1:], side="left")
    bad_prefix = np.r_[0, (~prepared.network_usable).cumsum()]
    grid_usable = (bad_prefix[last_quality] - bad_prefix[first_quality]) == 0
    parts, audits = [], []
    for station, (starts, ends) in prepared.sessions.items():
        load = mean_activity(starts, ends, edges)
        support = (edges[:-1] >= ((starts.min() + step - 1) // step) * step)
        support &= edges[1:] <= (max(starts.max(), ends.max()) // step) * step
        available = support & grid_usable
        reference = historical_reference(np.where(available, load, np.nan), slots, weekend)
        active_probability = historical_reference(np.where(available, (load > 1e-8).astype(float), np.nan), slots, weekend)
        begin, finish, censored = exact_zero_gaps(starts, ends,
            prepared.observation_start.value, prepared.observation_end.value)
        if not len(begin):
            continue
        observed_end, censored = censor_at_network_gaps(begin, finish, censored,
                                                       prepared.edges, prepared.network_usable)
        slot = np.searchsorted(edges, begin, side="right") - 1
        last_quality = np.searchsorted(prepared.edges, begin, side="right") - 2
        valid_index = (slot > 0) & (slot < len(load)) & (last_quality >= 0)
        safe_slot = np.clip(slot, 0, len(load) - 1)
        safe_quality = np.clip(last_quality, 0, len(prepared.network_usable) - 1)
        admitted = (valid_index & prepared.network_usable[safe_quality]
                    & (reference[safe_slot] >= 1.) & (active_probability[safe_slot] >= .8))
        audits.append({"station_id": station, "raw_zero_events": len(begin),
                       "context_admitted": int(admitted.sum())})
        begin, observed_end, censored = begin[admitted], observed_end[admitted], censored[admitted]
        slot, quality = slot[admitted], last_quality[admitted]
        observed_hours = (observed_end - begin) / (3600 * SECOND)
        is_long = observed_hours >= config.long_downtime_hours
        label_known = ~censored | is_long
        times = pd.to_datetime(begin, unit="ns")
        long_available = pd.Series(pd.NaT, index=np.arange(len(begin)), dtype="datetime64[ns]")
        long_available.loc[is_long] = times[is_long] + pd.to_timedelta(config.long_downtime_hours, unit="h")
        long_available.loc[label_known & ~is_long] = pd.to_datetime(observed_end[label_known & ~is_long])
        previous_ratio = np.divide(load, reference, out=np.full(len(load), np.nan), where=reference > 0)
        previous_mean = pd.Series(load).shift(1).rolling(4, min_periods=1).mean().to_numpy()
        previous_zero = pd.Series(load <= 1e-8).shift(1).rolling(4, min_periods=1).mean().to_numpy()
        parts.append(pd.DataFrame({
            "event_id": [f"{station}:{value}" for value in begin],
            "station_id": station, "prediction_time": times,
            "observed_end": pd.to_datetime(observed_end), "right_censored": censored,
            "observed_hours": observed_hours,
            "duration_hours": np.where(censored, np.nan, observed_hours),
            "duration_available_at": pd.Series(pd.to_datetime(observed_end)).where(~censored),
            "target_long": pd.arrays.BooleanArray(is_long, ~label_known),
            "long_available_at": long_available,
            "feature_cutoff": pd.to_datetime(edges[slot]),
            "previous_window_activity": load[slot - 1],
            "previous_activity_ratio": previous_ratio[slot - 1],
            "recent_activity_mean": previous_mean[slot],
            "recent_zero_fraction": previous_zero[slot],
            "expected_activity": reference[slot], "past_active_fraction": active_probability[slot],
            "hour": times.hour, "minute": times.minute, "dow": times.dayofweek,
            "is_weekend": times.dayofweek >= 5,
            "previous_network_starts": prepared.network_starts[quality],
        }))
    if not parts:
        raise ValueError("Выбранные параметры не оставили пригодных событий.")
    events = pd.concat(parts, ignore_index=True)
    return add_causal_history(events), pd.DataFrame(audits)


def split_masks(events, prepared, split):
    boundaries = {
        "train": (prepared.observation_start, prepared.train_end),
        "validation": (prepared.train_end, prepared.validation_end),
        "test": (prepared.validation_end, prepared.observation_end),
    }
    lower, upper = boundaries[split]
    in_period = events.prediction_time.ge(lower) & events.prediction_time.lt(upper)
    return in_period, in_period & events.duration_available_at.le(upper), in_period & events.long_available_at.le(upper)


def train_models(events, prepared, config):
    _, regression, classification = split_masks(events, prepared, "train")
    y = events.loc[classification, "target_long"].to_numpy(dtype=bool)
    if regression.sum() < 50 or classification.sum() < 50 or len(np.unique(y)) < 2:
        raise ValueError("Недостаточно размеченных событий или классов для обучения с этими параметрами.")
    parameters = dict(max_iter=100, max_leaf_nodes=15, min_samples_leaf=50, max_bins=64,
                      learning_rate=.1, l2_regularization=1., early_stopping=False, random_state=42)
    regressor = HistGradientBoostingRegressor(loss="quantile", quantile=.75, **parameters)
    classifier = HistGradientBoostingClassifier(loss="log_loss", **parameters)
    with threadpool_limits(limits=4):
        regressor.fit(events.loc[regression, FEATURES], events.loc[regression, "duration_hours"])
        classifier.fit(events.loc[classification, FEATURES], y)
    return {"regressor": regressor, "classifier": classifier, "features": FEATURES,
            "baseline_duration": float(events.loc[regression, "duration_hours"].median()),
            "baseline_probability": float(y.mean()), "config": asdict(config),
            "train_regression_events": int(regression.sum()), "train_classification_events": int(classification.sum()),
            "python_version": sys.version.split()[0], "sklearn_version": version("scikit-learn")}


def metric_row(predictions, threshold, long_hours, baseline_duration):
    reg = predictions.loc[predictions.regression_eligible]
    cls = predictions.loc[predictions.classification_eligible]
    result = {"candidates": len(predictions), "regression_events": len(reg), "classification_events": len(cls),
              "mae_hours": np.nan, "long_mae_hours": np.nan, "baseline_mae_hours": np.nan,
              "ap": np.nan, "baseline_ap": np.nan, "precision": np.nan, "recall": np.nan,
              "f2": np.nan, "alerts": 0, "false_alerts": 0, "positive_fraction": np.nan}
    if len(reg):
        error = np.abs(reg.predicted_hours - reg.duration_hours)
        long = reg.duration_hours >= long_hours
        result.update(mae_hours=float(error.mean()), baseline_mae_hours=float(np.abs(baseline_duration - reg.duration_hours).mean()),
                      long_mae_hours=float(error[long].mean()) if long.any() else np.nan)
    if len(cls):
        actual = cls.target_long.to_numpy(dtype=bool)
        alert = cls.probability.to_numpy() >= threshold
        tp, fp, fn = int((alert & actual).sum()), int((alert & ~actual).sum()), int((~alert & actual).sum())
        precision = tp / (tp + fp) if tp + fp else 0.
        recall = tp / (tp + fn) if tp + fn else np.nan
        f2 = 5 * tp / (5 * tp + 4 * fn + fp) if 5 * tp + 4 * fn + fp else 0.
        result.update(ap=float(average_precision_score(actual, cls.probability)) if actual.any() else np.nan,
                      baseline_ap=float(actual.mean()), positive_fraction=float(actual.mean()),
                      precision=precision, recall=recall, f2=f2, alerts=int(alert.sum()), false_alerts=fp)
    return result


def evaluate(events, prepared, models, config, split):
    in_period, regression, classification = split_masks(events, prepared, split)
    rows = events.loc[in_period].copy()
    rows["predicted_hours"] = np.nan
    rows["probability"] = np.nan
    if len(rows):
        with threadpool_limits(limits=4):
            rows["predicted_hours"] = models["regressor"].predict(rows[models["features"]]).clip(min=0)
            rows["probability"] = models["classifier"].predict_proba(rows[models["features"]])[:, 1]
    rows["regression_eligible"] = regression.loc[rows.index]
    rows["classification_eligible"] = classification.loc[rows.index]
    rows["alert"] = rows.probability >= config.alert_threshold
    metrics = metric_row(rows, config.alert_threshold, config.long_downtime_hours, models["baseline_duration"])
    return {"config": config.tag, "split": split, **asdict(config), **metrics}, rows


def run_configurations(prepared, configs, output_dir, test_config=None, model_variant="baseline"):
    """Сравнивает все настройки на validation, test — для заданной заранее.

    Модели переиспользуются при изменении только порога вероятности.
    Изменение окна или целевой длительности вызывает новое обучение.
    """
    configs = list(configs)
    if model_variant not in ("baseline", "enriched"):
        raise ValueError("Вариант модели должен быть baseline или enriched.")
    if not configs or len(set(configs)) != len(configs):
        raise ValueError("Нужен непустой список уникальных конфигураций.")
    if test_config is not None and test_config not in configs:
        raise ValueError("Тестовая конфигурация должна присутствовать в сравнении.")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared.profiles.to_csv(output_dir / "station_profiles.csv", index=False)
    cache, validation_rows, test_rows, coverage_rows, predictions = {}, [], [], [], {}
    for config in configs:
        print(f"Запуск {config.tag}", flush=True)
        key = (config.feature_window_minutes, config.long_downtime_hours)
        if key not in cache:
            events, audit = build_events(prepared, config)
            if model_variant == "enriched":
                from .features import add_exact_features
                from .models import train_enriched_models
                events = add_exact_features(events, prepared)
                models = train_enriched_models(events, prepared, config)
            else:
                models = train_models(events, prepared, config)
            cache[key] = (events, audit, models)
        events, audit, fitted = cache[key]
        models = {**fitted, "config": asdict(config)}
        config_dir = output_dir / config.tag
        config_dir.mkdir(exist_ok=True)
        audit.to_csv(config_dir / "event_selection.csv", index=False)
        events.to_parquet(config_dir / "events.parquet", index=False)
        joblib.dump(models, config_dir / "models.joblib")
        validation, validation_predictions = evaluate(events, prepared, models, config, "validation")
        validation_rows.append(validation)
        predictions[config] = validation_predictions
        validation_predictions.to_parquet(config_dir / "validation_predictions.parquet", index=False)
        for split in ("train", "validation", "test"):
            candidate, regression, classification = split_masks(events, prepared, split)
            coverage_rows.append({"config": config.tag, "split": split, "candidates": int(candidate.sum()),
                                  "regression_events": int(regression.sum()), "classification_events": int(classification.sum()),
                                  "right_censored": int(events.loc[candidate, "right_censored"].sum())})
        if config == test_config:
            metrics, rows = evaluate(events, prepared, models, config, "test")
            test_rows.append(metrics)
            rows.to_parquet(config_dir / "test_predictions.parquet", index=False)
        with (config_dir / "config.json").open("w", encoding="utf-8") as file:
            json.dump({**asdict(config), "source": str(prepared.source_path),
                       "model_variant": model_variant,
                       "train_end": str(prepared.train_end), "validation_end": str(prepared.validation_end),
                       "observation_end": str(prepared.observation_end),
                       "versions": {name: version(name) for name in ("pandas", "numpy", "scikit-learn", "pyarrow")}},
                      file, ensure_ascii=False, indent=2)

    common_rows = []
    for long_hours in sorted({c.long_downtime_hours for c in configs}):
        selected = [c for c in configs if c.long_downtime_hours == long_hours]
        common_reg, common_cls = None, None
        for config in selected:
            rows = predictions[config]
            reg_ids = set(rows.loc[rows.regression_eligible, "event_id"])
            cls_ids = set(rows.loc[rows.classification_eligible, "event_id"])
            common_reg = reg_ids if common_reg is None else common_reg & reg_ids
            common_cls = cls_ids if common_cls is None else common_cls & cls_ids
        for config in selected:
            rows = predictions[config].loc[predictions[config].event_id.isin(common_reg | common_cls)].copy()
            rows["regression_eligible"] = rows.event_id.isin(common_reg)
            rows["classification_eligible"] = rows.event_id.isin(common_cls)
            models = cache[(config.feature_window_minutes, long_hours)][2]
            common_rows.append({"config": config.tag, **asdict(config),
                               **metric_row(rows, config.alert_threshold, long_hours, models["baseline_duration"])})
    result = ComparisonResult(pd.DataFrame(validation_rows), pd.DataFrame(test_rows), pd.DataFrame(coverage_rows),
                              pd.DataFrame(common_rows), prepared.profiles, output_dir)
    for name in ("validation", "test", "coverage", "common_validation"):
        getattr(result, name).to_csv(output_dir / f"{name}.csv", index=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/sessions.parquet"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/configurable_downtime"))
    parser.add_argument("--window-minutes", type=int, default=15)
    parser.add_argument("--long-hours", type=float, default=3.)
    parser.add_argument("--alert-threshold", type=float, default=.4)
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--model-variant", choices=["baseline", "enriched"], default="baseline")
    args = parser.parse_args()
    config = PipelineConfig(args.window_minutes, args.long_hours, args.alert_threshold)
    prepared = prepare_data(args.data)
    result = run_configurations(prepared, [config], args.output,
                                config if args.evaluate_test else None, model_variant=args.model_variant)
    print(result.validation.to_string(index=False))
    if len(result.test):
        print(result.test.to_string(index=False))


if __name__ == "__main__":
    main()
