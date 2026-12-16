"""Модели с дополнительными признаками для точного сессионного пайплайна."""

import sys
from dataclasses import asdict
from importlib.metadata import version

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from .features import CALENDAR_FEATURES, RECENT_FEATURES
from .pipeline import FEATURES, split_masks

ENRICHED_FEATURES = FEATURES + CALENDAR_FEATURES + RECENT_FEATURES


def make_logistic_model(features=ENRICHED_FEATURES):
    """Логарифмы счётчиков, стандартизация, категории и L2-регуляризация."""
    categories = ["station_code", "hour", "dow", "is_weekend"]
    logs = [
        "previous_window_activity", "previous_activity_ratio", "recent_activity_mean",
        "expected_activity", "previous_network_starts", "past_event_count", "past_duration_median",
        "past_label_count", "activity_trailing_5m", "activity_trailing_15m", "activity_trailing_60m",
        "starts_trailing_5m", "starts_trailing_15m", "ends_trailing_15m", "mean_finished_duration_15m",
        "finished_at_onset", "activity_run_hours", "recent_gap_p90", "last_gap_hours",
    ]
    numeric = [column for column in features if column not in categories + logs]
    transform = ColumnTransformer([
        ("logs", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log1p)),
            ("scale", StandardScaler()),
        ]), logs),
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories),
    ])
    return Pipeline([("features", transform), ("model", LogisticRegression(C=.1, max_iter=2000))])


def train_enriched_models(events, prepared, config):
    """Обучает медиану длительности и регуляризованную вероятность долгого события."""
    _, regression, classification = split_masks(events, prepared, "train")
    target = events.loc[classification, "target_long"].to_numpy(dtype=bool)
    if regression.sum() < 50 or classification.sum() < 50 or len(np.unique(target)) < 2:
        raise ValueError("Недостаточно размеченных событий или классов для обучения.")
    regressor = HistGradientBoostingRegressor(
        loss="absolute_error", categorical_features=["station_code"],
        max_iter=100, max_leaf_nodes=15, min_samples_leaf=50, max_bins=255,
        learning_rate=.1, l2_regularization=1., early_stopping=False, random_state=42,
    )
    classifier = make_logistic_model()
    with threadpool_limits(limits=4):
        regressor.fit(events.loc[regression, ENRICHED_FEATURES], events.loc[regression, "duration_hours"])
        classifier.fit(events.loc[classification, ENRICHED_FEATURES], target)
    return {
        "regressor": regressor, "classifier": classifier, "features": ENRICHED_FEATURES,
        "baseline_duration": float(events.loc[regression, "duration_hours"].median()),
        "baseline_probability": float(target.mean()), "config": asdict(config),
        "model_variant": "enriched", "decision_delay_minutes": 0,
        "train_regression_events": int(regression.sum()),
        "train_classification_events": int(classification.sum()),
        "python_version": sys.version.split()[0], "sklearn_version": version("scikit-learn"),
    }
