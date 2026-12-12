"""Обучение двух группировок и назначение сегментов на срезе истории."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

HOURS = [f"h{i:02}" for i in range(24)]
SPACE = ["main_share", "multi_share", "log_sites"]
BLOCKS = {"profile": HOURS, "spatial_profile": SPACE}
LABELS = {
    "profile": ["Меньше часов", "Больше часов"],
    "spatial_profile": ["Меньше точек", "Больше точек"],
}
UNKNOWN = "Без группы"


def load_rows(source, start, stop):
    """Правая граница исключена. Учитываются все старты, в том числе параллельные."""
    start, stop = pd.Timestamp(start), pd.Timestamp(stop)
    if start >= stop:
        raise ValueError("Пустой период")
    df = pd.read_parquet(
        source,
        columns=[
            "device_id",
            "start_time",
            "station_id",
            "is_zero_duration",
            "active_sessions_at_start",
            "duration_seconds",
        ],
        filters=[("start_time", ">=", start), ("start_time", "<", stop)],
    )
    if df.empty:
        raise ValueError("Нет данных за указанный период")
    df["device_id"] = df.device_id.astype("category")
    return df


def features(rows):
    if rows[["device_id", "start_time"]].isna().any().any():
        raise ValueError("Пропуски ключа или времени")
    key = "device_id"
    rows = rows[[key, "station_id", "start_time"]].copy()
    rows["day"] = rows.start_time.dt.normalize()
    rows["hour"] = rows.start_time.dt.hour
    f = rows.groupby(key, observed=True).agg(
        days=("day", "nunique"), starts=("hour", "size")
    )
    counts = (
        rows.drop_duplicates([key, "day", "hour"])
        .groupby([key, "hour"], observed=True)
        .size()
        .unstack(fill_value=0)
    )
    h = counts.reindex(columns=range(24), fill_value=0).div(f.days, axis=0)
    h.columns = HOURS
    pairs = rows.dropna(subset=["station_id"]).drop_duplicates(
        [key, "day", "station_id"]
    )
    daily = pairs.groupby([key, "day"], observed=True).size()
    f["geo_days"] = (
        daily.groupby(level=0, observed=True)
        .size()
        .reindex(f.index, fill_value=0)
    )
    f["main_share"] = (
        pairs.groupby([key, "station_id"], observed=True)
        .size()
        .groupby(level=0, observed=True)
        .max()
        / f.geo_days
    )
    f["multi_share"] = daily.gt(1).groupby(level=0, observed=True).mean()
    f["log_sites"] = np.log1p(daily.groupby(level=0, observed=True).mean())
    return f.join(h)


def fit_profiles(frame, stop, minimum=10, seed=42, n_init=15):
    train = frame.loc[frame.geo_days >= minimum]
    if len(train) < 2:
        raise ValueError("Недостаточно устройств")
    bundle = dict(
        end_exclusive=pd.Timestamp(stop),
        minimum=minimum,
        seed=seed,
        sklearn=sklearn.__version__,
        models={},
    )
    with threadpool_limits(limits=1):
        for field, cols in BLOCKS.items():
            scaler = StandardScaler().fit(train[cols])
            z = scaler.transform(train[cols]) / np.sqrt(len(cols))
            if np.unique(z, axis=0).shape[0] < 2:
                raise ValueError("Недостаточно разных профилей")
            model = KMeans(n_clusters=2, n_init=n_init, random_state=seed).fit(
                z
            )
            score = (
                train[HOURS].sum(axis=1)
                if field == "profile"
                else np.expm1(train.log_sites)
            )
            groups = (
                score.groupby(model.labels_)
                .agg("mean" if field == "profile" else "median")
                .sort_values()
                .index
            )
            names = dict(zip(groups, LABELS[field]))
            bundle["models"][field] = (cols, scaler, model, names)
    return bundle


def assign_profiles(model, frame, minimum=None):
    if not frame.index.is_unique:
        raise ValueError("Повторный ID")
    cutoff = model["minimum"] if minimum is None else minimum
    if cutoff < 1:
        raise ValueError("Порог должен быть положительным")
    ok = frame.geo_days >= cutoff
    output = frame[["days", "geo_days"]].copy()
    output["provisional"] = ok & (frame.geo_days < model["minimum"])
    for field, (cols, scaler, km, names) in model["models"].items():
        output[field] = UNKNOWN
        output[field + "_margin"] = np.nan
        if ok.any():
            z = scaler.transform(frame.loc[ok, cols]) / np.sqrt(len(cols))
            d = km.transform(z)
            output.loc[ok, field] = [names[k] for k in km.predict(z)]
            output.loc[ok, field + "_margin"] = abs(
                d[:, 0] ** 2 - d[:, 1] ** 2
            ) / (
                2
                * np.linalg.norm(
                    km.cluster_centers_[0] - km.cluster_centers_[1]
                )
            )
    output["segment"] = np.where(
        ok, output.profile + " · " + output.spatial_profile, UNKNOWN
    )
    return output


def predict_device_segment(model, rows, as_of, minimum=None):
    """Классифицирует устройства по переданной истории до as_of (исключая границу)."""
    if pd.Timestamp(as_of) < model["end_exclusive"]:
        raise ValueError("Модель обучена на более позднем периоде")
    prefix = rows.loc[rows.start_time < pd.Timestamp(as_of)]
    if prefix.empty:
        raise ValueError("Нет доступных стартов")
    return assign_profiles(model, features(prefix), minimum)


def save_model(model, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    joblib.dump(model, tmp)
    tmp.replace(path)


def load_model(path):
    """Загружать только доверенные файлы собственного обучения."""
    model = joblib.load(path)
    if model["sklearn"] != sklearn.__version__:
        raise ValueError("Версия scikit-learn отличается")
    return model
