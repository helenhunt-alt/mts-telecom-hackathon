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


def stable_rows(frame):
    """Фиксировать порядок ID независимо от порядка строк и кодов категорий."""
    if not frame.index.is_unique:
        raise ValueError("Повторный ID")
    return frame.sort_index(key=lambda idx: idx.astype(object))


PARTS = ["night", "morning", "daytime", "evening"]

key = "device_id"


def time_profile(rows, days, width, names):
    slots = rows[[key, "day", "hour"]].copy()
    slots["hour"] = slots.hour // width
    counts = (
        slots.drop_duplicates()
        .groupby([key, "hour"], observed=True)
        .size()
        .unstack(fill_value=0)
    )
    counts = counts.reindex(
        index=days.index, columns=range(len(names)), fill_value=0
    )
    counts.columns = names
    return counts.div(days, axis=0)


def features(rows):
    """Одна строка на ID. Учитываются все старты, включая одновременные."""
    if rows.empty or rows[[key, "start_time"]].isna().any().any():
        raise ValueError("Пустая история или пропуски ключа/времени")
    rows = rows[[key, "station_id", "start_time"]].copy()
    rows["day"] = rows.start_time.dt.normalize()
    rows["hour"] = rows.start_time.dt.hour.astype("int8")
    by_device = rows.groupby(key, observed=True)
    stats = by_device.agg(
        days=("day", "nunique"),
        starts=("day", "size"),
        geo_rows=("station_id", "count"),
    )
    stats["missing_share"] = 1 - stats.geo_rows / stats.starts
    stats["starts_per_day"] = stats.starts / stats.days
    points = rows[[key, "day", "station_id"]].dropna().drop_duplicates()
    daily = points.groupby([key, "day"], observed=True).size()
    freq = points.groupby([key, "station_id"], observed=True).size()
    stats["geo_days"] = (
        daily.groupby(level=0, observed=True)
        .size()
        .reindex(stats.index, fill_value=0)
    )
    stats["main_share"] = (
        freq.groupby(level=0, observed=True).max() / stats.geo_days
    )
    stats["multi_share"] = daily.gt(1).groupby(level=0, observed=True).mean()
    stats["sites_per_day"] = daily.groupby(level=0, observed=True).mean()
    stats["log_sites"] = np.log1p(stats.sites_per_day)
    return stable_rows(
        stats.join(time_profile(rows, stats.days, 1, HOURS)).join(
            time_profile(rows, stats.days, 6, PARTS)
        )
    )


def fit_profiles(frame, stop, minimum=10, seed=42, n_init=15):
    if minimum < 1:
        raise ValueError("Минимум один день с координатами")
    train = stable_rows(frame.loc[frame.geo_days >= minimum])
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


def reconstruct(frame, reference, minimum=10):
    """Обучить на историческом срезе и проверить идентичность меток по ключу."""
    if (
        not reference.index.is_unique
        or not frame.index.is_unique
        or not frame.index.difference(reference.index).empty
        or len(frame) != len(reference)
    ):
        raise ValueError("Наборы ID не совпадают")
    if reference.history_end_exclusive.nunique(dropna=False) != 1:
        raise ValueError("Разные границы обучения")
    bundle = fit_profiles(
        frame, reference.history_end_exclusive.iloc[0], minimum
    )
    predicted = assign_profiles(bundle, frame)
    for field in ["profile", "spatial_profile", "segment"]:
        if (
            not predicted[field]
            .eq(reference[field].reindex(frame.index))
            .all()
        ):
            raise ValueError("Не совпадают исторические метки: " + field)
    return bundle


def classified(model, frame, minimum=10):
    result = assign_profiles(model, frame, minimum)
    return result.loc[
        result.geo_days >= minimum, ["profile", "spatial_profile", "segment"]
    ]


def margin_table(bundle, frame):
    result = assign_profiles(bundle, frame)
    margins = result[["profile_margin", "spatial_profile_margin"]].copy()
    margins.columns = ["profile", "spatial_profile"]
    margins["segment"] = margins.rank(pct=True).min(axis=1)
    return margins


def normalized(frame):
    values = frame[HOURS].to_numpy()
    return values / values.sum(axis=1, keepdims=True)


def alternatives(sample, bundle):
    """Фиксированные исторические представления для исследований C и D."""
    sample = stable_rows(sample)
    hscale, hmodel = bundle["models"]["profile"][1:3]
    sscale, smodel = bundle["models"]["spatial_profile"][1:3]
    shape_scale = StandardScaler().fit(normalized(sample))

    def transform(frame):
        h = hscale.transform(frame[HOURS]) / np.sqrt(len(HOURS))
        spatial = sscale.transform(frame[SPACE]) / np.sqrt(len(SPACE))
        shape = normalized(frame)
        return {
            "Один признак": frame[HOURS].sum(axis=1).to_numpy()[:, None],
            "24 часа": h,
            "Форма": shape,
            "Станции": spatial,
            "Форма + станции": np.column_stack(
                [shape_scale.transform(shape) / np.sqrt(len(HOURS)), spatial]
            ),
            "24 часа + станции": np.column_stack([h, spatial]),
        }

    fitted = {}
    original = {"24 часа": hmodel, "Станции": smodel}
    with threadpool_limits(limits=1):
        for name, values in transform(sample).items():
            fitted[name] = (
                original[name]
                if name in original
                else KMeans(
                    n_clusters=2, n_init=15, random_state=bundle["seed"]
                ).fit(values)
            )
    groups = pd.DataFrame(
        {name: km.labels_ for name, km in fitted.items()}, index=sample.index
    )
    return groups, fitted, transform
