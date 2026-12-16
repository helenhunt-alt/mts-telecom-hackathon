"""Помесячные признаки задачи 03. Запуск из корня: python tasks/03_device_clustering/src/device_snapshots.py."""

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

if __package__:
    from . import device_segmentation as ds
else:
    import device_segmentation as ds

ROOT = Path(__file__).resolve().parents[3]
FIELDS = ["device_id", "start_time", "station_id"]
KEY = ["device_id", "d03_as_of"]
GROUPS = ["profile", "spatial_profile", "segment"]


def first_day(value):
    t = pd.Timestamp(value)
    if pd.isna(t) or t.tz is not None or t.day != 1 or t != t.normalize():
        raise ValueError("Нужно начало месяца без часового пояса")
    return t


def snapshot(rows, as_of, start="2014-06-01", minimum=10):
    """Только старты на полуинтервале [start, as_of)."""
    start, cut = first_day(start), first_day(as_of)
    if cut <= start or minimum < 1:
        raise ValueError("Проверьте границы и минимум дней")
    past = rows.loc[(rows.start_time >= start) & (rows.start_time < cut), FIELDS].copy()
    if past.empty:
        raise ValueError(f"Нет истории до {cut.date()}")
    past["device_id"] = past.device_id.astype("category").cat.remove_unused_categories()
    f = ds.features(past)
    f["hours_per_day"] = f[ds.HOURS].sum(axis=1)
    last = past.groupby("device_id", observed=True).start_time.max()
    f["days_since_last_start"] = (cut - last.dt.normalize()).dt.days
    ok = f.geo_days >= minimum
    f["status"] = np.where(ok, "no_model", "short_history")
    for col in GROUPS:
        f[col] = ds.UNKNOWN
    for col in ("profile_margin", "spatial_profile_margin"):
        f[col] = np.nan
    # Для маленьких срезов сохраняем числовые признаки даже без двух разных профилей.
    if ok.sum() >= 2 and all(
        len(f.loc[ok, cols].drop_duplicates()) >= 2 for cols in ds.BLOCKS.values()
    ):
        with threadpool_limits(limits=1):
            model = ds.fit_profiles(f, cut, minimum=minimum)
            assigned = ds.assign_profiles(model, f)
        for col in GROUPS + ["profile_margin", "spatial_profile_margin"]:
            f[col] = assigned[col]
        f.loc[ok, "status"] = "assigned"
    f = f.add_prefix("d03_").reset_index()
    f["device_id"] = f.device_id.astype(object)
    f.insert(1, "d03_as_of", cut)
    return f


def build(source, start="2014-06-01", last="2014-11-01"):
    start, last = first_day(start), first_day(last)
    if last <= start:
        raise ValueError("Нет полных месяцев истории")
    rows = pd.read_parquet(
        source,
        columns=FIELDS,
        filters=[("start_time", ">=", start), ("start_time", "<", last)],
    )
    parts = []
    for cut in pd.date_range(start + pd.offsets.MonthBegin(1), last, freq="MS"):
        table = snapshot(rows, cut, start)
        print(
            cut.date(),
            len(table),
            table.d03_status.value_counts().to_dict(),
            flush=True,
        )
        parts.append(table)
    return pd.concat(parts, ignore_index=True)


def attach(events, table, when, columns=None):
    """Присоединить срез месяца решения, сохранить порядок, индекс и число строк."""
    if not events.columns.is_unique or not table.columns.is_unique:
        raise ValueError("Повторные имена столбцов")
    if any(str(c).startswith("d03_") for c in events.columns):
        raise ValueError("Префикс d03_ уже занят")
    if table[KEY].isna().any().any() or table.duplicated(KEY).any():
        raise ValueError("Нужен уникальный непустой ключ устройства и месяца")
    if not table.d03_as_of.eq(table.d03_as_of.dt.to_period("M").dt.start_time).all():
        raise ValueError("Граница должна быть началом месяца")
    times = pd.to_datetime(events[when], errors="raise")
    if times.isna().any() or times.dt.tz is not None:
        raise ValueError("Нужны полные локальные метки времени без часового пояса")
    cols = (
        list(table.columns)
        if columns is None
        else list(dict.fromkeys(KEY + ["d03_status"] + list(columns)))
    )
    left = events.assign(d03_as_of=times.dt.to_period("M").dt.start_time)
    out = left.merge(
        table[cols], on=KEY, how="left", sort=False, validate="many_to_one"
    )
    out.index = events.index
    absent = out.d03_status.isna()
    out.loc[absent, "d03_status"] = np.where(
        out.loc[absent, "d03_as_of"].isin(table.d03_as_of), "new_device", "no_snapshot"
    )
    return out


if __name__ == "__main__":
    data = ROOT / "data/processed"
    output = data / "device_clustering/device_monthly.parquet"
    output.parent.mkdir(exist_ok=True, parents=True)
    table = build(data / "sessions.parquet")
    tmp = output.with_suffix(".tmp.parquet")
    table.to_parquet(tmp, index=False)
    tmp.replace(output)
