"""Формирование суточной карточки и эпизодов повышенной активности."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .hourly import (
    AGE_STEP,
    HOURS_PER_DAY,
    N_AGE_GROUPS,
    SECONDS_PER_HOUR,
    HourlyEventData,
    calendar_profile,
)

HOURS = HOURS_PER_DAY
SECONDS = SECONDS_PER_HOUR
N_GROUPS = N_AGE_GROUPS
HOUR = pd.Timedelta(hours=1)
RANGE_DAYS = 60
FIXED_PROFILE_NAME = "historical_day_type_hour_shrink_30d"


def nearby_stations(
    station_id: int,
    station_ids: np.ndarray,
    coordinates: pd.DataFrame,
    *,
    n_peers: int = 5,
    radius_km: float = 2.0,
) -> np.ndarray:
    """Выбирает до пяти ближайших других станций в пределах двух километров."""
    geo = coordinates[["latitude", "longitude"]]
    if not geo.index.is_unique:
        raise ValueError("Координаты станций не уникальны.")
    lat, lon = np.radians(geo.loc[station_ids].to_numpy(dtype=float)).T
    positions = np.flatnonzero(station_ids == station_id)
    if len(positions) != 1:
        raise ValueError("Неизвестная или повторяющаяся станция.")
    pos = positions[0]
    distance = (
        2
        * 6371.0088
        * np.arcsin(
            np.sqrt(
                np.clip(
                    np.sin((lat - lat[pos]) / 2) ** 2
                    + np.cos(lat)
                    * np.cos(lat[pos])
                    * np.sin((lon - lon[pos]) / 2) ** 2,
                    0,
                    1,
                )
            )
        )
    )
    distance[pos] = np.inf
    nearest = np.argsort(distance, kind="stable")[:n_peers]
    return nearest[distance[nearest] <= radius_km]


def station_report(
    station_id: int,
    date: str | pd.Timestamp,
    *,
    data: HourlyEventData,
    days: pd.DatetimeIndex,
    data_path: Path,
    monthly_predictions: pd.DataFrame,
    coordinates: pd.DataFrame,
    primary_baseline: str,
    selected_monthly: str,
    hourly_forecast: np.ndarray | None = None,
    window_days: int = 30,
    alpha: float = 20,
    n_peers: int = 5,
    gap: pd.Timestamp = pd.Timestamp("2014-10-12"),
) -> pd.DataFrame:
    """Собирает почасовой отчёт по известной станции за сутки с августа по ноябрь."""
    date = pd.Timestamp(date).normalize()
    ids, known_from, load, _, states, _, n_starts, n_ends = data
    end_of_data = days[-1] + pd.Timedelta(days=1)
    weekend = (days.dayofweek >= 5).astype(int)
    first_report_day = days[0] + pd.DateOffset(months=2)
    if not first_report_day <= date < end_of_data:
        raise ValueError("Выберите дату с 01.08.2014 по 30.11.2014.")
    if station_id not in ids:
        raise ValueError("Неизвестная станция.")
    day = days.get_loc(date)
    left = days.get_loc(date.replace(day=1))
    if left < max(window_days, RANGE_DAYS):
        raise ValueError("Недостаточно исторических дней для отчёта.")
    pos = np.flatnonzero(ids == station_id)[0]
    nearest = nearby_stations(
        station_id, ids, coordinates, n_peers=n_peers
    )
    selected = np.r_[pos, nearest]
    historical = load[selected, left - window_days : left].copy()
    positions = np.arange(
        (left - window_days) * HOURS, left * HOURS
    ).reshape(window_days, HOURS)
    historical[positions[None, :, :] < known_from[selected, None, None]] = (
        np.nan
    )
    reference = calendar_profile(
        historical, weekend[left - window_days : left], alpha
    )[:, weekend[day]]
    context = (
        reference[1:].mean(axis=0) if len(nearest) else np.full(HOURS, np.nan)
    )
    history = load[[pos], left - RANGE_DAYS : left].copy()
    first_hour = np.arange(left - RANGE_DAYS, left) * HOURS
    history[first_hour[None, :] < known_from[[pos], None]] = np.nan
    history = np.rint(history * SECONDS) / SECONDS
    valid = np.isfinite(history[0]).sum(axis=0)
    low = np.full(HOURS, np.nan)
    high = np.full(HOURS, np.nan)
    available = valid > 0
    if available.any():
        low[available], high[available] = np.nanquantile(
            history[:, :, available], [0.1, 0.9], axis=1, method="inverted_cdf"
        )[:, 0]
    active = (history[0] > 0).sum(axis=0)
    month = days[left]
    saved = monthly_predictions.loc[
        monthly_predictions["station_id"].eq(station_id)
        & monthly_predictions["interval_start"].ge(date)
        & monthly_predictions["interval_start"].lt(date + pd.Timedelta(days=1))
    ].sort_values("interval_start")
    expected = pd.date_range(date, periods=HOURS, freq="h")
    np.testing.assert_array_equal(saved.interval_start, expected)
    assert saved.history_cutoff.eq(month).all()
    baseline = saved.baseline.to_numpy()
    if primary_baseline == FIXED_PROFILE_NAME:
        np.testing.assert_allclose(
            baseline, reference[0], atol=2e-6, rtol=2e-6
        )
    main = saved.selected.to_numpy()
    candidate = saved.candidate.to_numpy()
    np.testing.assert_array_equal(
        main,
        baseline if selected_monthly == primary_baseline else candidate,
    )
    forecasts = np.full(HOURS, np.nan)
    if hourly_forecast is not None:
        forecasts = np.asarray(hourly_forecast)
        if forecasts.shape != (HOURS,):
            raise ValueError("Нужен прогноз на каждый из 24 часов.")
    stop = date + pd.Timedelta(days=1)
    events = pd.read_parquet(
        data_path,
        columns=["device_id", "start_time", "end_time"],
        filters=[
            ("station_id", "=", int(station_id)),
            ("start_time", "<", stop),
            ("end_time", ">=", date),
        ],
    )
    starts, ends = events["start_time"], events["end_time"]
    rows = []
    for h in range(HOURS):
        t = date + pd.Timedelta(hours=h)
        end = t + pd.Timedelta(hours=1)
        opened = (starts < t) & (ends >= t)
        ages = (t - starts[opened]).dt.total_seconds().to_numpy(dtype=int)
        groups = np.minimum((ages - 1) // AGE_STEP, N_GROUPS - 1)
        np.testing.assert_array_equal(
            np.bincount(groups, minlength=N_GROUPS), states[pos, day, h]
        )
        entering, leaving = starts.clip(lower=t), ends.clip(upper=end)
        mask = leaving > entering
        seconds = (leaving[mask] - entering[mask]).dt.total_seconds().sum()
        changes = pd.concat(
            [entering[mask].value_counts(), -leaving[mask].value_counts()]
        )
        levels = changes.groupby(level=0).sum().sort_index().cumsum()
        fact = round(load[pos, day, h] * SECONDS) / SECONDS
        np.testing.assert_allclose(seconds / SECONDS, fact)
        finished = (ends >= t) & (ends < end) & (ends > starts)
        duration = (ends[finished] - starts[finished]).dt.total_seconds()
        flags = []
        if valid[h] < RANGE_DAYS:
            flags.append("Неполная история")
        if date == gap:
            flags.append("Разрыв регистрации")
        if t == end_of_data - pd.Timedelta(hours=1):
            flags.append("Правая граница данных")
        if days[left - RANGE_DAYS] <= gap < days[left]:
            flags.append("Разрыв в истории")
        if gap + pd.Timedelta(days=1) <= t < gap + pd.Timedelta(days=2):
            flags.append("Затронуты лаги")
        if t.normalize() == gap + pd.Timedelta(days=7):
            flags.append("Разрыв 7 дней назад")
        if low[h] == high[h]:
            flags.append("Постоянный диапазон")
        rows.append(
            {
                "Станция": station_id,
                "Начало часа": t,
                "Ориентир": baseline[h],
                "Профиль за 30 дней": reference[0, h],
                "Основная оценка": main[h],
                "ML на месяц": candidate[h],
                "Факт − основная оценка": fact - main[h],
                "P10": low[h],
                "P90": high[h],
                "Открыто перед часом": int(opened.sum()),
                "Прогноз на час": forecasts[h],
                "Факт": fact,
                "Пик": int(levels.max()) if not levels.empty else 0,
                "Сессия-секунды": int(seconds),
                "Устройств": events.loc[mask, "device_id"].nunique(),
                "Начал": n_starts[pos, day, h],
                "Окончаний": n_ends[pos, day, h],
                "Медиана длительности завершённых, мин": duration.median() / 60
                if len(duration)
                else np.nan,
                "Факт − ориентир": fact - baseline[h],
                "Выше P90": pd.NA
                if date == gap
                or t == end_of_data - pd.Timedelta(hours=1)
                or valid[h] == 0
                else fact > high[h],
                "Часов в истории": valid[h],
                "Положительных часов": active[h],
                "Соседей": len(nearest),
                "Профиль соседей за 30 дней": context[h],
                "Оговорки": ", ".join(flags) if flags else "—",
            }
        )
    result = pd.DataFrame(rows).set_index("Начало часа")
    exceeds = result["Выше P90"].astype("boolean").fillna(False).astype(int)
    streak = exceeds.groupby(exceeds.eq(0).cumsum()).cumsum().astype("Int64")
    result["Часов подряд за день"] = streak.where(result["Выше P90"].notna())
    assert (result["Факт"] <= result["Пик"] + 1e-10).all()
    return result


def plot_station_day(
    frame: pd.DataFrame,
    output_path: Path,
    *,
    baseline_title: str,
    selected_is_baseline: bool,
    hourly_method: str | None = None,
    focus: pd.Timestamp | None = None,
) -> None:
    """Сопоставляет наблюдаемую активность с оценками на двух горизонтах."""
    hours = np.arange(HOURS)
    panels = 2 if hourly_method is not None else 1
    fig, axes = plt.subplots(
        panels,
        1,
        figsize=(11, 3.4 * panels + 0.6),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    fig.suptitle(
        f"Станция {int(frame['Станция'].iloc[0])} · {frame.index[0]:%d.%m.%Y}"
    )
    highlight = focus is not None and focus in frame.index
    first = axes[0, 0]
    first.fill_between(
        hours,
        frame["P10"].to_numpy(),
        frame["P90"].to_numpy(),
        color="#dbe7f6",
        step="mid",
        label="P10–P90 за 60 дней",
    )
    first.plot(
        hours,
        frame["Ориентир"],
        "--",
        color="#35629b",
        label="Ориентир на месяц",
    )
    if not selected_is_baseline:
        first.plot(
            hours,
            frame["Основная оценка"],
            "-.",
            color="#cb652d",
            label="Выбранная модель",
        )
    first.set_title(
        f"Месячный ориентир · {baseline_title}",
        fontsize=10,
    )
    if hourly_method is not None:
        second = axes[1, 0]
        second.plot(
            hours,
            frame["Прогноз на час"],
            "-.",
            color="#cb652d",
            label="Прогноз на час",
        )
        second.set_title(f"Перед началом часа · {hourly_method}", fontsize=10)
    for ax in axes[:, 0]:
        ax.plot(
            hours,
            frame["Факт"],
            color="#132c45",
            marker="o",
            markersize=4,
            label="Факт",
        )
        if highlight:
            ax.axvspan(
                focus.hour - 0.5,
                focus.hour + 0.5,
                color="#f0bd55",
                alpha=0.25,
                zorder=0,
            )
        ax.set_ylabel("Среднее число сессий")
        ax.set_xticks(hours)
        ax.grid(axis="y", alpha=0.2)
        ax.legend(loc="upper center", ncols=4, frameon=False, fontsize=9)
    first.set_ylim(0, first.get_ylim()[1] * 1.24)
    axes[-1, 0].set_xlabel("Начало часа")
    warnings = sorted(
        {
            flag
            for text in frame["Оговорки"]
            for flag in text.split(", ")
            if flag != "—"
        }
    )
    notes = []
    if highlight:
        sample = frame.loc[focus]
        notes.append(
            f"{focus:%H:%M}–{focus + HOUR:%H:%M} · открыто перед часом {int(sample['Открыто перед часом'])} · "
            f"начал {int(sample['Начал'])} · пик {int(sample['Пик'])} · L = {sample['Факт']:.3f}"
        )
    if warnings:
        notes.append("Ограничения · " + ", ".join(warnings))
    if notes:
        fig.supxlabel("\n".join(notes), fontsize=9, color="#37475d")
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def daily_episodes(frame: pd.DataFrame) -> pd.DataFrame:
    """Выделяет непрерывные серии превышений P90 в пределах выбранных суток."""
    streak = frame["Часов подряд за день"].fillna(0).astype(int)
    last = streak.gt(0) & streak.shift(-1, fill_value=0).eq(0)
    rows = []
    for end_hour, length in streak[last].items():
        stop = end_hour + HOUR
        start = stop - int(length) * HOUR
        episode = frame.loc[start:end_hour]
        assert len(episode) == length and episode["Выше P90"].all()
        rows.append(
            {
                "Начало": start,
                "Конец": stop,
                "Часов": int(length),
                "Максимум L": episode["Факт"].max(),
                "Макс. превышение P90": (
                    episode["Факт"] - episode["P90"]
                ).max(),
            }
        )
    episodes = pd.DataFrame(
        rows,
        columns=[
            "Начало",
            "Конец",
            "Часов",
            "Максимум L",
            "Макс. превышение P90",
        ],
    )
    assert episodes["Часов"].sum() == frame["Выше P90"].sum()
    return episodes
