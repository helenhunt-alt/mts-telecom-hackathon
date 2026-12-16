"""Иллюстрации для исследования зарегистрированной активности."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK = "#20354D"
BLUE = "#2667A3"
TEAL = "#11847D"
ORANGE = "#BD501B"
MUTED = "#778798"
DAYS = ("Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс")


def plot_session_example(
    sessions: pd.DataFrame,
    boundaries: pd.DatetimeIndex,
    activity: pd.DataFrame,
) -> None:
    """Сопоставляет интервалы сессий с числом одновременных подключений."""
    start, end = boundaries[1:3]
    starts, ends = sessions["start_time"], sessions["end_time"]
    times = pd.DatetimeIndex(sorted(set(starts) | set(ends) | set(boundaries)))
    counts = np.array([((starts <= t) & (t < ends)).sum() for t in times])
    hours = (times[1:] - times[:-1]).total_seconds().to_numpy() / 3600
    selected = (times[:-1] >= start) & (times[:-1] < end)
    mean = activity.at[start, "mean_active_sessions"]
    np.testing.assert_allclose(
        np.dot(hours[selected], counts[:-1][selected]), mean
    )

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(10, 4.7), sharex=True, layout="constrained"
    )
    for ax in (top, bottom):
        ax.axvspan(start, end, color="#FBE8D8", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.2)
    for row, (left, right) in enumerate(zip(starts, ends, strict=True), 1):
        if left == right:
            top.scatter(left, row, marker="x", color=ORANGE, s=60)
            top.annotate(
                "нулевая длительность",
                (left, row),
                (10, -3),
                textcoords="offset points",
                color=ORANGE,
            )
        else:
            top.plot(
                [left, right],
                [row, row],
                color=BLUE,
                lw=6,
                solid_capstyle="butt",
            )
    top.set_yticks(range(1, len(sessions) + 1))
    top.set_ylim(len(sessions) + 0.6, 0.4)
    top.set_ylabel("Сессия")
    top.set_title("Какие сессии внесли вклад в выделенный час?", loc="left")
    bottom.step(times, counts, where="post", lw=2, color=INK)
    bottom.fill_between(times, counts, step="post", color=BLUE, alpha=0.13)
    bottom.plot(
        [start, end],
        [mean, mean],
        "--",
        color=ORANGE,
        lw=2,
        label=f"Среднее за час  {mean:.2f}",
    )
    bottom.set_yticks(range(int(counts.max()) + 1))
    bottom.set_ylim(0, counts.max() + 0.6)
    bottom.set_ylabel("Активных сессий")
    bottom.xaxis.set_major_locator(mdates.MinuteLocator(byminute=[0, 30]))
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    bottom.legend(loc="upper right", frameon=False)
    plt.show()


def plot_peak_excess(excess: pd.Series) -> None:
    """Показывает, как часто пик превышает минимально возможный при данном L."""
    shares = (
        excess.clip(upper=3)
        .value_counts(normalize=True)
        .reindex(range(4), fill_value=0)
        * 100
    )
    fig, ax = plt.subplots(figsize=(8, 2.8), layout="constrained")
    bars = ax.barh(
        ["0", "1", "2", "3 и более"],
        shares,
        color=[MUTED, TEAL, TEAL, TEAL],
        height=0.65,
    )
    ax.bar_label(bars, labels=[f"{v:.2f} %" for v in shares], padding=5)
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.set_ylabel("Пик минус ⌈L⌉, сессий")
    ax.set_xlabel("Доля наблюдений с L > 0, %")
    ax.set_title(
        f"Превышение минимального пика  ·  {len(excess):,} станция-часов",
        loc="left",
    )
    ax.spines[["top", "right"]].set_visible(False)
    plt.show()


def plot_week_profile(profile: np.ndarray, n_weeks: int) -> None:
    """Отображает среднюю активность по полным неделям наблюдений станций."""
    fig, ax = plt.subplots(figsize=(10.5, 3.6), layout="constrained")
    image = ax.imshow(profile, cmap="viridis", vmin=0, aspect="auto")
    ax.set_yticks(range(7), DAYS)
    ax.set_xticks(range(24))
    ax.set_xlabel("Час начала интервала")
    ax.axhline(4.5, color="white", lw=1.5)
    ax.set_title(
        f"Средняя активность по дням недели и часам  ·  {n_weeks:,} станция-недель",
        loc="left",
    )
    fig.colorbar(image, ax=ax, label="Сессий на станцию")
    plt.show()


def plot_station_profiles(profiles: pd.DataFrame) -> None:
    """Сравнивает разброс нормированных часовых профилей между станциями."""
    quantiles = profiles.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).to_numpy()
    hours = np.arange(profiles.shape[1])
    fig, ax = plt.subplots(figsize=(9, 3.5), layout="constrained")
    for low, high, label, opacity in [
        (0, 4, "P10–P90", 0.14),
        (1, 3, "P25–P75", 0.26),
    ]:
        ax.fill_between(
            hours,
            quantiles[low],
            quantiles[high],
            label=label,
            color=BLUE,
            alpha=opacity,
        )
    ax.plot(hours, quantiles[2], lw=2, color=INK, label="Медиана")
    ax.axhline(1, ls="--", color=ORANGE, label="Среднее за сутки")
    ax.set_xticks(hours)
    ax.set_xlabel("Час начала интервала")
    ax.set_ylabel("Отношение к среднему")
    ax.set_title(f"Суточные профили  ·  {len(profiles):,} станций", loc="left")
    ax.legend(
        ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22)
    )
    ax.spines[["top", "right"]].set_visible(False)
    plt.show()


def plot_october_sundays(
    starts: pd.Series,
    days: pd.DatetimeIndex,
    gap_day: pd.Timestamp,
) -> None:
    """Сравнивает почасовую регистрацию стартов по воскресеньям октября."""
    fig, ax = plt.subplots(figsize=(9, 3.4), layout="constrained")
    labelled = False
    for day in days:
        counts = starts.loc[starts.index.normalize() == day]
        gap = day == gap_day
        label = None
        if gap:
            label = day.strftime("%d.%m")
        elif not labelled:
            label = "Остальные воскресенья"
            labelled = True
        ax.plot(
            counts.index.hour,
            counts,
            label=label,
            ls="-" if gap else "--",
            lw=2.4 if gap else 1.3,
            color=ORANGE if gap else BLUE,
            alpha=1 if gap else 0.55,
            marker="o" if gap else None,
            markersize=3,
            zorder=3 if gap else 2,
        )
    ax.set_xticks(range(24))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Час начала интервала")
    ax.set_ylabel("Начал сессий за час")
    ax.set_title(
        "Регистрация сессий по всей сети в воскресенья октября 2014 года",
        loc="left",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22)
    )
    plt.show()
