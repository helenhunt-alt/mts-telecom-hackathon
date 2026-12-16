"""Расчёт почасовой активности и признаков оперативного прогноза."""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

HOURS_PER_DAY = 24
SECONDS_PER_HOUR = 3600
AGE_STEP = 15 * 60
AGE_LIMIT = 3 * SECONDS_PER_HOUR
N_AGE_GROUPS = AGE_LIMIT // AGE_STEP + 1
LONG_SESSION_START = 2 * SECONDS_PER_HOUR
HOURLY_REFERENCE = "Взвешенная сумма"
HOURLY_FEATURE_NAMES = (
    "profile",
    "lag_1",
    "active",
    "new_profile",
    "expected_carry",
    "hour",
    "weekday",
    "starts_lag_1",
    "ends_lag_1",
    "lag_24",
    "mean_24",
    "age_2_to_3h",
    "new_lag_1",
    "lag_2",
    "lag_168",
    *(f"age_bin_{i:02}" for i in range(N_AGE_GROUPS)),
)


class HourlyEventData(NamedTuple):
    """Почасовые матрицы в едином порядке станций и времени."""

    station_ids: np.ndarray
    first_known_hour: np.ndarray
    load: np.ndarray
    incoming: np.ndarray
    states: np.ndarray
    carry_by_day: np.ndarray
    n_starts: np.ndarray
    n_ends: np.ndarray


def prepare_hourly_events(
    path: Path,
    days: pd.DatetimeIndex,
    until: pd.Timestamp,
) -> HourlyEventData:
    """Рассчитывает почасовой факт и состояния непосредственно перед часом."""
    start = days[0]
    end = days[-1] + pd.Timedelta(days=1)
    if not start < until <= end:
        raise ValueError("Граница расчёта выходит за временную шкалу.")
    if until != until.floor("h"):
        raise ValueError("Граница расчёта должна совпадать с началом часа.")
    n_hours = len(days) * HOURS_PER_DAY
    events = pd.read_parquet(
        path,
        columns=["station_id", "start_time", "end_time"],
        filters=[("start_time", "<", until)],
    ).dropna(subset=["station_id"])
    events["end_time"] = events["end_time"].clip(upper=until)
    station_ids, station = np.unique(
        events["station_id"].to_numpy(dtype=int), return_inverse=True
    )
    first = events.groupby("station_id", sort=True)["start_time"].min()
    first_hour = (first - start) // pd.Timedelta(hours=1) + 1
    n_stations = len(station_ids)
    shape = n_stations, len(days), HOURS_PER_DAY
    starts = (
        (events["start_time"] - start).dt.total_seconds().to_numpy(np.int64)
    )
    ends = (events["end_time"] - start).dt.total_seconds().to_numpy(np.int64)
    assert (ends >= starts).all()
    del events

    def event_counts(times: np.ndarray) -> np.ndarray:
        """Считает события внутри полуоткрытого периода."""
        valid = (times >= 0) & (times < n_hours * SECONDS_PER_HOUR)
        keys = station[valid] * n_hours + times[valid] // SECONDS_PER_HOUR
        return np.bincount(keys, minlength=n_stations * n_hours).reshape(shape)

    n_starts = event_counts(starts)
    n_ends = event_counts(ends)

    # Активность от начала сессии до первой часовой границы.
    first_bin = starts // SECONDS_PER_HOUR
    first_part = np.minimum(
        ends, (first_bin + 1) * SECONDS_PER_HOUR
    ) - starts
    in_period = first_bin >= 0
    size = n_stations * n_hours
    incoming = (
        np.bincount(
            station[in_period] * n_hours + first_bin[in_period],
            weights=first_part[in_period],
            minlength=size,
        ).reshape(shape)
        / SECONDS_PER_HOUR
    )

    # Состояние перед t определяется событиями строго до t.
    left = np.maximum(0, first_bin + 1)
    right = np.minimum(n_hours - 1, ends // SECONDS_PER_HOUR)
    lengths = np.maximum(0, right - left + 1)
    session = np.repeat(np.arange(len(left)), lengths)
    offsets = np.cumsum(lengths) - lengths
    hour = left[session] + np.arange(len(session)) - offsets[session]
    age = hour * SECONDS_PER_HOUR - starts[session]
    assert (age > 0).all() and (ends[session] >= hour * SECONDS_PER_HOUR).all()
    group = np.minimum((age - 1) // AGE_STEP, N_AGE_GROUPS - 1)
    position = station[session] * n_hours + hour
    states = np.bincount(
        position * N_AGE_GROUPS + group, minlength=size * N_AGE_GROUPS
    ).reshape(*shape, N_AGE_GROUPS)
    assert states.max() < 256
    states = states.astype(np.uint8)

    # Окончания после границы участвуют в факте, но не в состоянии перед часом.
    exposure = np.minimum(
        ends[session] - hour * SECONDS_PER_HOUR, SECONDS_PER_HOUR
    )
    carry = np.bincount(position, weights=exposure, minlength=size).reshape(shape)
    load = incoming + carry / SECONDS_PER_HOUR
    expected = (ends.clip(min=0) - starts.clip(min=0)).sum()
    assert round(load.sum() * SECONDS_PER_HOUR) == expected
    carry_by_day = (
        np.bincount(
            hour // HOURS_PER_DAY * N_AGE_GROUPS + group,
            weights=exposure,
            minlength=len(days) * N_AGE_GROUPS,
        ).reshape(len(days), N_AGE_GROUPS)
        / SECONDS_PER_HOUR
    )

    # Независимая сверка открытых сессий с накопленными событиями.
    before_start = np.bincount(
        station[(starts < 0) & (ends >= 0)], minlength=n_stations
    )
    changes = (n_starts - n_ends).reshape(n_stations, -1)
    before = before_start[:, None] + np.cumsum(changes[:, :-1], axis=1)
    np.testing.assert_array_equal(
        states.sum(axis=3).reshape(n_stations, -1)[:, 1:], before
    )
    return HourlyEventData(
        station_ids,
        first_hour.to_numpy(),
        load,
        incoming,
        states,
        carry_by_day,
        n_starts,
        n_ends,
    )


def calendar_profile(
    history: np.ndarray, day_types: np.ndarray, alpha: float
) -> np.ndarray:
    """Строит профиль по типу дня и часу с двумя уровнями сглаживания."""
    station_mean = np.nanmean(history, axis=(1, 2))[:, None]

    def shrink(values: np.ndarray, parent: np.ndarray) -> np.ndarray:
        count = np.isfinite(values).sum(axis=1)
        return (np.nansum(values, axis=1) + alpha * parent) / (count + alpha)

    hourly = shrink(history, station_mean)
    return np.stack(
        [shrink(history[:, day_types == kind], hourly) for kind in (0, 1)],
        axis=1,
    )


def historical_profile(
    values: np.ndarray,
    first_known_hour: np.ndarray,
    weekend: np.ndarray,
    left: int,
    right: int,
    *,
    window_days: int,
    alpha: float,
) -> np.ndarray:
    """Фиксирует календарный ориентир по завершённым дням до начала периода."""
    begin = left - window_days
    if begin < 0 or right <= left:
        raise ValueError("Недостаточно истории или некорректный период.")
    history = values[:, begin:left].copy()
    positions = np.arange(begin * HOURS_PER_DAY, left * HOURS_PER_DAY).reshape(
        window_days, HOURS_PER_DAY
    )
    history[positions[None, :, :] < first_known_hour[:, None, None]] = np.nan
    return calendar_profile(history, weekend[begin:left], alpha)[:, weekend[left:right]]


def build_hourly_features(
    data: HourlyEventData,
    days: pd.DatetimeIndex,
    counts_by_day: np.ndarray,
    left: int,
    right: int,
    *,
    window_days: int,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Формирует 28 признаков с учётом информации до начала каждого часа."""
    n_stations = len(data.station_ids)
    weekend = (days.dayofweek >= 5).astype(int)
    counts = counts_by_day[:left].sum(axis=0)
    fractions = np.divide(
        data.carry_by_day[:left].sum(axis=0),
        counts,
        out=np.zeros(N_AGE_GROUPS),
        where=counts > 0,
    )
    assert np.all((0 <= fractions) & (fractions <= 1))
    state = data.states[:, left:right]
    continued = state @ fractions
    opened = state.sum(axis=3)
    target = data.load[:, left:right]

    def lag(values: np.ndarray, hours: int) -> np.ndarray:
        """Сдвигает наблюдения назад без переноса между станциями."""
        return values.reshape(n_stations, -1)[
            :, left * HOURS_PER_DAY - hours : right * HOURS_PER_DAY - hours
        ]

    def period_profile(values: np.ndarray) -> np.ndarray:
        return historical_profile(
            values, data.first_known_hour, weekend, left, right,
            window_days=window_days, alpha=alpha,
        )

    past = lag(data.load, 1)
    previous_day = lag(data.load, HOURS_PER_DAY)
    extended = data.load.reshape(n_stations, -1)[
        :, left * HOURS_PER_DAY - HOURS_PER_DAY : right * HOURS_PER_DAY - 1
    ]
    recent = np.lib.stride_tricks.sliding_window_view(
        extended, HOURS_PER_DAY, axis=1
    )
    mean_day = recent.mean(axis=2)
    previous_new = lag(data.incoming, 1)
    two_hours_ago = lag(data.load, 2)
    last_week = lag(data.load, 7 * HOURS_PER_DAY)
    prop = state.reshape(-1, N_AGE_GROUPS)
    columns = [
        period_profile(data.load),
        past,
        opened,
        period_profile(data.incoming),
        continued,
        np.broadcast_to(np.arange(HOURS_PER_DAY), target.shape),
        np.broadcast_to(days[left:right].dayofweek.to_numpy()[:, None], target.shape),
        lag(data.n_starts, 1),
        lag(data.n_ends, 1),
        previous_day,
        mean_day,
        state[..., LONG_SESSION_START // AGE_STEP : AGE_LIMIT // AGE_STEP].sum(axis=3),
        previous_new,
        two_hours_ago,
        last_week,
        *prop.T,
    ]
    features = np.column_stack([v.ravel().astype(np.float32) for v in columns])
    assert features.shape == (target.size, len(HOURLY_FEATURE_NAMES))
    return features, target.ravel()


def fixed_rules(x: np.ndarray) -> dict[str, np.ndarray]:
    """Рассчитывает простые способы прогноза на тот же час."""
    base, previous, opened, new, continued = x[:, :5].T
    return {
        "Перенос прошлого часа": previous,
        "Открытые сессии": opened,
        HOURLY_REFERENCE: (base + previous + 2 * opened) / 4,
        "Продолжение + новые": new + continued,
    }
