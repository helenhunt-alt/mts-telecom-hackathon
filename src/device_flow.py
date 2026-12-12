"""Диагностика состава и смены регистраций в первые два окна эпизода."""

import numpy as np
import pandas as pd

FLOW = [
    "previous_ids",
    "lost",
    "still_local",
    "other_start",
    "other_only",
    "unknown_start",
    "same_destination",
    "switch_rate",
]
COMPOSITION = [
    "mix_tv",
    "largest_deficit",
    "unclassified",
    "expected_mix_n",
    "mix_shift",
]


def composition(events):
    """Расстояние полной вариации для пяти категорий, включая ID без метки."""
    current = events[[f"dev_{g}" for g in range(5)]].to_numpy(float)
    earlier = current - events[[f"delta_{g}" for g in range(5)]].to_numpy(
        float
    )
    gap = events[[f"gap_{g}" for g in range(5)]].to_numpy(float)
    expected = (current - gap) / (1 + gap)
    np.testing.assert_allclose(
        expected.sum(axis=1), events.usual_total, atol=1e-7
    )

    def share(x):
        return x / x.sum(axis=1, keepdims=True).clip(min=1e-9)

    def tv(x, y):
        valid = (x.sum(1) > 0) & (y.sum(1) > 0)
        return np.where(valid, abs(share(x) - share(y)).sum(1) / 2, 0.0)

    return pd.DataFrame(
        dict(
            mix_tv=tv(current, expected),
            largest_deficit=(expected - current).max(axis=1),
            unclassified=share(current)[:, -1],
            expected_mix_n=(expected > 1e-8).sum(1),
            mix_shift=tv(earlier, current),
        ),
        index=events.index,
    )


def follow_devices(raw, events):
    """Для ID предыдущего окна считаются новые старты до момента решения."""
    step = 900 * 10**9
    start = raw.start_time.to_numpy(dtype="datetime64[ns]").astype("int64")
    end = raw.end_time.to_numpy(dtype="datetime64[ns]").astype("int64")
    stations = raw.station_id.to_numpy(dtype="int32", na_value=-1)
    ids = pd.factorize(raw.device_id)[0]
    if (ids < 0).any():
        raise ValueError("Отсутствует device_id")
    times = events.start.to_numpy(dtype="datetime64[ns]").astype("int64")
    keep = (start < times.max() + 2 * step) & (end > times.min() - step)
    order = np.flatnonzero(keep)
    order = order[np.argsort(start[order], kind="stable")]
    ts = start[order]
    # Найти интервалы, пересекающие предыдущее или второе окно.
    needed = set(events.station)
    idx = pd.DataFrame({"s": stations[order], "i": order})
    local = {
        int(k): v.to_numpy() for k, v in idx.groupby("s").i if k in needed
    }
    result = []
    for station, t in zip(events.station, times):
        loc = local.get(station, np.empty(0, dtype=int))
        r = loc[start[loc] < t + 2 * step]
        r = r[(end[r] > t - step) & (end[r] > start[r])]
        before = set(ids[r[start[r] < t]])
        after = set(ids[r[end[r] > t + step]])
        lost = before - after
        a, b = ts.searchsorted([t, t + 2 * step])
        other = {}
        unknown = set()
        for i in order[a:b]:
            u = ids[i]
            if u not in lost:
                continue
            if stations[i] < 0:
                unknown.add(u)
            elif stations[i] != station:
                other.setdefault(u, set()).add(stations[i])
        only = {u for u in other if len(other[u]) == 1}
        counts = {}
        for u in only:
            dest = next(iter(other[u]))
            counts[dest] = counts.get(dest, 0) + 1
        result.append(
            [
                len(before),
                len(lost),
                len(before & after),
                len(other),
                len(only),
                len(unknown),
                max(counts.values(), default=0),
                len(other) / max(1, len(lost)),
            ]
        )
    return pd.DataFrame(result, columns=FLOW, index=events.index)
