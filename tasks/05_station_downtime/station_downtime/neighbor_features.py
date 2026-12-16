"""Нагрузка соседних станций и сравнение моделей на одних и тех же днях."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .early_features import budget_threshold


def nearest_stations(prepared, count=5):
    """Расстояние по координатам из датасета, только среди регулярных станций."""
    data = pd.read_parquet(prepared.source_path, columns=['station_id', 'latitude', 'longitude'])
    data = data.loc[data.station_id.isin(prepared.sessions)].dropna().drop_duplicates()
    coords = data.set_index('station_id').sort_index()
    if not coords.index.is_unique or set(coords.index) != set(prepared.sessions):
        raise ValueError('Ожидается одна пара координат для каждой регулярной станции.')
    if not 0 < count < len(coords):
        raise ValueError('Число соседей должно быть меньше размера когорты.')
    stations = coords.index.to_numpy(dtype=int)
    lat, lon = np.radians(coords[['latitude', 'longitude']].to_numpy(dtype=float)).T
    half_chord = (np.sin((lat[:, None] - lat) / 2) ** 2
                  + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2)
    distance = 2 * 6371 * np.arcsin(np.sqrt(np.clip(half_chord, 0, 1)))
    np.fill_diagonal(distance, np.inf)
    order = np.argsort(distance, axis=1, kind='stable')[:, :count]
    return pd.DataFrame({
        'station_id': np.repeat(stations, count),
        'neighbor_id': stations[order].ravel(),
        'rank': np.tile(np.arange(1, count + 1), len(stations)),
        'distance_km': np.take_along_axis(distance, order, axis=1).ravel(),
    })


def neighbor_load_features(events, traces, neighbors):
    """Соседи в первом низком окне и предшествующем закрытом окне."""
    stations = neighbors.groupby('station_id', sort=False).neighbor_id.apply(list)
    parts = []
    for station, events_at_station in events.groupby('station_id'):
        selected = [traces[n] for n in stations[station]]
        load = np.stack([trace['load'] for trace in selected])
        reference = np.stack([trace['reference'] for trace in selected])
        available = np.stack([trace['available'] for trace in selected])
        b = events_at_station.start_index.to_numpy()
        usable = (available[:, b] & available[:, b - 1]
                  & (reference[:, b] >= .5) & (reference[:, b - 1] >= .5))
        current = load[:, b] / np.maximum(reference[:, b], .5)
        previous = load[:, b - 1] / np.maximum(reference[:, b - 1], .5)
        delta = current - previous
        count = usable.sum(axis=0)

        def summarize(values):
            return np.divide(np.where(usable, values, 0).sum(axis=0), count,
                             out=np.full(len(b), np.nan), where=count > 0)

        parts.append(pd.DataFrame({
            'neighbors_available': count,
            'neighbor_ratio_mean': summarize(current),
            'neighbor_ratio_change': summarize(delta),
            'neighbor_falling_fraction': summarize(delta <= -.2),
            'neighbor_rising_fraction': summarize(delta >= .2),
            'neighbor_low_fraction': summarize(current < .30),
        }, index=events_at_station.index))
    return pd.concat(parts).reindex(events.index)


def compare_october_budgets(predictions, baseline, enriched, budgets=(100, 200, 329, 500, 1000)):
    """Диагностика по октябрьским меткам в нескольких точках кривой."""
    y = predictions.target.to_numpy(dtype=bool)
    rows = []
    for name in (baseline, enriched):
        score = predictions[name].to_numpy()
        for budget in budgets:
            alerted = score >= budget_threshold(y, score, budget)
            rows.append({'model': name, 'budget': budget,
                         'true_alerts': int((alerted & y).sum()),
                         'false_alerts': int((alerted & ~y).sum())})
    return pd.DataFrame(rows)


def day_block_uncertainty(predictions, baseline, enriched, budget=329, repetitions=500):
    """Парный бутстрэп блоков из семи последовательных календарных дней."""
    rng = np.random.default_rng(42)
    # Дни относятся к началу низкого окна, как в разбиении выборки.
    days = (predictions.prediction_time - pd.Timedelta(minutes=15)).dt.normalize()
    grid = pd.date_range(days.min(), days.max())
    groups = [np.flatnonzero(days.eq(day)) for day in grid]
    target = predictions.target.to_numpy(dtype=bool)
    scores = [predictions[name].to_numpy() for name in (baseline, enriched)]
    changes = []
    for _ in range(repetitions):
        starts = rng.integers(len(grid), size=(len(grid) + 6) // 7)
        sampled_days = ((starts[:, None] + np.arange(7)) % len(grid)).ravel()[:len(grid)]
        sample = np.concatenate([groups[day] for day in sampled_days])
        y = target[sample]
        if not len(y) or not y.any() or y.all():
            continue
        tp, ap = [], []
        for score in scores:
            local = score[sample]
            tp.append(int((y & (local >= budget_threshold(y, local, budget))).sum()))
            ap.append(average_precision_score(y, local))
        changes.append((tp[1] - tp[0], ap[1] - ap[0]))
    return pd.DataFrame(changes, columns=['change_in_true_alerts', 'change_in_ap'])
