"""Условная вероятность трёхчасового нуля после фиксированного ожидания."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss
from threadpoolctl import threadpool_limits

from .features import add_exact_features, landmark_events
from .models import ENRICHED_FEATURES, make_logistic_model
from .pipeline import PipelineConfig, build_events


def compare_zero_reassessment(prepared, delays=(0, 5, 15, 30, 60)):
    """Сравнивает оценки риска на одинаковых эпизодах для каждого момента."""
    if prepared.observation_end > prepared.validation_end:
        raise ValueError('Оценка рассчитана на период до ноября.')
    events, _ = build_events(prepared, PipelineConfig(15, 3, .4))
    onset = events.prediction_time
    known_train = onset.lt(prepared.train_end) & events.long_available_at.le(prepared.train_end)
    known_oct = onset.ge(prepared.train_end) & onset.lt(prepared.validation_end) & events.long_available_at.le(prepared.validation_end)
    rows = []
    initial_scores = None
    with threadpool_limits(limits=4):
        for delay in delays:
            snapshot = add_exact_features(landmark_events(events, delay), prepared)
            train = snapshot.loc[known_train.loc[snapshot.index]]
            october = snapshot.loc[known_oct.loc[snapshot.index]]
            # Метки известны к границе периода, поэтому решение при delay < 180
            # предшествует границе у всех вошедших в сравнение эпизодов.
            y_train = train.target_long.to_numpy(dtype=bool)
            y = october.target_long.to_numpy(dtype=bool)
            prior = y_train.mean()
            by_station = train.groupby('station_id').target_long.agg(['sum', 'size'])
            # Сглаживание эквивалентно 50 наблюдениям со средней частотой.
            station_rates = (by_station['sum'] + 50 * prior) / (by_station['size'] + 50)
            station_score = october.station_id.map(station_rates).fillna(prior).to_numpy(dtype=float)
            model = make_logistic_model()
            model.fit(train[ENRICHED_FEATURES], y_train)
            score = model.predict_proba(october[ENRICHED_FEATURES])[:, 1]
            if delay == 0:
                initial_scores = pd.Series(score, index=october.index)
            reused = initial_scores.loc[october.index].to_numpy()
            estimates = [('historical_rate', np.full(len(y), prior)),
                         ('station_rate', station_score), ('onset_score', reused),
                         ('updated_model', score)]
            for name, estimate in estimates:
                rows.append(dict(minutes=delay, estimate=name, train_events=len(train),
                                 october_events=len(y), october_long=int(y.sum()),
                                 historical_probability=prior, october_probability=y.mean(),
                                 ap=average_precision_score(y, estimate),
                                 brier=brier_score_loss(y, estimate),
                                 lead_minutes=180-delay))
    return pd.DataFrame(rows)
