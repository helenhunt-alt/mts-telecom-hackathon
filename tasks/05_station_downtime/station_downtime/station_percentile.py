"""Сравнение часовой цели и редкости длительности при равном числе сигналов."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .early_baseline import models
from .reassessment import reassessment_features


def compare_station_percentile(prepared, episodes, traces):
    if prepared.observation_end > prepared.validation_end:
        raise ValueError('Оценка P95 использует данные до конца октября.')
    events, _, features, viable, _, base_count = reassessment_features(prepared, episodes, traces)
    window = pd.Timedelta(minutes=15)
    completion = events.end + window
    before_october = events.start.lt(prepared.train_end)
    history = events.loc[before_october & completion.le(prepared.train_end) &
                         events.duration_minutes.notna()]
    history_by_station = history.groupby('station_id').duration_minutes
    limits = pd.DataFrame({'completed': history_by_station.size(),
                           'station_p95': history_by_station.quantile(.95, interpolation='higher')})
    limits = limits.reindex(prepared.sessions)
    limits['fallback'] = limits.completed.fillna(0).lt(60)
    pooled = history.duration_minutes.quantile(.95, interpolation='higher')
    limits['p95_minutes'] = limits.station_p95.where(~limits.fallback, pooled)
    p95 = events.station_id.map(limits.p95_minutes)

    def rare_by(boundary):
        reached = (events.observed_minutes.gt(p95) &
                   (events.start + pd.to_timedelta(p95 + 15, unit='min')).le(boundary))
        recovered = events.duration_minutes.le(p95) & completion.le(boundary)
        return reached, reached | recovered

    rare_train, rare_known_train = rare_by(prepared.train_end)
    rare_oct, rare_known_oct = rare_by(prepared.validation_end)
    train_hour = before_october & events.eligible & viable
    train_rare = before_october & rare_known_train & viable
    october = events.period.eq('october') & events.eligible
    active = october & viable
    model_hour = models(features.columns[base_count:])['logistic']
    model_rare = models(features.columns[base_count:])['logistic']
    threshold = 0.6812969645810958  # Сентябрьский порог из итоговой проверки.
    with threadpool_limits(limits=4):
        model_hour.fit(features.loc[train_hour], events.loc[train_hour, 'target'].astype(bool))
        hour_score = model_hour.predict_proba(features.loc[active])[:, 1]
        model_rare.fit(features.loc[train_rare], rare_train[train_rare])
        rare_score = model_rare.predict_proba(features.loc[active])[:, 1]

    active_index = events.index[active]
    hourly_alerts = active_index[hour_score >= threshold]
    budget = len(hourly_alerts)
    # При равных баллах порядок задаёт исходная сортировка событий, а не исход.
    rare_alerts = active_index[np.argsort(-rare_score, kind='stable')[:budget]]
    hourly = events.target.fillna(False)
    if not limits.p95_minutes.ge(60).all():
        raise ValueError('При P95 ниже часа нужно обучить отдельные модели для «или» и «и».')
    metrics = []
    for mode, alerts in [('hour', hourly_alerts), ('hour_or_p95', hourly_alerts),
                         ('p95', rare_alerts), ('hour_and_p95', rare_alerts)]:
        assert len(alerts) == budget
        metrics.append(dict(
            rule=mode, alerts=budget, hourly_found=int(hourly.loc[alerts].sum()),
            hourly_kept_from_baseline=int(hourly.loc[alerts.intersection(hourly_alerts)].sum()),
            rare_found=int(rare_oct.loc[alerts].sum()),
            short_rare_found=int((rare_oct & ~hourly).loc[alerts].sum()),
            short_rare_added=int((rare_oct & ~hourly).loc[alerts.difference(hourly_alerts)].sum()),
            rare_unknown=int((~rare_known_oct).loc[alerts].sum()),
        ))
    cohort = dict(events=int(october.sum()), hourly=int((october & hourly).sum()),
                  rare=int((october & rare_oct).sum()),
                  rare_unknown=int((october & ~rare_known_oct).sum()),
                  short_rare=int((october & rare_oct & ~hourly).sum()))
    return limits, pd.DataFrame(metrics), cohort
