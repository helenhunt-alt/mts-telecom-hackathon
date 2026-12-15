"""Воспроизведение выбранной часовой модели с решением через 30 минут.

Веса и порог фиксируются до октября; октябрь и ноябрь оцениваются без подбора.
Результаты нового запуска сохраняются отдельно от опубликованных отчётов.
"""

import argparse
from pathlib import Path


def main():
    task = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=task.parents[1] / 'data/processed/sessions.parquet')
    parser.add_argument('--output', type=Path, default=task / 'artifacts/final_reproduction')
    parser.add_argument('--check-reference', action='store_true', help='Сверить метрики с опубликованными для исходного датасета')
    args = parser.parse_args()
    import sys
    import joblib
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits

    root = Path(__file__).resolve().parents[2]
    if str(root / 'tasks/05_station_downtime') not in sys.path:
        sys.path.insert(0, str(root / 'tasks/05_station_downtime'))
    from station_downtime.pipeline import prepare_data
    from station_downtime.features import development_only
    from station_downtime.anomalies import compare_anomalies, AnomalyRules
    from station_downtime.reassessment import reassessment_features
    from station_downtime.early_baseline import models, classification_metrics

    threshold = 0.6812969645810958  # Раздел 9, logistic_30min, september_budget.
    full = prepare_data(args.data)
    dev = development_only(full)
    def assemble(period_data):
        rows, _, trace = compare_anomalies(period_data)
        events, _, features, viable, _, base_count = reassessment_features(period_data, rows, trace)
        return events, features, viable, base_count

    events, features, viable, base_count = assemble(dev)
    train = (events.period.eq('train') & events.eligible & viable
             & (events.start + pd.Timedelta(minutes=30)).lt(dev.train_end))
    model = models(features.columns[base_count:])['logistic']
    with threadpool_limits(limits=4):
        model.fit(features.loc[train], events.loc[train,'target'].astype(bool))
    artifact = args.output / 'models'
    artifact.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(model=model, threshold=threshold, columns=features.columns.tolist(),
                     stations=sorted(dev.sessions), fit_before=dev.train_end, rules=AnomalyRules(),
                     decision_minutes=30, target_minutes=60), artifact/'frozen_model.joblib')
    frozen = joblib.load(artifact/'frozen_model.joblib')

    def evaluate_month(period, data, events, features, viable, lower, upper):
        mask = events.period.eq(period)
        audit = events.loc[mask, ['station_id','start','eligible','target','label_available_at']].copy()
        audit['decision_time'] = audit.start + pd.Timedelta(minutes=30)
        active = viable[mask] & audit.decision_time.lt(upper)
        audit['second_window_low'] = active
        audit['score'] = 0.
        with threadpool_limits(limits=4):
            audit.loc[active,'score'] = frozen['model'].predict_proba(
                features.loc[audit.index[active], frozen['columns']])[:,1]
        audit['alert'] = active & audit.score.ge(frozen['threshold'])
        known = audit.loc[audit.eligible]
        assert known.label_available_at.le(upper).all()
        days = (upper-lower).days
        metrics = classification_metrics(known.target.astype(bool), known.alert,
                                        days * len(data.sessions), delay=30, score=known.score)
        metrics.update(period=period, days=days, candidates=len(audit), unknown=len(audit)-len(known),
                       prevalence=known.target.mean(), threshold=frozen['threshold'],
                       after_two_windows=int(known.second_window_low.sum()))
        audit.to_parquet(artifact/f'{period}_predictions.parquet',index=False)
        return metrics

    oct_result = evaluate_month('october', dev, events, features, viable, dev.train_end, dev.validation_end)

    events, features, viable, _ = assemble(full)
    nov_result = evaluate_month('november', full, events, features, viable, full.validation_end, full.observation_end)
    final_metrics = pd.DataFrame([oct_result,nov_result]).set_index('period')
    report = args.output
    report.mkdir(parents=True,exist_ok=True)
    if args.check_reference:
        reference = pd.read_csv(root / 'tasks/05_station_downtime/reports/early_low_baseline/frozen_october_november.csv').set_index('period')
        columns = ['events', 'positives', 'alerts', 'true_alerts', 'false_alerts', 'missed', 'precision', 'recall', 'ap']
        np.testing.assert_allclose(final_metrics.loc[reference.index, columns].astype(float), reference[columns].astype(float), rtol=1e-6, atol=1e-8)
        print('Сохранённые октябрьские и ноябрьские метрики воспроизведены.')
    final_metrics.to_csv(report/'frozen_october_november.csv')
    print('Последняя граница наблюдения (не включительно):',full.observation_end)
    print(final_metrics[['days','events','unknown','positives','prevalence','alerts','true_alerts','false_alerts','missed',
                         'precision','recall','ap','false_per_station_day']].round(4).to_string())

if __name__ == '__main__':
    main()
