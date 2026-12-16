"""Один сигнал на событие, пороги выбираются на сентябрьских прогнозах."""
import numpy as np
import pandas as pd

from .early_features import budget_threshold


def decisions(data, early_threshold, late_threshold):
    early = data.score15.ge(early_threshold)
    late = ~early & data.score30.ge(late_threshold)
    return pd.Series(np.select([early, late], [15, 30], default=0), index=data.index)


def thresholds(data, budget, early_share):
    truth = data.target.to_numpy(dtype=bool)
    early = np.inf if early_share == 0 else budget_threshold(
        truth, data.score15.to_numpy(), int(budget * early_share))
    available = data.score30.notna() & data.score15.lt(early)
    spent = (data.score15.ge(early) & ~truth).sum()
    late = np.inf if early_share == 1 else budget_threshold(
        truth[available], data.score30[available].to_numpy(), budget - spent)
    return early, late


def measure(data, cuts):
    timing = decisions(data, *cuts)
    truth = data.target.astype(bool)
    tp = int((timing.gt(0) & truth).sum())
    fp = int((timing.gt(0) & ~truth).sum())
    return dict(early_threshold=cuts[0], late_threshold=cuts[1], tp=tp, fp=fp,
                early_tp=int((timing.eq(15) & truth).sum()), late_tp=int((timing.eq(30) & truth).sum()),
                early_fp=int((timing.eq(15) & ~truth).sum()), missed=int(truth.sum()-tp),
                precision=tp/max(1,tp+fp), recall=tp/truth.sum())


def evaluate_two_stage(detail):
    sep = detail.loc[detail.split.eq('september')]
    octo = detail.loc[detail.split.eq('october')].copy()
    grid = []
    for share in [.05, .10, .15, .20, .25]:
        cuts = thresholds(sep, 318, share)
        grid.append(dict(share=share, **measure(sep, cuts)))
    selection = pd.DataFrame(grid).sort_values(['tp','early_tp'], ascending=False)
    selected = selection.iloc[0].share
    results, profiles = [], []
    for policy, reference, budget in [('fixed', sep, 318), ('matched', octo, 329)]:
        for name, share in [('early', 1), ('late', 0), ('two_stage', selected)]:
            cuts = thresholds(reference, budget, share)
            results.append(dict(policy=policy, mode=name, **measure(octo, cuts)))
            octo[f'{policy}_{name}'] = decisions(octo, *cuts)
        groups = np.select([
            octo[f'{policy}_early'].gt(0) & octo[f'{policy}_late'].gt(0),
            octo[f'{policy}_early'].gt(0), octo[f'{policy}_late'].gt(0)
        ], ['both','early_only','late_only'], default='missed')
        octo[f'{policy}_group'] = groups
        positive = octo.loc[octo.target.astype(bool)]
        for group, rows in positive.groupby(f'{policy}_group'):
            profiles.append(dict(policy=policy, group=group, count=len(rows),
                completed=rows.duration_minutes.count(), median_minutes=rows.duration_minutes.median(),
                median_expected_devices=rows.expected_devices.median(),
                median_expected_load=rows.expected_at_onset.median()))
    return selection, pd.DataFrame(results), pd.DataFrame(profiles), octo
