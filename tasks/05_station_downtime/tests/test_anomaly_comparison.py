import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""Проверки смысла событий и границ неизвестного наблюдения."""
import unittest

import numpy as np
import pandas as pd

from station_downtime.anomalies import AnomalyRules, compare_anomalies, onset_abrupt, runs
from station_downtime.pipeline import PreparedData, QUALITY_STEP


class AnomalyComparisonTests(unittest.TestCase):
    def test_runs_preserve_edges_and_separate_episodes(self):
        begin, end = runs([True, True, False, True])
        np.testing.assert_array_equal(begin, [0, 3])
        np.testing.assert_array_equal(end, [2, 4])

    def test_expected_night_drop_is_not_abrupt_anomaly(self):
        rules = AnomalyRules()
        # Число сессий упало в десять раз, но осталось на своей ночной норме.
        result = onset_abrupt(np.array([10., 1.]), np.array([10., 1.]), rules)
        self.assertFalse(result[1])
        result = onset_abrupt(np.array([10., 1.]), np.array([10., 10.]), rules)
        self.assertTrue(result[1])

    def test_unknown_window_censors_and_does_not_invent_new_onset(self):
        first = pd.Timestamp('2014-06-01')
        days = 56
        edges = first.value + np.arange(days * 96 + 1, dtype='int64') * QUALITY_STEP
        loads = np.full(days * 96, 10)
        begin = 54 * 96 + 48
        loads[begin:begin + 4] = 1
        usable = np.ones(len(loads), dtype=bool)
        usable[begin + 2] = False
        starts = np.repeat(edges[:-1], loads)
        ends = np.repeat(edges[1:], loads)
        prepared = PreparedData({1: (starts, ends)}, pd.DataFrame(), edges, usable,
            np.ones(len(loads)), first + pd.Timedelta(days=50),
            first + pd.Timedelta(days=days), first, first + pd.Timedelta(days=days), None)
        episodes, _, _ = compare_anomalies(prepared)
        selected = episodes.loc[episodes.definition.eq('low')]
        self.assertEqual(len(selected), 1)
        event = selected.iloc[0]
        self.assertTrue(event.right_censored)
        self.assertTrue(np.isnan(event.duration_minutes))
        self.assertEqual(event.observed_minutes, 30)
        self.assertEqual(event.detection_time, pd.Timestamp(edges[begin + 1]))
        self.assertFalse(event.sustained)


if __name__ == '__main__':
    unittest.main()
