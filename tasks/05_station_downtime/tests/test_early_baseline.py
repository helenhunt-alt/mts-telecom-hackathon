import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from station_downtime.early_baseline import (
    classification_metrics, choose_thresholds, label_events, make_features,
)


class EarlyBaselineTests(unittest.TestCase):
    def test_labels_respect_confirmation_and_unknown_observation(self):
        starts = pd.to_datetime(['2014-09-10 12:00','2014-09-11 12:00','2014-09-12 12:00','2014-09-30 23:30'])
        episodes = pd.DataFrame(dict(definition=['low']*4,start=starts,
            end=starts+pd.to_timedelta([60,15,30,60],unit='min'),observed_minutes=[60,15,30,60],
            right_censored=[True,False,True,False],period=['train']*4))
        prepared=SimpleNamespace(train_end=pd.Timestamp('2014-10-01'),validation_end=pd.Timestamp('2014-11-01'))
        result=label_events(episodes,prepared)
        self.assertTrue(result.loc[0,'target'])  # Наблюдаемый час достаточен даже без восстановления.
        self.assertEqual(result.loc[0,'label_available_at'],starts[0]+pd.Timedelta(hours=1))
        self.assertFalse(result.loc[1,'target'])
        self.assertEqual(result.loc[1,'label_available_at'],starts[1]+pd.Timedelta(minutes=30))
        self.assertTrue(pd.isna(result.loc[2,'target']))
        self.assertFalse(result.loc[2,'eligible'])
        self.assertFalse(result.loc[3,'eligible'])  # Метка неизвестна на границе обучения.

    def test_features_ignore_future_windows_and_episode_outcomes(self):
        prepared=SimpleNamespace(sessions={1:None},network_starts=np.arange(12))
        trace=dict(load=np.array([10.,10.,10.,10.,1.,0.,0.,0.,0.,0.,0.,0.]),
                   reference=np.full(12,10.),available=np.ones(12,dtype=bool),
                   active_fraction=np.full(12,.9),abrupt=np.ones(12,dtype=bool))
        rows=pd.DataFrame(dict(station_id=[1],start_index=[4],start=[pd.Timestamp('2014-09-10 12:00')],
                               sustained=[True],duration_minutes=[120],minimum_ratio=[0.]))
        before=make_features(rows,{1:trace},prepared)
        trace['load'][5:]=10000
        trace['reference'][5:]=10000
        prepared.network_starts[5:]=10000
        rows['sustained']=False
        rows['duration_minutes']=15
        rows['minimum_ratio']=.2
        after=make_features(rows,{1:trace},prepared)
        pd.testing.assert_frame_equal(before,after)

    def test_metrics_and_threshold_do_not_assume_balanced_classes(self):
        y=np.array([True,False,True,False])
        score=np.array([.9,.7,.6,.1])
        thresholds=choose_thresholds(y,score)
        self.assertAlmostEqual(thresholds['max_f2'],.6)
        self.assertNotIn('precision60',thresholds)  # Нет необходимых 50 сигналов.
        result=classification_metrics(y,score>=.6,10)
        self.assertEqual(result['false_alerts'],1)
        self.assertEqual(result['missed'],0)
        self.assertEqual(result['lead_to_hour_minutes'],45)
        self.assertAlmostEqual(result['false_per_station_day'],.1)


if __name__=='__main__':
    unittest.main()
