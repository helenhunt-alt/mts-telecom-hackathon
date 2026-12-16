import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from device_flow import composition, follow_devices
from device_segmentation import (
    HOURS,
    UNKNOWN,
    assign_profiles,
    features,
    fit_profiles,
    load_model,
    predict_device_segment,
    save_model,
)


def records(values):
    base = pd.Timestamp("2014-10-01 12:00")
    return pd.DataFrame(
        [
            (
                uid,
                s,
                base + pd.Timedelta(minutes=a),
                base + pd.Timedelta(minutes=b),
            )
            for uid, s, a, b in values
        ],
        columns=["device_id", "station_id", "start_time", "end_time"],
    )


class ProfileTests(unittest.TestCase):
    def setUp(self):
        rows = records(
            [
                ("x", 1, -10, 33),
                ("x", 1, -9, 4),
                ("z", None, 1, 1),
                ("y", 3, 5, 10),
                ("y", 4, 90, 120),
            ]
        )
        self.rows = rows
        self.f = features(rows)
        self.model = fit_profiles(self.f, "2014-10-01", minimum=1)

    def test_duplicates(self):
        self.assertEqual(self.f.loc["x", "starts"], 2)
        self.assertEqual(self.f.loc["x", HOURS].sum(), 1)
        self.assertEqual(self.f.loc["x", "multi_share"], 0)
        self.assertEqual(self.f.loc["y", "multi_share"], 1)

    def test_missing(self):
        self.assertEqual(
            assign_profiles(self.model, self.f).loc["z", "segment"], UNKNOWN
        )
        self.assertEqual(self.f.loc["z", "h12"], 1)

    def test_future_not_seen(self):
        pred = predict_device_segment(
            self.model, self.rows, "2014-10-01 12:06"
        )
        pd.testing.assert_frame_equal(
            pred, assign_profiles(self.model, features(self.rows.iloc[:-1]))
        )
        with self.assertRaises(ValueError):
            predict_device_segment(self.model, self.rows, "2014-09-01")

    def test_reload(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.joblib"
            save_model(self.model, path)
            pd.testing.assert_frame_equal(
                assign_profiles(self.model, self.f),
                assign_profiles(load_model(path), self.f),
            )

    def test_margin_and_threshold(self):
        self.model["minimum"] = 10
        x = assign_profiles(self.model, self.f, minimum=1)
        self.assertTrue(x.loc["x", "provisional"])
        self.assertTrue(np.isfinite(x.loc["x", "profile_margin"]))
        self.assertTrue(
            assign_profiles(self.model, self.f).segment.eq(UNKNOWN).all()
        )


class FlowTests(unittest.TestCase):
    def flow(self, values):
        sample = pd.DataFrame(
            {"start": [pd.Timestamp("2014-10-01 12:00")], "station": [1]}
        )
        return follow_devices(records(values), sample).iloc[0]

    def test_boundaries(self):
        f = self.flow(
            [
                ("x", 1, -15, 0),
                ("x", 2, 30, 31),
                ("z", 1, -20, -15),
                ("w", 1, 0, 9),
                ("x", 1, 0, 15),
            ]
        )
        self.assertEqual((f.previous_ids, f.lost, f.other_start), (1, 1, 0))

    def test_destination(self):
        f = self.flow(
            [
                ("x", 1, -8, 3),
                ("x", 1, -7, 7),
                ("y", 1, -2, 0),
                ("x", 2, 4, 5),
                ("y", 2, 6, 6),
                ("x", 2, 8, 10),
                ("x", None, 10, 20),
            ]
        )
        self.assertEqual(
            (f.previous_ids, f.same_destination, f.unknown_start), (2, 2, 1)
        )

    def test_ongoing(self):
        f = self.flow([("x", 1, -10, 100), ("x", 2, 1, 3)])
        self.assertEqual((f.lost, f.still_local, f.other_start), (0, 1, 0))

    def test_multi(self):
        f = self.flow([("x", 1, -10, 0), ("x", 2, 1, 4), ("x", 3, 4, 6)])
        self.assertEqual((f.other_start, f.same_destination), (1, 0))

    def test_composition(self):
        row = {"usual_total": 2}
        for i in range(5):
            row[f"dev_{i}"] = row[f"delta_{i}"] = int(i == 0)
            row[f"gap_{i}"] = [1, -2 / 3, 0, 0, 0][i]
        f = composition(pd.DataFrame([row])).iloc[0]
        self.assertAlmostEqual(f.mix_tv, 1)
        self.assertEqual(f.mix_shift, 0)


class RegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = []
        for i in range(32):
            for day in range(10):
                for h in range(1 + i % 8):
                    t = pd.Timestamp("2014-06-01") + pd.Timedelta(
                        days=day, hours=h + i % 3
                    )
                    rows.append((str(i), 1 + (day + h) % (1 + i % 5), t))
        cls.rows = pd.DataFrame(
            rows, columns=["device_id", "station_id", "start_time"]
        )
        cls.f = features(cls.rows)
        cls.cut = pd.Timestamp("2014-07-01")
        cls.model = fit_profiles(cls.f, cls.cut)

    def test_invariant_input_order(self):
        pd.testing.assert_frame_equal(
            features(self.rows.sample(frac=1, random_state=8)), self.f
        )

    def test_invariant_fit_order(self):
        ref = assign_profiles(self.model, self.f)
        for seed in range(5):
            shuffled = self.f.sample(frac=1, random_state=seed)
            fresh = fit_profiles(shuffled, self.cut)
            pd.testing.assert_frame_equal(assign_profiles(fresh, self.f), ref)

    def test_empty(self):
        with self.assertRaises(ValueError):
            features(self.rows.iloc[:0])

    def test_all_missing_locations(self):
        f = features(self.rows.assign(station_id=np.nan))
        self.assertTrue(f.geo_days.eq(0).all())
        self.assertTrue(
            assign_profiles(self.model, f).segment.eq(UNKNOWN).all()
        )
        pd.testing.assert_frame_equal(f[HOURS], self.f[HOURS])

    def test_one_station(self):
        f = features(self.rows.assign(station_id=1))
        self.assertTrue(f.multi_share.eq(0).all())
        self.assertTrue(f.main_share.eq(1).all())
        self.assertTrue(f.sites_per_day.eq(1).all())

    def test_minimum_days(self):
        for count in (4, 5, 9, 10):
            f = features(self.rows.loc[self.rows.start_time.dt.day <= count])
            normal = assign_profiles(self.model, f)
            early = assign_profiles(self.model, f, minimum=5)
            self.assertTrue(normal.segment.eq(UNKNOWN).eq(count < 10).all())
            self.assertTrue(early.segment.eq(UNKNOWN).eq(count < 5).all())
            self.assertTrue(early.provisional.eq(5 <= count < 10).all())

    def test_future_prefix(self):
        future = self.rows.assign(start_time=self.cut, station_id=999)
        combined = pd.concat([self.rows, future], ignore_index=True)
        pd.testing.assert_frame_equal(
            predict_device_segment(self.model, combined, self.cut),
            assign_profiles(self.model, self.f),
        )

    def test_reconstruct_and_validate(self):
        from device_segmentation import reconstruct

        ref = assign_profiles(self.model, self.f).assign(
            history_end_exclusive=self.cut
        )
        restored = reconstruct(self.f, ref.iloc[::-1])
        pd.testing.assert_series_equal(
            assign_profiles(restored, self.f).segment, ref.segment
        )
        ref.loc["0", "segment"] = "ошибка"
        with self.assertRaises(ValueError):
            reconstruct(self.f, ref)

    def test_no_double_count(self):
        r = records(
            [
                ("x", 1, -10, 1),
                ("x", 1, -12, 6),
                ("x", 1, -5, 9),
                ("x", 2, 14, 50),
            ]
        )
        check = pd.DataFrame(
            {"start": [pd.Timestamp("2014-10-01 12:00")], "station": [1]}
        )
        f = follow_devices(r, check)
        self.assertEqual(f.loc[0, "previous_ids"], 1)
        self.assertEqual(f.loc[0, "lost"], 1)
        self.assertEqual(f.loc[0, "other_start"], 1)
        r.loc[3, "end_time"] = pd.Timestamp("2014-10-02")
        pd.testing.assert_frame_equal(f, follow_devices(r, check))

    def test_duplicate_features(self):
        with self.assertRaises(ValueError):
            fit_profiles(pd.concat([self.f, self.f]), self.cut)
