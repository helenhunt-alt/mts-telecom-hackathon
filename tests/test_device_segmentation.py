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
