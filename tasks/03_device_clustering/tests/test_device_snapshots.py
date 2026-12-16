import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from device_snapshots import attach, snapshot


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame(
            {
                "device_id": ["a", "a", "b", "b", "c"],
                "start_time": pd.to_datetime(
                    [
                        "2014-06-05 08:00",
                        "2014-06-05 09:00",
                        "2014-06-05 10:00",
                        "2014-06-05 10:00",
                        "2014-06-08 09:00",
                    ]
                ),
                "station_id": [1, 2, 1, 1, None],
            }
        )
        self.t = snapshot(self.rows, "2014-07-01", minimum=1)

    def test_future_and_boundary(self):
        later = self.rows.copy()
        later["start_time"] = pd.Timestamp("2014-07-01")
        later.loc[0, "device_id"] = "future"
        later.loc[1, "start_time"] = pd.Timestamp("2014-08-03")
        pd.testing.assert_frame_equal(
            self.t,
            snapshot(
                pd.concat([later, self.rows], ignore_index=True),
                "2014-07-01",
                minimum=1,
            ),
        )

    def test_short(self):
        self.assertEqual(
            self.t.d03_status.tolist(), ["assigned", "assigned", "short_history"]
        )
        self.assertEqual(self.t.d03_hours_per_day.tolist(), [2, 1, 1])
        self.assertEqual(self.t.d03_starts.tolist(), [2, 2, 1])

    def test_degenerate(self):
        t = snapshot(self.rows.iloc[:2], "2014-07-01", minimum=1)
        self.assertEqual(t.d03_status.iloc[0], "no_model")

    def test_attach(self):
        e = pd.DataFrame(
            {
                "device_id": ["a", "z", "a", "a"],
                "decision": ["2014-07-01", "2014-07-10", "2014-06-20", "2014-08-01"],
            },
            index=[3, 2, 2, 1],
        )
        x = attach(e, self.t, "decision", ["d03_segment"])
        pd.testing.assert_frame_equal(x[e.columns], e)
        self.assertEqual(
            x.d03_status.tolist(),
            ["assigned", "new_device", "no_snapshot", "no_snapshot"],
        )

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            attach(self.rows, pd.concat([self.t, self.t]), "start_time")

    def test_bad_time(self):
        with self.assertRaises(ValueError):
            attach(self.rows.assign(start_time=pd.NaT), self.t, "start_time")
