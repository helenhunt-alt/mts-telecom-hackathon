import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""Проверки границ событий и исключения будущей информации."""

import numpy as np
import pandas as pd
import unittest

from station_downtime.pipeline import (
    SECOND,
    PipelineConfig,
    PreparedData,
    add_causal_history,
    build_events,
    evaluate,
    censor_at_network_gaps,
    exact_zero_gaps,
    historical_reference,
    mean_activity,
)


class DowntimePipelineTests(unittest.TestCase):
    def test_landmark_updates_clock_after_midnight(self):
        from station_downtime.features import add_exact_features, landmark_events
        onset = pd.Timestamp("2014-06-06 23:58")
        recovery = pd.Timestamp("2014-06-07 01:00")
        events = pd.DataFrame({"station_id": [1], "prediction_time": [onset],
            "observed_hours": [62/60], "duration_hours": [62/60],
            "duration_available_at": [recovery], "long_available_at": [recovery],
            "target_long": [False]})
        starts = np.array([(onset-pd.Timedelta(hours=1)).value, recovery.value])
        ends = np.array([onset.value, (recovery+pd.Timedelta(hours=1)).value])
        prepared = PreparedData({1: (starts, ends)}, pd.DataFrame(), None, None, None,
                                onset, onset, onset, recovery, None)
        delayed = add_exact_features(landmark_events(events, 5), prepared)
        assert delayed.event_start.iloc[0] == onset
        assert delayed.prediction_time.iloc[0] == pd.Timestamp("2014-06-07 00:03")
        assert delayed.hour.iloc[0] == 0 and delayed.minute.iloc[0] == 3
        assert bool(delayed.is_weekend.iloc[0])

    def test_exact_recent_features_ignore_later_sessions(self):
        from station_downtime.features import add_exact_features, RECENT_FEATURES
        first = pd.Timestamp("2014-06-01")
        starts = first.value + np.array([0, 7200, 14400]) * SECOND
        ends = starts + 3600 * SECOND
        events = pd.DataFrame({
            "station_id": [1, 1],
            "prediction_time": pd.to_datetime(first.value + np.array([3600, 10800]) * SECOND),
            "duration_available_at": pd.to_datetime(first.value + np.array([7200, 14400]) * SECOND),
            "long_available_at": pd.to_datetime(first.value + np.array([7200, 14400]) * SECOND),
            "duration_hours": [1., 1.], "target_long": [False, False],
        })
        prepared = PreparedData({1: (starts, ends)}, pd.DataFrame(), None, None, None,
                                first, first, first, first, None)
        before = add_exact_features(events, prepared)
        assert before.loc[0, "activity_trailing_15m"] == 1
        assert before.loc[0, "mean_finished_duration_15m"] == 3600
        starts[-1] += 1800 * SECOND
        ends[-1] += 1800 * SECOND
        after = add_exact_features(events, prepared)
        pd.testing.assert_frame_equal(before[RECENT_FEATURES], after[RECENT_FEATURES])

    def test_empty_validation_reports_unknown_metrics(self):
        prepared = PreparedData({}, pd.DataFrame(), np.array([]), np.array([]),
            np.array([]), pd.Timestamp("2014-10-01"), pd.Timestamp("2014-11-01"),
            pd.Timestamp("2014-06-01"), pd.Timestamp("2014-11-30"), None)
        events = pd.DataFrame({
            "prediction_time": pd.to_datetime(["2014-09-01"]),
            "duration_available_at": pd.to_datetime(["2014-09-02"]),
            "long_available_at": pd.to_datetime(["2014-09-01 03:00"]),
        })
        metrics, rows = evaluate(events, prepared, {"baseline_duration": 1.}, PipelineConfig(), "validation")
        assert rows.empty and metrics["candidates"] == 0
        assert np.isnan(metrics["ap"]) and np.isnan(metrics["mae_hours"])

    def test_features_do_not_use_unfinished_window_or_future_recovery(self):
        first = pd.Timestamp("2014-06-01")
        last = first + pd.Timedelta(days=42)
        starts, ends = [], []
        for day in pd.date_range(first, last, inclusive="left"):
            for _ in range(3):
                starts.extend([day.value, (day + pd.Timedelta(hours=9, minutes=42, seconds=50)).value])
                ends.extend([(day + pd.Timedelta(hours=9, minutes=7, seconds=20)).value, (day + pd.Timedelta(days=1)).value])
        starts, ends = np.array(starts), np.array(ends)
        edges = np.arange(first.value, last.value + 1, 900 * SECOND)
        prepared = PreparedData({1: (starts, ends)}, pd.DataFrame(), edges,
            np.ones(len(edges) - 1, dtype=bool), np.full(len(edges) - 1, 100),
            first + pd.Timedelta(days=30), first + pd.Timedelta(days=36), first, last, None)
        config = PipelineConfig()
        before, _ = build_events(prepared, config)
        event_time = last - pd.Timedelta(days=1) + pd.Timedelta(hours=9, minutes=7, seconds=20)
        original_recovery = last - pd.Timedelta(days=1) + pd.Timedelta(hours=9, minutes=42, seconds=50)
        starts[starts == original_recovery.value] = (event_time + pd.Timedelta(seconds=40)).value
        after, _ = build_events(prepared, config)
        a = before.loc[before.prediction_time.eq(event_time)].iloc[0]
        b = after.loc[after.prediction_time.eq(event_time)].iloc[0]
        from station_downtime.pipeline import FEATURES
        pd.testing.assert_series_equal(a[FEATURES], b[FEATURES])
        assert a.feature_cutoff == event_time.floor("15min")
        assert np.isclose(a.duration_hours, 35.5 / 60)
        assert np.isclose(b.duration_hours, 40 / 3600)

    def test_exact_gaps_merge_overlaps_touching_and_ignore_zero_duration(self):
        starts = np.array([0, 5, 20, 35, 40]) * SECOND
        ends = np.array([10, 20, 30, 35, 50]) * SECOND
        begin, finish, censored = exact_zero_gaps(starts, ends, 0, 60 * SECOND)
        np.testing.assert_array_equal(begin / SECOND, [30, 50])
        np.testing.assert_array_equal(finish / SECOND, [40, 60])
        np.testing.assert_array_equal(censored, [False, True])
        # Окончания не округляются до 15-минутных границ.
        assert begin[0] == 30 * SECOND


    def test_overlap_load_and_zero_gaps_are_consistent(self):
        starts = np.array([0, 5]) * SECOND
        ends = np.array([10, 15]) * SECOND
        edges = np.array([0, 10, 20]) * SECOND
        np.testing.assert_allclose(mean_activity(starts, ends, edges), [1.5, .5])
        begin, finish, _ = exact_zero_gaps(starts, ends, 0, 20 * SECOND)
        assert (begin[0], finish[0]) == (15 * SECOND, 20 * SECOND)


    def test_network_uncertainty_censors_without_inventing_recovery(self):
        edges = np.arange(0, 51, 10) * SECOND
        begin = np.array([5, 15, 30]) * SECOND
        finish = np.array([45, 25, 45]) * SECOND
        end, censored = censor_at_network_gaps(
            begin, finish, np.zeros(3, dtype=bool), edges,
            np.array([True, False, True, True, True]),
        )
        np.testing.assert_array_equal(end / SECOND, [10, 15, 45])
        np.testing.assert_array_equal(censored, [True, True, False])


    def test_day_type_reference_ignores_today_and_future(self):
        days = pd.date_range("2014-06-01", periods=42)
        weekend = days.dayofweek >= 5
        values = np.repeat(np.where(weekend, 2., 10.), 96)
        reference = historical_reference(values, 96, weekend)
        changed = values.copy()
        changed[35 * 96:] = 999
        future_changed = historical_reference(changed, 96, weekend)
        assert reference[35 * 96] == 2
        assert future_changed[35 * 96] == reference[35 * 96]
        assert np.isnan(reference[7 * 96])


    def test_history_uses_only_labels_known_before_prediction(self):
        events = pd.DataFrame({
            "station_id": [1, 1, 1],
            "prediction_time": pd.to_datetime(["2014-06-01 01:00", "2014-06-01 03:00", "2014-06-01 04:00"]),
            "duration_available_at": pd.to_datetime(["2014-06-01 03:00", "2014-06-01 05:00", "2014-06-01 06:00"]),
            "long_available_at": pd.to_datetime(["2014-06-01 03:00", "2014-06-01 05:00", "2014-06-01 06:00"]),
            "duration_hours": [2., 2., 2.], "target_long": [False, True, True],
        })
        result = add_causal_history(events)
        assert np.isnan(result.loc[0, "past_event_count"])
        assert np.isnan(result.loc[1, "past_event_count"])
        assert result.loc[2, "past_event_count"] == 1
        events.loc[2, "duration_hours"] = 10000
        changed = add_causal_history(events)
        pd.testing.assert_series_equal(result.past_event_count, changed.past_event_count)
        pd.testing.assert_series_equal(result.past_duration_median, changed.past_duration_median)


    def test_invalid_user_parameters_are_rejected(self):
        for settings in [
            {"feature_window_minutes": 7}, {"feature_window_minutes": 15.0}, {"long_downtime_hours": 0},
            {"long_downtime_hours": float("nan")}, {"alert_threshold": 1.5},
        ]:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                PipelineConfig(**settings)
