"""Проверки почасовых расчётов и временной доступности признаков."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from src.hourly import (
    AGE_STEP,
    HOURS_PER_DAY,
    N_AGE_GROUPS,
    SECONDS_PER_HOUR,
    build_hourly_features,
    prepare_hourly_events,
)


@pytest.fixture
def session_history(monkeypatch):
    """Создаёт журнал двух станций с точными границами и пересечениями."""
    start = pd.Timestamp("2014-06-01")
    end = pd.Timestamp("2014-12-01")
    days = pd.date_range(start, end, inclusive="left", freq="D")
    rng = np.random.default_rng(42)
    records = []
    for station_id in (1, 2):
        boundary_sessions = [
            (start - pd.Timedelta(hours=2), 10_800),
            (start, 0),
            (start + pd.Timedelta(hours=1), 3600),
            (pd.Timestamp("2014-11-01") - pd.Timedelta(minutes=20), 5400),
        ]
        for timestamp, duration in boundary_sessions:
            records.append(
                (station_id, timestamp, timestamp + pd.Timedelta(seconds=duration))
            )
        for _ in range(500):
            timestamp = start + pd.Timedelta(
                seconds=int(rng.integers(0, (end - start).total_seconds()))
            )
            duration = int(rng.integers(0, 20_000))
            records.append(
                (station_id, timestamp, timestamp + pd.Timedelta(seconds=duration))
            )
    sessions = pd.DataFrame(
        records, columns=["station_id", "start_time", "end_time"]
    )

    def read_sessions(path, columns, filters):
        """Имитирует фильтрацию журнала по времени начала."""
        cutoff = filters[0][2]
        return sessions.loc[sessions.start_time < cutoff, columns].copy()

    monkeypatch.setattr(pd, "read_parquet", read_sessions)
    return sessions, days, end


def test_hourly_events_match_direct_count(session_history):
    """Сверяет активность, открытые сессии, начала и окончания с журналом."""
    sessions, days, end = session_history
    result = prepare_hourly_events(Path("synthetic"), days, end)
    rng = np.random.default_rng(42)
    boundary = days.get_loc(pd.Timestamp("2014-11-01")) * HOURS_PER_DAY
    sample = [0, 1, 2, 24, boundary, *rng.integers(0, len(days) * 24, 100)]
    for position, station_id in enumerate(result.station_ids):
        rows = sessions.loc[sessions.station_id == station_id]
        for hour in sample:
            timestamp = days[0] + pd.Timedelta(hours=int(hour))
            stop = timestamp + pd.Timedelta(hours=1)
            seconds = (
                rows.end_time.clip(upper=stop)
                - rows.start_time.clip(lower=timestamp)
            ).dt.total_seconds().clip(lower=0).sum()
            np.testing.assert_allclose(
                result.load[position].ravel()[hour], seconds / SECONDS_PER_HOUR
            )
            opened = rows.loc[
                (rows.start_time < timestamp) & (rows.end_time >= timestamp)
            ]
            ages = (timestamp - opened.start_time).dt.total_seconds().to_numpy(int)
            groups = np.minimum((ages - 1) // AGE_STEP, N_AGE_GROUPS - 1)
            np.testing.assert_array_equal(
                result.states[position].reshape(-1, N_AGE_GROUPS)[hour],
                np.bincount(groups, minlength=N_AGE_GROUPS),
            )
            assert result.n_starts[position].ravel()[hour] == (
                (rows.start_time >= timestamp) & (rows.start_time < stop)
            ).sum()
            assert result.n_ends[position].ravel()[hour] == (
                (rows.end_time >= timestamp) & (rows.end_time < stop)
            ).sum()


def test_hourly_features_do_not_depend_on_future(session_history):
    """Проверяет все признаки при удалении событий после момента прогноза."""
    _, days, end = session_history
    left = days.get_loc(pd.Timestamp("2014-11-01"))
    right = len(days)

    def features(until: pd.Timestamp) -> np.ndarray:
        data = prepare_hourly_events(Path("synthetic"), days, until)
        counts = data.states.sum(axis=(0, 2), dtype=np.int64)
        matrix, _ = build_hourly_features(
            data, days, counts, left, right, window_days=30, alpha=20
        )
        return matrix

    full = features(end)
    for hour in (0, 1, 12, 24, 100, 719):
        timestamp = days[left] + pd.Timedelta(hours=hour)
        prefix = features(timestamp)
        positions = [hour, (right - left) * HOURS_PER_DAY + hour]
        np.testing.assert_array_equal(prefix[positions], full[positions])


def test_station_replay_matches_network(session_history, tmp_path):
    """Восстанавливает модель и сверяет прогноз станции с общим расчётом."""
    from src.hourly import HOURLY_FEATURE_NAMES, HOURLY_REFERENCE, fixed_rules
    from src.solution import replay_station_hourly

    lightgbm = pytest.importorskip("lightgbm")
    _, days, end = session_history
    data = prepare_hourly_events(Path("synthetic"), days, end)
    counts = data.states.sum(axis=(0, 2), dtype=np.int64)
    left = days.get_loc(pd.Timestamp("2014-11-01"))
    train_left = days.get_loc(pd.Timestamp("2014-10-01"))
    train_x, train_y = build_hourly_features(
        data, days, counts, train_left, left, window_days=30, alpha=20
    )
    x, _ = build_hourly_features(
        data, days, counts, left, len(days), window_days=30, alpha=20
    )
    protocol = {
        "hourly_columns": list(HOURLY_FEATURE_NAMES),
        "final_test_start": "2014-11-01",
        "final_test_end": "2014-12-01",
        "hourly_window_days": 30,
        "smoothing": 20,
    }
    for method, width in (("LightGBM, 12", 12), ("LightGBM, 28", 28),
                          ("Поправка, 28", 28), (HOURLY_REFERENCE, 0)):
        protocol["hourly_choice"] = method
        if width:
            y = train_y.copy()
            if method == "Поправка, 28":
                y -= fixed_rules(train_x)[HOURLY_REFERENCE]
            model = lightgbm.LGBMRegressor(n_estimators=5, n_jobs=1, verbosity=-1)
            model.fit(train_x[:, :width], y,
                      feature_name=list(HOURLY_FEATURE_NAMES[:width]))
            model.booster_.save_model(str(tmp_path / "hourly_november.txt"))
            expected = model.booster_.predict(x[:, :width], num_threads=1)
            if method == "Поправка, 28":
                expected += fixed_rules(x)[HOURLY_REFERENCE]
            expected = expected.clip(min=0)
        else:
            expected = fixed_rules(x)[HOURLY_REFERENCE]
        expected = expected.reshape(len(data.station_ids), -1, 24)
        for position, station_id in enumerate(data.station_ids):
            actual = replay_station_hourly(
                data, days, station_id, protocol, tmp_path, n_threads=1
            )
            np.testing.assert_array_equal(actual, expected[position])
