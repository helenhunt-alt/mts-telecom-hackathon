"""Проверки суточной карточки и непрерывных превышений."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from src.hourly import historical_profile, prepare_hourly_events
from src.station_report import daily_episodes, station_report


@pytest.fixture
def report_inputs(monkeypatch):
    """Создаёт две станции, нулевую историю и пересекающиеся сессии."""
    days = pd.date_range("2014-06-01", "2014-11-30", freq="D")
    date = pd.Timestamp("2014-10-26")
    rows = [
        (1, "A", "2014-06-01 00:00", "2014-06-01 00:00"),
        (2, "B", "2014-06-01 00:00", "2014-06-01 00:00"),
        (1, "A", "2014-10-26 08:30", "2014-10-26 10:30"),
        (1, "A", "2014-10-26 09:00", "2014-10-26 10:00"),
        (1, "B", "2014-10-26 09:15", "2014-10-26 09:45"),
    ]
    sessions = pd.DataFrame(
        rows, columns=["station_id", "device_id", "start_time", "end_time"]
    )
    for name in ("start_time", "end_time"):
        sessions[name] = pd.to_datetime(sessions[name])

    def read_sessions(path, columns, filters):
        mask = pd.Series(True, index=sessions.index)
        for name, op, value in filters:
            if op == "<":
                mask &= sessions[name].lt(value)
            elif op == ">=":
                mask &= sessions[name].ge(value)
            elif op == "=":
                mask &= sessions[name].eq(value)
            else:
                raise ValueError(op)
        return sessions.loc[mask, columns].copy()

    monkeypatch.setattr(pd, "read_parquet", read_sessions)
    data = prepare_hourly_events(Path("synthetic"), days, days[-1] + pd.Timedelta(days=1))
    coordinates = pd.DataFrame(
        {"latitude": [31.2, 31.201], "longitude": [121.5, 121.501]},
        index=[1, 2],
    )
    left = days.get_loc(date.replace(day=1))
    profile = historical_profile(
        data.load, data.first_known_hour, (days.dayofweek >= 5).astype(int),
        left, left + 31, window_days=30, alpha=20,
    )
    predictions = pd.DataFrame({
        "station_id": 1,
        "interval_start": pd.date_range(days[left], periods=31 * 24, freq="h"),
        "history_cutoff": days[left],
        "baseline": profile[0].ravel(),
        "candidate": profile[0].ravel() + 0.1,
        "selected": profile[0].ravel(),
    })
    return date, {
        "data": data,
        "days": days,
        "data_path": Path("synthetic"),
        "monthly_predictions": predictions,
        "coordinates": coordinates,
        "primary_baseline": "historical_day_type_hour_shrink_30d",
        "selected_monthly": "historical_day_type_hour_shrink_30d",
    }


def test_station_day_and_episodes(report_inputs):
    """Сохраняет независимые показатели сессий, устройств и эпизодов."""
    date, kwargs = report_inputs
    forecast = np.arange(24, dtype=float)
    result = station_report(1, date, hourly_forecast=forecast, **kwargs)
    row = result.loc[date + pd.Timedelta(hours=9)]
    assert row["Факт"] == 2.5
    assert row["Пик"] == 3
    assert row["Сессия-секунды"] == 9000
    assert row["Устройств"] == 2
    assert row["Открыто перед часом"] == 1
    assert row["Начал"] == 2
    assert row["Соседей"] == 1
    assert result["P10"].eq(result["P90"]).all()
    np.testing.assert_array_equal(result["Прогноз на час"], forecast)
    episodes = daily_episodes(result)
    assert episodes["Часов"].tolist() == [3]
    assert episodes["Начало"].iloc[0] == date + pd.Timedelta(hours=8)
    assert episodes["Конец"].iloc[0] == date + pd.Timedelta(hours=11)


def test_gap_and_disabled_hourly_forecast(report_inputs):
    """Разрыв регистрации оставляет оценку превышения неопределённой."""
    _, kwargs = report_inputs
    result = station_report(1, "2014-10-12", **kwargs)
    assert result["Выше P90"].isna().all()
    assert result["Часов подряд за день"].isna().all()
    assert result["Прогноз на час"].isna().all()
    assert daily_episodes(result).empty
