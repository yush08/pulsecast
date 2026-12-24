"""Tests the OpenAQ loader against replies shaped like the v3 API, so no key or network is needed."""
from datetime import date, timedelta

import pandas as pd
import pytest

from pulsecast import config, openaq

TODAY = date(2026, 12, 24)


def when(day):
    return {"utc": f"{day}T00:00:00Z", "local": f"{day}T05:30:00+05:30"}


def station(sensor, first="2018-02-01", last="2026-12-23", parameter=2, distance=100.0):
    return {"datetimeFirst": when(first), "datetimeLast": when(last), "distance": distance,
            "sensors": [{"id": sensor, "parameter": {"id": parameter}}]}


def reading(day, value, coverage=100.0):
    return {"value": value, "period": {"datetimeFrom": when(day)}, "coverage": {"percentCoverage": coverage}}


class Reply:
    def __init__(self, status=200, results=(), headers=None):
        self.status_code, self.headers, self._results = status, headers or {}, list(results)

    def raise_for_status(self):
        assert self.status_code < 400

    def json(self):
        return {"results": self._results}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(config, "OPENAQ_API_KEY", "test-key")
    monkeypatch.setattr(openaq.time, "sleep", lambda s: None)


def test_picks_active_pm25_stations_with_the_longest_history():
    locations = [station(1, first="2025-02-01"), station(2), station(3, last="2022-10-01"), station(4, parameter=1),
                 {"sensors": [{"id": 5, "parameter": {"id": 2}}], "datetimeFirst": None, "datetimeLast": None}]
    assert openaq.pick_sensors(locations, TODAY) == [2, 1]


def test_daily_readings_are_filtered_and_paged(monkeypatch):
    calls = []
    bad = [reading("2026-01-02", None), reading("2026-01-03", -5), reading("2026-01-04", 50, coverage=10), reading("2020-01-01", 50)]
    pages = [Reply(results=[reading("2026-01-01", 40)] * 1000), Reply(results=[reading("2026-01-05", 60), *bad])]

    def get(url, params, headers, timeout):
        calls.append((url, params))
        return pages.pop(0)

    monkeypatch.setattr(openaq.requests, "get", get)
    df = openaq.sensor_daily(7, date(2026, 1, 1), date(2026, 12, 23))
    assert df.pm25.tolist() == [40, 60]
    assert calls[0][0].endswith("/sensors/7/days") and calls[0][1]["date_from"] == "2026-01-01" and calls[1][1]["page"] == 2


def test_a_day_needs_half_the_stations():
    readings = pd.DataFrame({"sensor": [1, 2, 3, 1], "date": [date(2026, 1, 1)] * 3 + [date(2026, 1, 2)], "pm25": [10.0, 20, 30, 500]})
    daily = openaq.city_daily(readings, n_stations=4)
    assert daily.date.tolist() == [date(2026, 1, 1)] and daily.pm25.tolist() == [20]


def test_retries_when_rate_limited_and_explains_a_bad_key(monkeypatch):
    replies = [Reply(429, headers={"x-ratelimit-reset": "3"}), Reply(503), Reply(results=[1])]
    monkeypatch.setattr(openaq.requests, "get", lambda *a, **k: replies.pop(0))
    assert openaq._get("/locations", {}) == {"results": [1]}
    monkeypatch.setattr(openaq.requests, "get", lambda *a, **k: Reply(401))
    with pytest.raises(SystemExit, match="rejected the API key"):
        openaq._get("/locations", {})


def test_a_failed_download_keeps_the_old_file(monkeypatch, tmp_path):
    path = tmp_path / "openaq_pm25.csv"
    path.write_text("old")
    monkeypatch.setattr(config, "LIVE_CSV", path)
    monkeypatch.setattr(openaq, "city_sensors", lambda lat, lon, today: [1])
    days = 400

    def daily(sensor, start, end):
        return pd.DataFrame({"sensor": 1, "date": [end - timedelta(days=i) for i in range(days)], "pm25": 50.0})

    monkeypatch.setattr(openaq, "sensor_daily", daily)
    days = 30
    with pytest.raises(SystemExit, match="nothing was changed"):
        openaq.run()
    assert path.read_text() == "old"
    days = 400
    openaq.run()
    assert set(pd.read_csv(path).city) == set(config.CITIES)
