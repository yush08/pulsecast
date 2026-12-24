"""Live data: download recent PM2.5 from the OpenAQ v3 API.

    1. Get a free key at https://explore.openaq.org/register and put it in .env as OPENAQ_API_KEY
    2. Set PULSECAST_DATA=live in .env
    3. python run_pipeline.py --refresh

For each city: find official monitoring stations within 25 km of the centre that are still
reporting, download each one's daily means, and average the stations per day. The output has
the same columns as the CPCB file (city, date, pm25), so the rest of the pipeline is unchanged.

What to know about the data:
  - Most of the Delhi stations checked have nothing from about mid-2022 to early 2025. Longer gaps
    stay empty (see clean.py). History from 2018 is included so the model sees several winters.
  - A day counts only if at least half of the city's stations reported. Otherwise the city's level
    would jump whenever the mix of stations changed.
"""
from __future__ import annotations

import argparse
import math
import time
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import requests

from . import config

BASE = "https://api.openaq.org/v3"
PM25_PARAMETER_ID = 2
HISTORY_START = date(2018, 1, 1)
MAX_STATIONS = 12         # per city
ACTIVE_WITHIN_DAYS = 14   # skip stations that have stopped reporting
MIN_DAY_COVERAGE = 50     # % of the day a station must have measured
MIN_CITY_DAYS = 365       # fewer than this can't support a yearly pattern
IST = timezone(timedelta(hours=5, minutes=30))
CITY_CENTRES = {
    "Delhi": (28.6139, 77.2090),
    "Lucknow": (26.8467, 80.9462),
    "Chennai": (13.0827, 80.2707),
    "Hyderabad": (17.3850, 78.4867),
    "Bengaluru": (12.9716, 77.5946),
}


def _wait_seconds(headers, default: float) -> float:
    try:
        return min(max(float(headers.get("x-ratelimit-reset", default)), 1), 120)
    except ValueError:
        return default


def _get(path: str, params: dict) -> dict:
    if not config.OPENAQ_API_KEY:
        raise SystemExit("Set OPENAQ_API_KEY in .env first (free key: https://explore.openaq.org/register).")
    problem = ""
    for attempt in range(5):
        backoff = 2 ** attempt * 2
        try:
            r = requests.get(f"{BASE}{path}", params=params, headers={"X-API-Key": config.OPENAQ_API_KEY}, timeout=60)
        except (requests.ConnectionError, requests.Timeout) as exc:
            problem = type(exc).__name__
            time.sleep(backoff)
            continue
        if r.status_code in (401, 403):
            raise SystemExit("OpenAQ rejected the API key. Check OPENAQ_API_KEY in .env.")
        if r.status_code == 429:
            problem = "rate limited"
            time.sleep(_wait_seconds(r.headers, 60))
            continue
        if r.status_code >= 500:
            problem = f"server error {r.status_code}"
            time.sleep(backoff)
            continue
        r.raise_for_status()
        if r.headers.get("x-ratelimit-remaining") == "0":
            time.sleep(_wait_seconds(r.headers, 60))  # wait now rather than be refused next time
        return r.json()
    raise SystemExit(f"OpenAQ didn't answer {path} after 5 tries ({problem}). Nothing was changed; try again later.")


def _day(value: dict | None) -> date | None:
    """The local calendar day of an OpenAQ {'utc': ..., 'local': ...} timestamp."""
    return date.fromisoformat(value["local"][:10]) if value and value.get("local") else None


def pick_sensors(locations: list[dict], today: date) -> list[int]:
    """One PM2.5 sensor per station still reporting, longest history first."""
    stations = []
    for loc in locations:
        first, last = _day(loc.get("datetimeFirst")), _day(loc.get("datetimeLast"))
        sensors = [s["id"] for s in loc.get("sensors", []) if s["parameter"]["id"] == PM25_PARAMETER_ID]
        if not sensors or first is None or last is None or (today - last).days > ACTIVE_WITHIN_DAYS:
            continue
        stations.append((max(first, HISTORY_START), loc.get("distance") or 0, max(sensors)))
    return [sensor for _, _, sensor in sorted(stations)[:MAX_STATIONS]]


def city_sensors(lat: float, lon: float, today: date) -> list[int]:
    data = _get("/locations", {"coordinates": f"{lat},{lon}", "radius": 25000, "parameters_id": PM25_PARAMETER_ID,
                               "monitor": "true", "mobile": "false", "limit": 1000})
    return pick_sensors(data.get("results", []), today)


def sensor_daily(sensor_id: int, start: date, end: date) -> pd.DataFrame:
    rows, page = [], 1
    while True:
        results = _get(f"/sensors/{sensor_id}/days",
                       {"date_from": start.isoformat(), "date_to": end.isoformat(), "limit": 1000, "page": page}).get("results", [])
        for r in results:
            day = _day((r.get("period") or {}).get("datetimeFrom"))
            coverage = (r.get("coverage") or {}).get("percentCoverage")
            value = r.get("value")
            if day is None or value is None or not 0 < value <= 1000 or not start <= day <= end:
                continue
            if coverage is not None and coverage < MIN_DAY_COVERAGE:
                continue
            rows.append({"sensor": sensor_id, "date": day, "pm25": float(value)})
        if len(results) < 1000:
            break
        page += 1
    return pd.DataFrame(rows, columns=["sensor", "date", "pm25"]).drop_duplicates(["sensor", "date"])


def city_daily(readings: pd.DataFrame, n_stations: int) -> pd.DataFrame:
    """Average the stations per day, keeping only days when at least half of them reported."""
    days = readings.groupby("date").pm25.agg(["mean", "size"])
    days = days[days["size"] >= math.ceil(n_stations / 2)]
    return days["mean"].round(2).rename("pm25").reset_index()


def run(start: date = HISTORY_START) -> pd.DataFrame:
    today = datetime.now(IST).date()
    end = today - timedelta(days=1)  # today isn't finished yet
    frames, problems = [], []
    for city, (lat, lon) in CITY_CENTRES.items():
        sensors = city_sensors(lat, lon, today)
        if not sensors:
            problems.append(f"{city}: no active stations found")
            continue
        daily = city_daily(pd.concat([sensor_daily(s, start, end) for s in sensors], ignore_index=True), len(sensors))
        if len(daily) < MIN_CITY_DAYS:
            problems.append(f"{city}: only {len(daily)} usable days from {len(sensors)} stations")
            continue
        last = daily.date.max()
        late = f"  (warning: {(end - last).days} days behind)" if (end - last).days > 3 else ""
        print(f"[openaq] {city}: {len(sensors)} stations, {len(daily)} days, {daily.date.min()} to {last}{late}", flush=True)
        frames.append(daily.assign(city=city))
    if problems:
        raise SystemExit("[openaq] Not enough live data, so nothing was changed. " + "; ".join(problems))
    out = pd.concat(frames, ignore_index=True)[["city", "date", "pm25"]]
    path = config.LIVE_CSV
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    out.to_csv(tmp, index=False)
    tmp.replace(path)  # swap in only once the whole file is written
    print(f"[openaq] wrote {len(out)} rows to {path}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=date.fromisoformat, default=HISTORY_START, help="first day to download (YYYY-MM-DD)")
    run(ap.parse_args().start)
