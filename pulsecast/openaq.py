"""Optional: pull recent PM2.5 from the OpenAQ v3 API instead of the shipped CPCB file.

    python -m pulsecast.openaq --years 2      # needs OPENAQ_API_KEY in .env (free at openaq.org)
    PULSECAST_RAW_CSV=data/raw/openaq_pm25.csv python run_pipeline.py

For each city it finds PM2.5 sensors within 25 km of the centre, downloads each
sensor's daily averages, and averages the sensors per day. Output has the same
columns as the CPCB file (city, date, pm25), so the rest of the pipeline is unchanged.

NOTE: written against the OpenAQ v3 docs but not yet run against the live API
(no key was available when this was built). Check the printed counts on first use.
"""
from __future__ import annotations

import argparse
import time
from datetime import date, timedelta

import pandas as pd
import requests

from . import config

BASE = "https://api.openaq.org/v3"
PM25_PARAMETER_ID = 2
CITY_CENTRES = {
    "Delhi": (28.6139, 77.2090),
    "Lucknow": (26.8467, 80.9462),
    "Chennai": (13.0827, 80.2707),
    "Hyderabad": (17.3850, 78.4867),
    "Bengaluru": (12.9716, 77.5946),
}


def _get(path: str, params: dict) -> dict:
    if not config.OPENAQ_API_KEY:
        raise SystemExit("Set OPENAQ_API_KEY in .env first (free key from openaq.org).")
    for attempt in range(4):
        r = requests.get(f"{BASE}{path}", params=params, headers={"X-API-Key": config.OPENAQ_API_KEY}, timeout=60)
        if r.status_code == 429:  # rate limited: back off and retry
            time.sleep(2 ** attempt * 5)
            continue
        r.raise_for_status()
        return r.json()
    r.raise_for_status()
    return {}


def pm25_sensors(lat: float, lon: float, max_sensors: int = 8) -> list[int]:
    data = _get("/locations", {"coordinates": f"{lat},{lon}", "radius": 25000, "parameters_id": PM25_PARAMETER_ID, "limit": 100})
    ids = [s["id"] for loc in data.get("results", []) for s in loc.get("sensors", []) if s["parameter"]["id"] == PM25_PARAMETER_ID]
    return ids[:max_sensors]


def sensor_daily(sensor_id: int, start: date, end: date) -> pd.DataFrame:
    rows, page = [], 1
    while True:
        data = _get(f"/sensors/{sensor_id}/measurements/daily",
                    {"date_from": start.isoformat(), "date_to": end.isoformat(), "limit": 1000, "page": page})
        results = data.get("results", [])
        rows += [{"date": r["period"]["datetimeFrom"]["local"][:10], "pm25": r["value"]} for r in results]
        if len(results) < 1000:
            break
        page += 1
    return pd.DataFrame(rows, columns=["date", "pm25"])


def run(years: int = 2) -> pd.DataFrame:
    end = date.today()
    start = end - timedelta(days=365 * years)
    frames = []
    for city, (lat, lon) in CITY_CENTRES.items():
        sensors = pm25_sensors(lat, lon)
        per_sensor = [sensor_daily(s, start, end) for s in sensors]
        df = pd.concat(per_sensor, ignore_index=True) if per_sensor else pd.DataFrame(columns=["date", "pm25"])
        df = df[(df.pm25 >= 0) & (df.pm25 < 1000)]
        daily = df.groupby("date", as_index=False).pm25.mean().assign(city=city)
        print(f"[openaq] {city}: {len(sensors)} sensors, {len(daily)} days")
        frames.append(daily)
    out = pd.concat(frames, ignore_index=True)[["city", "date", "pm25"]]
    path = config.DATA_DIR / "raw" / "openaq_pm25.csv"
    out.to_csv(path, index=False)
    print(f"[openaq] wrote {len(out)} rows to {path}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, default=2)
    run(ap.parse_args().years)
