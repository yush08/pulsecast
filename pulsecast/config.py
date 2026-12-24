"""Central settings. Everything that might change lives here or in .env."""
from __future__ import annotations

import os
from pathlib import Path

try:  # python-dotenv is optional; plain environment variables also work
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_CSV = Path(os.getenv("PULSECAST_RAW_CSV", DATA_DIR / "raw" / "cpcb_city_day_pm25_5cities.csv"))
DB_PATH = Path(os.getenv("PULSECAST_DB", DATA_DIR / "pulsecast.duckdb"))
IMG_DIR = ROOT / "docs" / "img"
REPORTS_DIR = ROOT / "reports"

CITIES = ["Delhi", "Lucknow", "Chennai", "Hyderabad", "Bengaluru"]

# Forecast settings
FORECAST_DAYS = 30        # how far ahead the stored forecast goes
BACKTEST_HORIZON = 7      # each backtest window predicts 7 days ahead
# Scored period. 2019 is the last full normal year in the CPCB file; with newer data
# (e.g. OpenAQ) set these in .env to the most recent full year you have.
BACKTEST_START = os.getenv("BACKTEST_START", "2019-01-01")
BACKTEST_END = os.getenv("BACKTEST_END", "2019-12-31")
BACKTEST_STEP_DAYS = 14   # a new forecast origin every 2 weeks

# The 2020 national lockdown pushed PM2.5 far below normal. Prophet treats it as a
# one-off "holiday" so it doesn't drag the trend down.
LOCKDOWN_START = "2020-03-25"
LOCKDOWN_END = "2020-05-31"

# CPCB AQI sub-index bands for 24-hour PM2.5 (µg/m³)
PM25_BANDS = [
    (30, "Good"),
    (60, "Satisfactory"),
    (90, "Moderate"),
    (120, "Poor"),
    (250, "Very Poor"),
    (float("inf"), "Severe"),
]

# LLM agent
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
CLAUDE_FALLBACKS = os.getenv("CLAUDE_FALLBACKS", "default").strip().lower()  # "default" or "off"
AGENT_MAX_TURNS = int(os.getenv("AGENT_MAX_TURNS", "8"))

# Optional live data
OPENAQ_API_KEY = os.getenv("OPENAQ_API_KEY", "")


def pm25_category(value: float) -> str:
    """Map a PM2.5 value to its CPCB band name."""
    for upper, name in PM25_BANDS:
        if value <= upper:
            return name
    return "Severe"
