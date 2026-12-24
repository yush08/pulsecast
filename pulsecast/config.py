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
# "sample": the CPCB file in the repo (2015-2020). "live": recent readings from OpenAQ (see openaq.py).
# Live results go to data/live/, so they never overwrite the figures the README quotes.
DATA_MODE = os.getenv("PULSECAST_DATA", "sample").strip().lower()
if DATA_MODE not in ("sample", "live"):
    raise ValueError(f"PULSECAST_DATA must be 'sample' or 'live', not '{DATA_MODE}'")
LIVE = DATA_MODE == "live"
LIVE_DIR = DATA_DIR / "live"
LIVE_CSV = LIVE_DIR / "openaq_pm25.csv"
RAW_CSV = Path(os.getenv("PULSECAST_RAW_CSV", LIVE_CSV if LIVE else DATA_DIR / "raw" / "cpcb_city_day_pm25_5cities.csv"))
DB_PATH = Path(os.getenv("PULSECAST_DB", LIVE_DIR / "pulsecast.duckdb" if LIVE else DATA_DIR / "pulsecast.duckdb"))
IMG_DIR = LIVE_DIR / "img" if LIVE else ROOT / "docs" / "img"
REPORTS_DIR = LIVE_DIR / "reports" if LIVE else ROOT / "reports"

CITIES = ["Delhi", "Lucknow", "Chennai", "Hyderabad", "Bengaluru"]

# Forecast settings
FORECAST_DAYS = 30        # how far ahead the stored forecast goes
BACKTEST_HORIZON = 7      # each backtest window predicts 7 days ahead
# Scored period. 2019 is the last full normal year in the CPCB file. Empty means "the most
# recent 12 months", which is what live data uses.
BACKTEST_START = os.getenv("BACKTEST_START", "" if LIVE else "2019-01-01")
BACKTEST_END = os.getenv("BACKTEST_END", "" if LIVE else "2019-12-31")
BACKTEST_STEP_DAYS = 14   # a new forecast origin every 2 weeks

# Errors are reported by season too, because winter air is dirtier, more erratic and harder to forecast
WINTER_MONTHS = (11, 12, 1, 2)
WINTER, REST_OF_YEAR = "Winter (Nov-Feb)", "Rest of year (Mar-Oct)"


def season(day) -> str:
    return WINTER if day.month in WINTER_MONTHS else REST_OF_YEAR


# Bad-air alerts: the chance that a day's PM2.5 lands in CPCB's Poor band or worse.
# 40% was chosen on 2018 data, where it caught 85% of Poor days and 81% of its alerts were right.
ALERT_LEVEL = 90          # µg/m³; above this is "Poor", "Very Poor" or "Severe"
ALERT_CHANCE = 0.40
ALERT_DAYS = 7            # chances are only tested 7 days ahead, so none are given beyond that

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
if ANTHROPIC_API_KEY.startswith("your-"):  # the placeholder from .env.example
    ANTHROPIC_API_KEY = ""
# "claude" or "ollama" (a free local model). Unset: Claude if there's a key, otherwise Ollama.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "").strip().lower() or ("claude" if ANTHROPIC_API_KEY else "ollama")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")
CLAUDE_FALLBACKS = os.getenv("CLAUDE_FALLBACKS", "default").strip().lower()  # "default" or "off"
OLLAMA_HOST = os.getenv("PULSECAST_OLLAMA_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5")  # must support tool calling
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))  # fits an 8 GB GPU with qwen3.5
# Without thinking, qwen3.5 skips the tools and invents numbers. "off" is only for models that can't think.
OLLAMA_THINK = os.getenv("OLLAMA_THINK", "on").strip().lower() != "off"
AGENT_MAX_TURNS = int(os.getenv("AGENT_MAX_TURNS", "8"))

# Shown in the dashboard and told to the agent
DATA_SOURCE = (
    "OpenAQ, daily means averaged over official stations within 25 km of each city centre"
    if LIVE
    else "CPCB daily city averages via the Kaggle 'Air Quality Data in India 2015-2020' dataset"
)

# Optional live data
OPENAQ_API_KEY = os.getenv("OPENAQ_API_KEY", "").strip()
if OPENAQ_API_KEY.startswith("your-"):  # the placeholder from .env.example
    OPENAQ_API_KEY = ""


def pm25_category(value: float) -> str:
    """Map a PM2.5 value to its CPCB band name."""
    for upper, name in PM25_BANDS:
        if value <= upper:
            return name
    return "Severe"
