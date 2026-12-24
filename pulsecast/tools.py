"""Step 4a: the tools the AI agent can call.

Each tool is a plain Python function that returns a small JSON-friendly dict.
The LLM never touches the database directly: it asks for a tool, we run the
function, and send the result back. TOOL_SPECS describes the tools to the model.
"""
from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd

from . import config, db

SQL_ROW_LIMIT = 200

SCHEMA_DOC = """Tables (DuckDB):
- pm25_daily(city VARCHAR, date DATE, pm25 DOUBLE, is_imputed BOOLEAN): cleaned daily mean PM2.5 in µg/m³. pm25 is NULL on days with no reading.
- pm25_raw(city, date, pm25): readings as published, before cleaning.
- forecasts(city, date, yhat, yhat_lower, yhat_upper, yearly_effect_pct, weekly_effect_pct, holiday_effect_pct, trend_level, category, model, trained_through): the stored 30-day forecast. yhat_lower/upper is an 80% interval.
- backtest_metrics(city, model, mae, rmse, mape, n, best_baseline_mae, skill_vs_best_baseline_pct): 7-day-ahead accuracy over 2019. city='ALL' is the overall row.
- backtest_predictions(city, origin, date, horizon_day, model, actual, predicted, is_imputed)."""


def _city(name: str) -> str:
    for c in config.CITIES:
        if c.lower() == str(name).strip().lower():
            return c
    raise ValueError(f"Unknown city '{name}'. PulseCast covers: {', '.join(config.CITIES)}.")


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]) or df[col].dtype == object:
            df[col] = df[col].astype(str).where(df[col].notna(), None)
    return json.loads(df.to_json(orient="records", double_precision=2, date_format="iso"))


# ---------------- tools ----------------

def list_cities() -> dict:
    con = db.connect_for_agent()
    hist = con.execute("SELECT city, min(date) AS first_day, max(date) AS last_day FROM pm25_daily WHERE pm25 IS NOT NULL GROUP BY city ORDER BY city").df()
    fc = con.execute("SELECT min(date), max(date) FROM forecasts").fetchone()
    con.close()
    return {
        "cities": _records(hist),
        "forecast_window": {"first_day": str(fc[0]), "last_day": str(fc[1])},
        "units": "µg/m³ (24-hour mean)",
        "cpcb_bands": [{"up_to": u if u != float("inf") else None, "category": n} for u, n in config.PM25_BANDS],
        "data_source": "CPCB daily city averages via the Kaggle 'Air Quality Data in India 2015-2020' dataset",
    }


def get_forecast(city: str, days: int = 7) -> dict:
    city = _city(city)
    days = max(1, min(int(days), config.FORECAST_DAYS))
    con = db.connect_for_agent()
    df = con.execute(
        "SELECT date, yhat, yhat_lower, yhat_upper, category FROM forecasts WHERE city = ? ORDER BY date LIMIT ?",
        [city, days],
    ).df()
    con.close()
    return {
        "city": city,
        "days": _records(df),
        "mean_pm25": round(float(df.yhat.mean()), 1),
        "note": "yhat is the forecast; yhat_lower..yhat_upper is an 80% interval.",
    }


def rank_cities(days: int = 7) -> dict:
    days = max(1, min(int(days), config.FORECAST_DAYS))
    con = db.connect_for_agent()
    df = con.execute(
        """WITH f AS (SELECT *, row_number() OVER (PARTITION BY city ORDER BY date) AS rn FROM forecasts)
           SELECT city, round(avg(yhat), 1) AS mean_pm25, round(max(yhat), 1) AS worst_day_pm25,
                  arg_max(date, yhat) AS worst_day, min(date) AS from_day, max(date) AS to_day
           FROM f WHERE rn <= ? GROUP BY city ORDER BY mean_pm25 DESC""",
        [days],
    ).df()
    con.close()
    df["category"] = df.mean_pm25.map(config.pm25_category)
    return {"days": days, "ranking_worst_first": _records(df)}


def explain_forecast(city: str, days: int = 7) -> dict:
    """Why is the forecast what it is? Breaks it into season, weekday, events and recent level."""
    city = _city(city)
    days = max(1, min(int(days), config.FORECAST_DAYS))
    con = db.connect_for_agent()
    fc = con.execute("SELECT * FROM forecasts WHERE city = ? ORDER BY date LIMIT ?", [city, days]).df()
    start, end = pd.Timestamp(fc.date.min()).date(), pd.Timestamp(fc.date.max()).date()
    # Same calendar window in earlier years (e.g. 2-8 July in 2015-2019), lockdown excluded
    typical = con.execute(
        f"""SELECT round(avg(pm25), 1) FROM pm25_daily
            WHERE city = ? AND pm25 IS NOT NULL AND year(date) < year(DATE '{start}')
              AND dayofyear(date) BETWEEN dayofyear(DATE '{start}') AND dayofyear(DATE '{end}')""",
        [city],
    ).fetchone()[0]
    recent = con.execute(
        "SELECT round(avg(pm25), 1), max(date) FROM (SELECT * FROM pm25_daily WHERE city = ? AND pm25 IS NOT NULL ORDER BY date DESC LIMIT 14)",
        [city],
    ).fetchone()
    acc = con.execute("SELECT mae, best_baseline_mae, skill_vs_best_baseline_pct FROM backtest_metrics WHERE city = ? AND model = 'prophet'", [city]).fetchone()
    con.close()
    return {
        "city": city,
        "window": {"from": str(start), "to": str(end)},
        "forecast_mean_pm25": round(float(fc.yhat.mean()), 1),
        "drivers": {
            "seasonal_effect_pct": round(float(fc.yearly_effect_pct.mean()), 1),
            "weekday_effect_pct_range": [round(float(fc.weekly_effect_pct.min()), 1), round(float(fc.weekly_effect_pct.max()), 1)],
            "holiday_or_event_effect_pct": round(float(fc.holiday_effect_pct.mean()), 1),
            "underlying_trend_level": round(float(fc.trend_level.mean()), 1),
        },
        "same_dates_in_past_years_mean_pm25": typical,
        "last_14_days_actual_mean_pm25": recent[0],
        "last_observed_day": str(recent[1]),
        "model_accuracy_7d": None if acc is None else {"mae": acc[0], "best_baseline_mae": acc[1], "skill_vs_best_baseline_pct": acc[2]},
        "how_to_read": "Effects are % changes vs the underlying trend level. Negative seasonal effect = this time of year is cleaner than average.",
    }


def get_model_accuracy(city: str = "ALL") -> dict:
    city = "ALL" if str(city).strip().upper() == "ALL" else _city(city)
    con = db.connect_for_agent()
    df = con.execute("SELECT model, mae, rmse, mape, n FROM backtest_metrics WHERE city = ? ORDER BY mae", [city]).df()
    con.close()
    return {
        "city": city,
        "test": "7-day-ahead forecasts from 26 origins across 2019; errors in µg/m³ (mape in %)",
        "models_best_first": _records(df),
    }


_FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|create|alter|attach|detach|copy|export|import|install|load|pragma|set|call|checkpoint)\b", re.I)


def run_sql(query: str) -> dict:
    """Read-only SQL for questions the other tools don't cover."""
    q = query.strip().rstrip(";").strip()
    if ";" in q:
        raise ValueError("Only one statement is allowed.")
    if not re.match(r"^(select|with)\b", q, re.I) or _FORBIDDEN.search(q):
        raise ValueError("Only read-only SELECT queries are allowed.")
    con = db.connect_for_agent()  # read-only, no file or network access
    try:
        df = con.execute(f"SELECT * FROM ({q}) LIMIT {SQL_ROW_LIMIT + 1}").df()
    finally:
        con.close()
    truncated = len(df) > SQL_ROW_LIMIT
    return {"rows": _records(df.head(SQL_ROW_LIMIT)), "row_count": min(len(df), SQL_ROW_LIMIT), "truncated": truncated}


# ---------------- registry ----------------

FUNCTIONS = {
    "list_cities": list_cities,
    "get_forecast": get_forecast,
    "rank_cities": rank_cities,
    "explain_forecast": explain_forecast,
    "get_model_accuracy": get_model_accuracy,
    "run_sql": run_sql,
}

_CITY = {"type": "string", "description": f"One of: {', '.join(config.CITIES)}"}
_DAYS = {"type": "integer", "description": f"Number of forecast days, 1 to {config.FORECAST_DAYS}"}


def _spec(name: str, description: str, props: dict) -> dict:
    return {
        "name": name,
        "description": description,
        "strict": True,
        "input_schema": {"type": "object", "properties": props, "required": list(props), "additionalProperties": False},
    }


TOOL_SPECS = [
    _spec("list_cities", "List the cities PulseCast covers, the date range of the history and of the forecast, and the CPCB PM2.5 bands. Call this first if unsure what data exists.", {}),
    _spec("get_forecast", "Daily PM2.5 forecast for one city with an 80% interval and CPCB category, starting the day after the last observation.", {"city": _CITY, "days": _DAYS}),
    _spec("rank_cities", "Rank all cities by mean forecast PM2.5 over the next N days, worst first, with each city's worst day.", {"days": _DAYS}),
    _spec("explain_forecast", "Explain why a city's forecast is high or low: seasonal, weekday and event effects, the same dates in past years, the last 14 days, and how accurate the model is for that city.", {"city": _CITY, "days": _DAYS}),
    _spec("get_model_accuracy", "Backtest accuracy of the forecast model vs simple baselines, for one city or 'ALL'.", {"city": {"type": "string", "description": "A city name or ALL"}}),
    _spec("run_sql", "Run one read-only DuckDB SELECT for questions the other tools can't answer (history, comparisons, monthly averages). " + SCHEMA_DOC, {"query": {"type": "string", "description": "A single SELECT or WITH query"}}),
]


def call_tool(name: str, args: dict) -> tuple[str, bool]:
    """Run a tool by name. Returns (json_text, is_error)."""
    fn = FUNCTIONS.get(name)
    if fn is None:
        return json.dumps({"error": f"No tool named {name}"}), True
    try:
        return json.dumps(fn(**(args or {})), default=str), False
    except Exception as exc:  # the model sees the error and can correct itself
        return json.dumps({"error": f"{type(exc).__name__}: {exc}"}), True
