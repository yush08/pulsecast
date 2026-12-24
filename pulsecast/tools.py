"""Step 4a: the tools the AI agent can call.

Each tool is a plain Python function that returns a small JSON-friendly dict.
The LLM never touches the database directly: it asks for a tool, we run the
function, and send the result back. TOOL_SPECS describes the tools to the model.
"""
from __future__ import annotations

import json
import re
from datetime import date
from typing import Any

import pandas as pd

from . import config, db
from .forecast import BASELINES, MODEL

SQL_ROW_LIMIT = 200

SCHEMA_DOC = """Tables (DuckDB):
- pm25_daily(city VARCHAR, date DATE, pm25 DOUBLE, is_imputed BOOLEAN): cleaned daily mean PM2.5 in µg/m³. pm25 is NULL on days with no reading.
- pm25_raw(city, date, pm25): readings as published, before cleaning.
- forecasts(city, date, yhat, yhat_lower, yhat_upper, yearly_effect_pct, weekly_effect_pct, holiday_effect_pct, recent_effect_pct, trend_level, poor_air_chance, category, model, trained_through): the stored 30-day forecast. yhat_lower/upper is an 80% interval. poor_air_chance (0 to 1) is the chance of PM2.5 above 90 µg/m³, first 7 days only.
- backtest_metrics(city, model, mae, rmse, mape, n, best_baseline_mae, skill_vs_best_baseline_pct): 7-day-ahead backtest accuracy; empty if the backtest was skipped. city='ALL' is the overall row. model 'pulsecast' is the published forecast; 'prophet' is the same model without the recent-level correction.
- backtest_predictions(city, origin, date, horizon_day, model, actual, predicted, is_imputed, poor_air_chance)."""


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
        "data_source": config.DATA_SOURCE,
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
        "mean_category": config.pm25_category(float(df.yhat.mean())),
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
    df["category"] = df.mean_pm25.map(config.pm25_category)
    ranking = _records(df)
    for row, r in zip(ranking, df.itertuples()):
        error = _error_for_window(_season_scores(con, r.city), r.city, list(pd.date_range(r.from_day, r.to_day)), r.mean_pm25)
        row["average_error"] = error and error["average_error"]
        row["error_pct_of_forecast"] = error and error["error_pct_of_forecast"]
    con.close()
    return {
        "days": days,
        "ranking_worst_first": ranking,
        "note": "average_error (µg/m³) is the model's past error in the season these days fall in; null means unknown. "
                "This doesn't say why a city is high: use explain_forecast for causes.",
    }


def same_dates_in_past_years(con, city: str, start: date, end: date) -> float | None:
    """Mean PM2.5 over the same calendar window in earlier years (e.g. 2-8 July in 2015-2019), lockdown excluded.

    Shifts the window back by whole years, so leap days and windows that cross New Year line up.
    """
    return con.execute(
        """SELECT round(avg(p.pm25), 1)
           FROM pm25_daily p, range(1, 100) AS y(k)
           WHERE p.city = ? AND p.pm25 IS NOT NULL
             AND p.date BETWEEN CAST(? AS DATE) - to_years(CAST(k AS INTEGER)) AND CAST(? AS DATE) - to_years(CAST(k AS INTEGER))
             AND p.date NOT BETWEEN CAST(? AS DATE) AND CAST(? AS DATE)""",
        [city, start, end, config.LOCKDOWN_START, config.LOCKDOWN_END],
    ).fetchone()[0]


def explain_forecast(city: str, days: int = 7) -> dict:
    """Why is the forecast what it is? Breaks it into season, weekday, events and recent level."""
    city = _city(city)
    days = max(1, min(int(days), config.FORECAST_DAYS))
    con = db.connect_for_agent()
    fc = con.execute("SELECT * FROM forecasts WHERE city = ? ORDER BY date LIMIT ?", [city, days]).df()
    start, end = pd.Timestamp(fc.date.min()).date(), pd.Timestamp(fc.date.max()).date()
    typical = same_dates_in_past_years(con, city, start, end)
    recent = con.execute(
        "SELECT round(avg(pm25), 1), max(date) FROM (SELECT * FROM pm25_daily WHERE city = ? AND pm25 IS NOT NULL ORDER BY date DESC LIMIT 14)",
        [city],
    ).fetchone()
    accuracy = _error_for_window(_season_scores(con, city), city, [pd.Timestamp(d) for d in fc.date], float(fc.yhat.mean()))
    con.close()
    return {
        "city": city,
        "window": {"from": str(start), "to": str(end)},
        "forecast_mean_pm25": round(float(fc.yhat.mean()), 1),
        "forecast_category": config.pm25_category(float(fc.yhat.mean())),
        "drivers": {
            "seasonal_effect_pct": round(float(fc.yearly_effect_pct.mean()), 1),
            "weekday_effect_pct_range": [round(float(fc.weekly_effect_pct.min()), 1), round(float(fc.weekly_effect_pct.max()), 1)],
            "holiday_or_event_effect_pct": round(float(fc.holiday_effect_pct.mean()), 1),
            "recent_level_effect_pct": round(float(fc.recent_effect_pct.mean()), 1),
            "underlying_trend_level": round(float(fc.trend_level.mean()), 1),
        },
        "same_dates_in_past_years_mean_pm25": typical,
        "same_dates_in_past_years_category": None if typical is None else config.pm25_category(typical),
        "last_14_days_actual_mean_pm25": recent[0],
        "last_14_days_category": config.pm25_category(recent[0]),
        "last_observed_day": str(recent[1]),
        "typical_error_for_this_forecast": accuracy,
        "how_to_read": "Effects are % changes vs the underlying trend level. Negative seasonal effect = this time of year is cleaner than average. Recent level effect = the correction for the latest reading being above or below what the model expected; it fades over a few days. " + ERROR_NOTE,
    }


SEASON_NOTE = "For a current forecast quote expected_error_next_7_days, not the year-round error: winter errors are usually much larger. "
ERROR_NOTE = "Beating a baseline doesn't make a forecast precise. State the average error next to the forecast; don't call it reliable or trustworthy."


def _verdict(city: str, mae: float, best_baseline_mae: float, season: str = "") -> str:
    """Say outright whether the model wins, so the LLM doesn't have to work it out from a table."""
    where = "Across all cities" if city == "ALL" else f"In {city}"
    where += f", {season}" if season else ""
    result = "BEATS" if mae < best_baseline_mae else "DOES NOT BEAT"
    return f"{where}, PulseCast's forecast {result} the best simple baseline: average error {mae:.1f} vs {best_baseline_mae:.1f} µg/m³."


def _season_scores(con, city: str) -> dict[str, dict]:
    """The model's error in winter and in the rest of the year. A season the backtest didn't cover is left out."""
    out = {}
    df = db.errors_by_season(con)
    for season, g in df[df.city == city].groupby("season"):
        mae, baseline = _ours_vs_baseline(g)
        actual = float(g.mean_actual.iloc[0])
        out[season] = {
            "average_error": round(mae, 1),
            "average_measured_pm25": round(actual, 1),
            "error_pct_of_measured": round(100 * mae / actual),
            "best_simple_baseline_error": round(baseline, 1),
            "verdict": _verdict(city, mae, baseline, season),
        }
    return out


def _error_for_window(scores: dict[str, dict], city: str, days: list, forecast_mean: float) -> dict | None:
    """The error to expect for these forecast days, using the season they fall in (day-weighted if they span two)."""
    seasons = [config.season(d) for d in days]
    if any(s not in scores for s in seasons):
        return None  # not backtested in this season, so the error is unknown
    error = sum(scores[s]["average_error"] for s in seasons) / len(seasons)
    return {
        "season": " and ".join(dict.fromkeys(seasons)),
        "average_error": round(error, 1),
        "error_pct_of_forecast": round(100 * error / forecast_mean),
        "verdicts": [scores[s]["verdict"] for s in dict.fromkeys(seasons)],
    }


def get_model_accuracy(city: str = "ALL") -> dict:
    city = "ALL" if str(city).strip().upper() == "ALL" else _city(city)
    con = db.connect_for_agent()
    df = con.execute("SELECT model, mae, rmse, mape, n FROM backtest_metrics WHERE city = ? ORDER BY mae", [city]).df()
    window = db.backtest_window(con)
    seasons = _season_scores(con, city)
    fc = con.execute(
        "SELECT date, avg(yhat) AS yhat FROM forecasts WHERE ? IN ('ALL', city) GROUP BY date ORDER BY date LIMIT ?", [city, config.BACKTEST_HORIZON]
    ).df()
    con.close()
    if window is None:
        return {"city": city, "year_round_models_best_first": [], "note": "The backtest hasn't been run, so accuracy is unknown."}
    return {
        "city": city,
        "test": f"7-day-ahead forecasts, {window}; errors in µg/m³ (mape in %)",
        "expected_error_next_7_days": _error_for_window(seasons, city, [pd.Timestamp(d) for d in fc.date], float(fc.yhat.mean())),
        "by_season": seasons,
        "year_round_verdict": _verdict(city, *_ours_vs_baseline(df)),
        "year_round_models_best_first": _records(df),
        "how_to_read": "pulsecast is the published forecast; prophet is the same model without its recent-level correction; persistence, mean_7d and seasonal_naive are the simple baselines. " + SEASON_NOTE + ERROR_NOTE,
    }


def _ours_vs_baseline(df: pd.DataFrame) -> tuple[float, float]:
    return float(df[df.model == MODEL].mae.iloc[0]), float(df[df.model.isin(BASELINES)].mae.min())


def get_alerts(city: str = "ALL") -> dict:
    """Days in the coming week with a real chance of Poor-or-worse air, and how past alerts did."""
    city = "ALL" if str(city).strip().upper() == "ALL" else _city(city)
    con = db.connect_for_agent()
    df = con.execute(
        "SELECT city, date, poor_air_chance, yhat, category FROM forecasts WHERE ? IN ('ALL', city) AND poor_air_chance IS NOT NULL ORDER BY city, date", [city]
    ).df()
    scores = db.alert_scores(con)
    con.close()
    cities = []
    for name, g in df.groupby("city"):
        alerts = g[g.poor_air_chance >= config.ALERT_CHANCE]
        top = g.loc[g.poor_air_chance.idxmax()]
        cities.append({
            "city": name,
            "alert_days": [str(pd.Timestamp(d).date()) for d in alerts.date],
            "highest_chance_pct": _pct(top.poor_air_chance),
            "highest_chance_day": str(pd.Timestamp(top.date).date()),
            "past_record": _alert_record(scores, name),
            "chance_pct_by_day": {str(pd.Timestamp(d).date()): _pct(p) for d, p in zip(g.date, g.poor_air_chance)},
        })
    cities.sort(key=lambda c: -c["highest_chance_pct"])
    return {
        "meaning": f"Chance that the day's average PM2.5 is above {config.ALERT_LEVEL} µg/m³ (CPCB Poor or worse). An alert means {config.ALERT_CHANCE:.0%} or more.",
        "window": {"from": str(pd.Timestamp(df.date.min()).date()), "to": str(pd.Timestamp(df.date.max()).date())},
        "cities_with_alerts": [c["city"] for c in cities if c["alert_days"]],
        "cities": cities,
        "past_record_all_cities": _alert_record(scores, "ALL"),
        "how_to_read": "Quote the city's own past_record next to an alert. If few of its alerts came true, say the alert is uncertain.",
    }


def _alert_record(scores: pd.DataFrame, city: str) -> str:
    ours = scores[(scores.city == city) & (scores.rule == db.ALERT_RULES[MODEL])]
    if ours.empty:
        return "The backtest hasn't been run, so the past record is unknown."
    r = ours.iloc[0]
    return f"Alerts caught {r.hits} of {r.poor_days} Poor-or-worse days; {r.hits} of {r.alerts} alerts came true."


def _pct(chance: float) -> int:
    """Whole percent, never a false certainty of 0 or 100."""
    return min(max(round(100 * float(chance)), 1), 99)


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
    "get_alerts": get_alerts,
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
    _spec("rank_cities", "Rank all cities by mean forecast PM2.5 over the next N days, worst first, with each city's worst day and the forecast's average error.", {"days": _DAYS}),
    _spec("explain_forecast", "Explain why a city's forecast is high or low: seasonal, weekday and event effects, the same dates in past years, the last 14 days, and how accurate the model is for that city.", {"city": _CITY, "days": _DAYS}),
    _spec("get_model_accuracy", "Backtest accuracy of the forecast model vs simple baselines, for one city or 'ALL': the error to expect next week, winter and rest-of-year errors, and the year-round figure.", {"city": {"type": "string", "description": "A city name or ALL"}}),
    _spec("get_alerts", "Bad-air alerts for the next 7 days: each day's chance of Poor-or-worse air, which days have an alert, and how often past alerts were right. Use for 'how likely', 'chance', 'risk', 'warning' and 'alert' questions.", {"city": {"type": "string", "description": "A city name or ALL"}}),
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
