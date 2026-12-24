"""Step 3: the forecasting models.

Main model: Prophet, fitted per city on log(1 + PM2.5).
  - Log scale because pollution is multiplicative: a smoggy winter week in Delhi
    swings by ±80 µg/m³, a summer week by ±10. On log scale both become similar
    percentage moves, and forecasts can never go negative.
  - Yearly seasonality captures the winter smog cycle; weekly captures the small
    weekday/weekend traffic effect.
  - "Holidays": Diwali (fireworks spike, lingers ~2 days) and the 2020 lockdown
    (a one-off drop the model shouldn't learn as a trend change).

Recent-level correction ("pulsecast" in the tables): Prophet knows the season but reacts slowly
when the air has just turned better or worse than usual. So we take its miss on the latest
reading and carry part of it forward, fading each day. The two settings were picked on 2018
forecasts only, then checked once on 2019 and on 2026 live data.

Baselines the model has to beat (if it can't, it isn't worth the complexity):
  - persistence: tomorrow = the last value we saw
  - seasonal_naive: each day = the same weekday one week earlier
  - mean_7d: every day = the average of the last 7 days
"""
from __future__ import annotations

import logging
from statistics import NormalDist

import numpy as np
import pandas as pd

from . import config

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)

DIWALI = ["2015-11-11", "2016-10-30", "2017-10-19", "2018-11-07", "2019-10-27", "2020-11-14", "2021-11-04",
          "2022-10-24", "2023-11-12", "2024-10-31", "2025-10-20", "2026-11-08", "2027-10-29", "2028-10-17"]


MODEL = "pulsecast"      # the forecast we publish: Prophet plus the recent-level correction
CARRY = 0.7              # share of the latest miss carried into the first forecast day
FADE = 0.75              # what's left of it after each further day
MAX_MISS_AGE_DAYS = 7    # ignore the miss if the latest reading is older than this
_Z80 = NormalDist().inv_cdf(0.9)  # an 80% interval reaches this many standard deviations each way


def holidays() -> pd.DataFrame:
    diwali = pd.DataFrame({"holiday": "diwali", "ds": pd.to_datetime(DIWALI), "lower_window": 0, "upper_window": 2})
    lockdown = pd.DataFrame(
        {"holiday": "lockdown", "ds": pd.date_range(config.LOCKDOWN_START, config.LOCKDOWN_END), "lower_window": 0, "upper_window": 0}
    )
    return pd.concat([diwali, lockdown], ignore_index=True)


def to_prophet_frame(series: pd.Series) -> pd.DataFrame:
    """series: PM2.5 indexed by date -> Prophet's ds/y frame on log scale."""
    return pd.DataFrame({"ds": series.index, "y": np.log1p(series.values)})


def fit_prophet(series: pd.Series):
    from prophet import Prophet  # imported here because it's slow to import

    m = Prophet(
        yearly_seasonality=10,
        weekly_seasonality=True,
        daily_seasonality=False,
        holidays=holidays(),
        changepoint_prior_scale=0.05,
        interval_width=0.8,
    )
    m.fit(to_prophet_frame(series.dropna()))
    return m


def prophet_predict(model, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Predict for the given dates, back on the µg/m³ scale, with component effects."""
    fc = model.predict(pd.DataFrame({"ds": dates}))
    out = pd.DataFrame(
        {
            "date": fc["ds"].dt.date,
            "yhat": np.expm1(fc["yhat"]).clip(lower=0),
            "yhat_lower": np.expm1(fc["yhat_lower"]).clip(lower=0),
            "yhat_upper": np.expm1(fc["yhat_upper"]).clip(lower=0),
            # On log scale each component is a multiplier: exp(c) - 1 = % effect
            "yearly_effect_pct": (np.exp(fc["yearly"]) - 1) * 100,
            "weekly_effect_pct": (np.exp(fc["weekly"]) - 1) * 100,
            "holiday_effect_pct": (np.exp(fc.get("holidays", 0.0)) - 1) * 100,
            "trend_level": np.expm1(fc["trend"]),
        }
    )
    return out


def recent_correction(model, history: pd.Series, dates: pd.DatetimeIndex) -> np.ndarray:
    """How far to move each forecast day (log scale), given Prophet's miss on the latest reading."""
    hist = history.dropna()
    last = hist.index[-1]
    if (dates[0] - last).days > MAX_MISS_AGE_DAYS:
        return np.zeros(len(dates))
    miss = np.log1p(hist.iloc[-1]) - model.predict(pd.DataFrame({"ds": [last]}))["yhat"].iloc[0]
    days_ahead = (dates - last).days.to_numpy()
    return CARRY * FADE ** (days_ahead - 1) * miss


def pulsecast_predict(model, history: pd.Series, dates: pd.DatetimeIndex, prophet: pd.DataFrame | None = None) -> pd.DataFrame:
    """Prophet's forecast moved by the recent-level correction, plus the chance of Poor air."""
    out = prophet_predict(model, dates) if prophet is None else prophet.copy()
    shift = recent_correction(model, history, dates)
    for col in ("yhat", "yhat_lower", "yhat_upper"):
        out[col] = np.expm1(np.log1p(out[col]) + shift).clip(lower=0)
    out["recent_effect_pct"] = (np.exp(shift) - 1) * 100
    out["poor_air_chance"] = poor_air_chance(out)
    out.loc[np.arange(len(out)) >= config.ALERT_DAYS, "poor_air_chance"] = np.nan
    return out


def poor_air_chance(fc: pd.DataFrame) -> np.ndarray:
    """Chance that PM2.5 is above config.ALERT_LEVEL, from the forecast and the width of its 80% interval."""
    middle = np.log1p(fc["yhat"])
    spread = (np.log1p(fc["yhat_upper"]) - np.log1p(fc["yhat_lower"])) / (2 * _Z80)
    z = (np.log1p(config.ALERT_LEVEL) - middle) / spread
    return np.array([1 - NormalDist().cdf(v) for v in z])


# ---------- baselines ----------

def baseline_predict(history: pd.Series, dates: pd.DatetimeIndex, method: str) -> np.ndarray:
    hist = history.dropna()
    if method == "persistence":
        return np.full(len(dates), hist.iloc[-1])
    if method == "mean_7d":
        return np.full(len(dates), hist.iloc[-7:].mean())
    if method == "seasonal_naive":
        out = []
        for d in dates:
            lag = d - pd.Timedelta(days=7)
            while lag not in hist.index and lag > hist.index[0]:
                lag -= pd.Timedelta(days=7)  # fall back another week if that day is missing
            out.append(hist.get(lag, hist.iloc[-1]))
        return np.array(out, dtype=float)
    raise ValueError(f"unknown baseline: {method}")


BASELINES = ["persistence", "seasonal_naive", "mean_7d"]
