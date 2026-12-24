"""Step 3: the forecasting models.

Main model: Prophet, fitted per city on log(1 + PM2.5).
  - Log scale because pollution is multiplicative: a smoggy winter week in Delhi
    swings by ±80 µg/m³, a summer week by ±10. On log scale both become similar
    percentage moves, and forecasts can never go negative.
  - Yearly seasonality captures the winter smog cycle; weekly captures the small
    weekday/weekend traffic effect.
  - "Holidays": Diwali (fireworks spike, lingers ~2 days) and the 2020 lockdown
    (a one-off drop the model shouldn't learn as a trend change).

Baselines the model has to beat (if it can't, it isn't worth the complexity):
  - persistence: tomorrow = the last value we saw
  - seasonal_naive: each day = the same weekday one week earlier
  - mean_7d: every day = the average of the last 7 days
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)

DIWALI = ["2015-11-11", "2016-10-30", "2017-10-19", "2018-11-07", "2019-10-27", "2020-11-14", "2021-11-04"]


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
