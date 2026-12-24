"""Step 3b: rolling-origin backtest.

We pretend to stand at a past date (the "origin"), train only on data before it,
forecast the next 7 days, and compare with what really happened. Repeating this
every 2 weeks through 2019 (27 origins x 5 cities) gives an honest error estimate
that covers every season, including the hard winter months.

Only real readings are used, for training and scoring. Days we filled by interpolation are
skipped, because a filled day just before the origin would contain a hint of what came next.
2020 is left out of scoring on purpose: the lockdown is not a normal period.
"""
from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config, db
from .charts import save, style
from .forecast import BASELINES, MODEL, baseline_predict, fit_prophet, prophet_predict, pulsecast_predict

MODELS = [MODEL, "prophet", *BASELINES]
MIN_TRAIN_DAYS = 365  # a start date needs at least a year of earlier readings


def ensure_tables(con) -> None:
    """Create empty result tables if the backtest was skipped, so readers don't have to special-case it."""
    con.execute(
        """CREATE TABLE IF NOT EXISTS backtest_predictions (
               city VARCHAR, origin DATE, date DATE, horizon_day BIGINT, model VARCHAR,
               actual DOUBLE, is_imputed BOOLEAN, predicted DOUBLE, poor_air_chance DOUBLE)"""
    )
    con.execute(
        """CREATE TABLE IF NOT EXISTS backtest_metrics (
               city VARCHAR, model VARCHAR, mae DOUBLE, rmse DOUBLE, mape DOUBLE, n BIGINT,
               best_baseline_mae DOUBLE, skill_vs_best_baseline_pct DOUBLE)"""
    )


def real_readings(series: pd.DataFrame) -> pd.Series:
    """PM2.5 with the interpolated days left empty."""
    return series["pm25"].where(~series["is_imputed"].fillna(False).astype(bool))


def load_series(con) -> dict[str, pd.DataFrame]:
    df = con.execute("SELECT city, date, pm25, is_imputed FROM pm25_daily ORDER BY city, date").df()
    df["date"] = pd.to_datetime(df["date"])
    return {c: g.set_index("date")[["pm25", "is_imputed"]] for c, g in df.groupby("city")}


def origins(last_day: pd.Timestamp) -> list[pd.Timestamp]:
    """Forecast start dates: the configured period, or the 12 months up to the last reading."""
    end = pd.Timestamp(config.BACKTEST_END or last_day - pd.Timedelta(days=config.BACKTEST_HORIZON - 1))
    start = pd.Timestamp(config.BACKTEST_START or end - pd.Timedelta(days=364))
    return list(pd.date_range(start, end, freq=f"{config.BACKTEST_STEP_DAYS}D"))


def run_backtest() -> pd.DataFrame:
    con = db.connect(read_only=True)
    series = load_series(con)
    con.close()
    rows = []
    starts = origins(max(s["pm25"].last_valid_index() for s in series.values()))
    for city in config.CITIES:
        s = series[city]
        readings = real_readings(s)
        skipped = 0
        for origin in starts:
            train = readings.loc[: origin - pd.Timedelta(days=1)]
            dates = pd.date_range(origin, periods=config.BACKTEST_HORIZON, freq="D")
            actual = s.reindex(dates)
            if train.dropna().shape[0] < MIN_TRAIN_DAYS:
                skipped += 1
                continue
            fitted = fit_prophet(train)
            prophet = prophet_predict(fitted, dates)
            ours = pulsecast_predict(fitted, train, dates, prophet)
            preds = {MODEL: ours["yhat"].to_numpy(), "prophet": prophet["yhat"].to_numpy()}
            for b in BASELINES:
                preds[b] = baseline_predict(train, dates, b)
            for model, p in preds.items():
                for i, d in enumerate(dates):
                    rows.append(
                        {
                            "city": city, "origin": origin.date(), "date": d.date(), "horizon_day": i + 1,
                            "model": model, "actual": actual.loc[d, "pm25"],
                            "is_imputed": bool(actual.loc[d, "is_imputed"]) if pd.notna(actual.loc[d, "is_imputed"]) else True,
                            "predicted": float(p[i]),
                            "poor_air_chance": float(ours["poor_air_chance"].iloc[i]) if model == MODEL else None,
                        }
                    )
        if skipped:
            print(f"[backtest] {city}: skipped {skipped} of {len(starts)} start dates with under {MIN_TRAIN_DAYS} days of earlier data")
    if not rows:
        raise SystemExit(
            f"[backtest] No start date between {starts[0]:%Y-%m-%d} and {starts[-1]:%Y-%m-%d} has {MIN_TRAIN_DAYS} days "
            "of earlier data. Load a longer history or move BACKTEST_START/BACKTEST_END in .env."
        )
    preds = pd.DataFrame(rows)
    return preds[(~preds.is_imputed) & preds.actual.notna()]


def score(preds: pd.DataFrame) -> pd.DataFrame:
    err = preds.predicted - preds.actual
    preds = preds.assign(abs_err=err.abs(), sq_err=err**2,
                         ape=(err.abs() / preds.actual.clip(lower=1)) * 100)
    g = preds.groupby(["city", "model"])
    m = pd.DataFrame({"mae": g.abs_err.mean(), "rmse": np.sqrt(g.sq_err.mean()), "mape": g.ape.mean(), "n": g.size()}).reset_index()
    overall = preds.groupby("model").agg(mae=("abs_err", "mean"), rmse=("sq_err", lambda s: np.sqrt(s.mean())), mape=("ape", "mean"), n=("abs_err", "size")).reset_index()
    overall["city"] = "ALL"
    m = pd.concat([m, overall], ignore_index=True)
    # Skill score: how much lower each model's MAE is than the best baseline for that city
    best_base = m[m.model.isin(BASELINES)].groupby("city").mae.min().rename("best_baseline_mae")
    m = m.merge(best_base, on="city")
    m["skill_vs_best_baseline_pct"] = (1 - m.mae / m.best_baseline_mae) * 100
    return m.round(2)


def plot_scores(metrics: pd.DataFrame, preds: pd.DataFrame) -> None:
    order = ["ALL", *config.CITIES]
    colors = {MODEL: "#257de0", "prophet": "#9cc4f2", "seasonal_naive": "#cccccc", "persistence": "#999999", "mean_7d": "#555555"}
    fig, ax = plt.subplots(figsize=(11, 4.6))
    width = 0.16
    x = np.arange(len(order))
    for i, model in enumerate(MODELS):
        vals = [metrics[(metrics.city == c) & (metrics.model == model)].mae.iloc[0] for c in order]
        ax.bar(x + (i - 2) * width, vals, width * 0.9, color=colors[model], label=model)
    ax.set_xticks(x, order)
    first, last = pd.to_datetime(preds.origin).agg(["min", "max"])
    style(ax, f"7-day-ahead backtest error (MAE, lower is better), {preds.origin.nunique()} origins, {first:%b %Y} to {last:%b %Y}", "MAE (µg/m³)")
    ax.legend(frameon=False, ncol=5, loc="upper right")
    save(fig, config.IMG_DIR / "backtest_mae.png")


def run() -> pd.DataFrame:
    t = time.time()
    preds = run_backtest()
    metrics = score(preds)
    con = db.connect()
    con.execute("CREATE OR REPLACE TABLE backtest_predictions AS SELECT * FROM preds")
    con.execute("CREATE OR REPLACE TABLE backtest_metrics AS SELECT * FROM metrics")
    alerts = db.alert_scores(con)
    con.close()
    config.REPORTS_DIR.mkdir(exist_ok=True)
    alerts.round(3).to_csv(config.REPORTS_DIR / "alert_metrics.csv", index=False)
    metrics.to_csv(config.REPORTS_DIR / "backtest_metrics.csv", index=False)
    plot_scores(metrics, preds)
    print(f"[backtest] {len(preds)} scored predictions in {time.time() - t:.0f}s")
    print(metrics[metrics.city == "ALL"].to_string(index=False))
    a = alerts[(alerts.city == "ALL")].set_index("rule")
    print("[alerts] Poor-or-worse days:\n" + a.drop(columns="city").round(2).to_string())
    return metrics


if __name__ == "__main__":
    run()
