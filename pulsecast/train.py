"""Step 3c: fit the final model on all data and store a 30-day forecast per city.

The dashboard and the agent read this table, so nothing slow happens at chat time.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from . import config, db
from .charts import CITY_COLORS, save, style
from .forecast import fit_prophet, prophet_predict


def plot_forecast(history: pd.DataFrame, forecasts: pd.DataFrame, days_back: int = 60) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.6))
    start = history.date.max() - pd.Timedelta(days=days_back)
    for city in config.CITIES:
        h = history[(history.city == city) & (history.date >= start)]
        f = forecasts[forecasts.city == city]
        fd = pd.to_datetime(f.date)
        c = CITY_COLORS[city]
        ax.plot(h.date, h.pm25, color=c, linewidth=1.6, label=city)
        ax.plot(fd, f.yhat, color=c, linewidth=2, linestyle="--")
        ax.fill_between(fd, f.yhat_lower, f.yhat_upper, color=c, alpha=0.12, linewidth=0)
    ax.axvline(history.date.max(), color="#999999", linewidth=1)
    ax.text(history.date.max(), ax.get_ylim()[1] * 0.95, "  forecast →", color="#666666", fontsize=9)
    style(ax, f"Last {days_back} days and the next {config.FORECAST_DAYS}-day forecast (dashed, 80% range shaded)")
    ax.legend(frameon=False, ncol=5, loc="upper left", bbox_to_anchor=(0, -0.08))
    save(fig, config.IMG_DIR / "forecast_30d.png")


def run() -> pd.DataFrame:
    con = db.connect()
    df = con.execute("SELECT city, date, pm25 FROM pm25_daily ORDER BY city, date").df()
    df["date"] = pd.to_datetime(df["date"])
    frames = []
    for city, g in df.groupby("city"):
        series = g.set_index("date")["pm25"]
        last = series.dropna().index.max()
        dates = pd.date_range(last + pd.Timedelta(days=1), periods=config.FORECAST_DAYS, freq="D")
        fc = prophet_predict(fit_prophet(series), dates)
        fc.insert(0, "city", city)
        fc["category"] = fc["yhat"].map(config.pm25_category)
        fc["model"] = "prophet"
        fc["trained_through"] = last.date()
        frames.append(fc)
    forecasts = pd.concat(frames, ignore_index=True)
    forecasts = forecasts.round({c: 2 for c in forecasts.select_dtypes("float").columns})
    con.execute("CREATE OR REPLACE TABLE forecasts AS SELECT * EXCLUDE (date), CAST(date AS DATE) AS date FROM forecasts")
    con.close()
    plot_forecast(df.dropna(), forecasts)
    week = forecasts.groupby("city").head(7).groupby("city").yhat.mean().sort_values(ascending=False)
    print(f"[train] stored {len(forecasts)} forecast rows. Next-7-day mean PM2.5:\n{week.round(1).to_string()}")
    return forecasts


if __name__ == "__main__":
    run()
