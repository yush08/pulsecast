"""Step 2b: explore the clean data. Produces the trend and seasonality charts."""
from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from . import config, db
from .charts import CITY_COLORS, save, style

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def monthly_trend(con) -> pd.DataFrame:
    return con.execute(
        """SELECT city, date_trunc('month', date) AS month, avg(pm25) AS pm25
           FROM pm25_daily WHERE pm25 IS NOT NULL
           GROUP BY ALL
           HAVING count(*) >= 15          -- skip months with too few readings
           ORDER BY city, month"""
    ).df()


def seasonal_profile(con) -> pd.DataFrame:
    # Exclude the 2020 lockdown so it doesn't distort the "typical" spring
    return con.execute(
        f"""SELECT city, month(date) AS m, avg(pm25) AS pm25
            FROM pm25_daily
            WHERE pm25 IS NOT NULL
              AND NOT (date BETWEEN DATE '{config.LOCKDOWN_START}' AND DATE '{config.LOCKDOWN_END}')
            GROUP BY ALL ORDER BY city, m"""
    ).df()


def plot_trend(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for city in config.CITIES:
        g = df[df.city == city].set_index("month").pm25.asfreq("MS")  # missing months break the line
        ax.plot(g.index, g, color=CITY_COLORS[city], linewidth=2, label=city)
    if df.month.min() <= pd.Timestamp(config.LOCKDOWN_START) <= df.month.max():
        ax.axvspan(pd.Timestamp(config.LOCKDOWN_START), pd.Timestamp(config.LOCKDOWN_END), color="#eeeeee", zorder=0)
        ax.text(pd.Timestamp(config.LOCKDOWN_START), ax.get_ylim()[1] * 0.92, " 2020 lockdown", color="#666666", fontsize=9)
    style(ax, f"Monthly average PM2.5, {df.month.min():%Y}–{df.month.max():%Y}: winter peaks every year, Delhi and Lucknow highest")
    ax.legend(frameon=False, ncol=5, loc="upper left", bbox_to_anchor=(0, -0.08))
    save(fig, config.IMG_DIR / "trend_monthly.png")


def plot_seasonality(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for city in config.CITIES:
        g = df[df.city == city]
        ax.plot(g.m, g.pm25, color=CITY_COLORS[city], linewidth=2, marker="o", markersize=5, label=city)
    ax.set_xticks(range(1, 13), MONTHS)
    ax.axhline(60, color="#999999", linewidth=1, linestyle="--")
    ax.text(12.3, 60, "60: top of\n'Satisfactory'", va="center", fontsize=8, color="#666666")
    style(ax, "Average PM2.5 by month of year: North India's winter smog is the dominant signal")
    ax.legend(frameon=False, ncol=5, loc="upper left", bbox_to_anchor=(0, -0.08))
    save(fig, config.IMG_DIR / "seasonality_by_month.png")


def run() -> None:
    con = db.connect(read_only=True)
    trend, season = monthly_trend(con), seasonal_profile(con)
    con.close()
    plot_trend(trend)
    plot_seasonality(season)
    peak = season.loc[season.groupby("city").pm25.idxmax()][["city", "m", "pm25"]]
    print("[eda] peak month per city:\n" + peak.assign(m=peak.m.map(lambda i: MONTHS[i - 1])).to_string(index=False))


if __name__ == "__main__":
    run()
