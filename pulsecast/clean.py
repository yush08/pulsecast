"""Step 2: turn raw readings into a clean daily series per city.

Rules (all done in SQL so they're easy to read and explain):
  1. One row per city per calendar day, even for days with no reading.
  2. Readings above 1000 µg/m³ are treated as sensor errors and dropped.
  3. Gaps of up to 3 days are filled by linear interpolation and flagged.
     Longer gaps stay empty; Prophet skips missing days on its own.
"""
from __future__ import annotations

import pandas as pd

from . import db

MAX_GAP_DAYS = 3


def build_daily() -> pd.DataFrame:
    con = db.connect()
    df = con.execute(
        """
        WITH bounds AS (
            SELECT city, min(date) AS start_d, max(date) AS end_d FROM pm25_raw GROUP BY city
        ),
        calendar AS (
            SELECT b.city, CAST(d AS DATE) AS date
            FROM bounds b, generate_series(b.start_d, b.end_d, INTERVAL 1 DAY) AS t(d)
        )
        SELECT c.city, c.date,
               CASE WHEN r.pm25 BETWEEN 0 AND 1000 THEN r.pm25 END AS pm25
        FROM calendar c
        LEFT JOIN pm25_raw r USING (city, date)
        ORDER BY c.city, c.date
        """
    ).df()

    out = []
    for city, g in df.groupby("city"):
        g = g.set_index("date").sort_index()
        filled = g["pm25"].interpolate(method="linear", limit=MAX_GAP_DAYS, limit_area="inside")
        # interpolate() fills the first N days of a long gap too; undo that so long gaps stay empty
        gap_id = g["pm25"].notna().cumsum()
        gap_len = g["pm25"].isna().groupby(gap_id).transform("sum")
        filled[(g["pm25"].isna()) & (gap_len > MAX_GAP_DAYS)] = None
        g["is_imputed"] = g["pm25"].isna() & filled.notna()
        g["pm25"] = filled
        g["city"] = city
        out.append(g.reset_index())
    daily = pd.concat(out, ignore_index=True)[["city", "date", "pm25", "is_imputed"]]

    con.execute("DROP TABLE IF EXISTS pm25_daily")
    con.execute("CREATE TABLE pm25_daily AS SELECT city, CAST(date AS DATE) AS date, pm25, is_imputed FROM daily")
    con.close()
    return daily


def run() -> None:
    daily = build_daily()
    summary = daily.groupby("city").agg(
        days=("pm25", "size"), missing=("pm25", lambda s: int(s.isna().sum())), imputed=("is_imputed", "sum")
    )
    print("[clean] daily series built\n" + summary.to_string())


if __name__ == "__main__":
    run()
