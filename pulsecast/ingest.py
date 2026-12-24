"""Step 1: load raw PM2.5 readings into DuckDB.

Source: CPCB daily city averages (Kaggle "Air Quality Data in India 2015-2020").
The repo ships the 5-city PM2.5 slice in data/raw/. See data/DATA.md.
"""
from __future__ import annotations

import pandas as pd

from . import config, db


def load_raw_csv(path=config.RAW_CSV) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"])
    df = df[df["city"].isin(config.CITIES)]
    return df[["city", "date", "pm25"]].sort_values(["city", "date"]).reset_index(drop=True)


def write_raw(df: pd.DataFrame) -> int:
    con = db.connect()
    con.execute("DROP TABLE IF EXISTS pm25_raw")
    con.execute(
        """CREATE TABLE pm25_raw AS
           SELECT city::VARCHAR AS city, CAST(date AS DATE) AS date, pm25::DOUBLE AS pm25
           FROM df"""
    )
    n = con.execute("SELECT count(*) FROM pm25_raw").fetchone()[0]
    con.close()
    return n


def run() -> None:
    df = load_raw_csv()
    n = write_raw(df)
    print(f"[ingest] {n} rows for {df.city.nunique()} cities, {df.date.min():%Y-%m-%d} to {df.date.max():%Y-%m-%d}")


if __name__ == "__main__":
    run()
