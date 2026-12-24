"""Small helpers for opening the DuckDB file."""
from __future__ import annotations

import duckdb

from . import config


# Applied when the file is opened, not with SET afterwards: connections in one process
# share a DuckDB instance, so a second SET would hit the lock made by the first.
_LOCKED_DOWN = {"enable_external_access": "false", "lock_configuration": "true"}


def connect(read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open the database. Every read-only connection is also locked down (see connect_for_agent),
    because DuckDB refuses to open one file twice in a process with different settings."""
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if read_only:
        return duckdb.connect(str(config.DB_PATH), read_only=True, config=_LOCKED_DOWN)
    return duckdb.connect(str(config.DB_PATH))


def connect_for_agent() -> duckdb.DuckDBPyConnection:
    """A locked-down connection for SQL that the LLM writes.

    read_only blocks INSERT/UPDATE/DROP, and turning off external access stops a
    query from reading files or URLs outside the database.
    """
    return connect(read_only=True)


def backtest_window(con) -> str | None:
    """Which forecast start dates the stored backtest covers, or None if it hasn't been run."""
    n, first, last = con.execute("SELECT count(DISTINCT origin), min(origin), max(origin) FROM backtest_predictions").fetchone()
    return f"{n} start dates from {first} to {last}" if n else None


def errors_by_season(con):
    """Backtest error per city ('ALL' = every city), season and model. Empty if the backtest hasn't been run.

    Worked out from the stored predictions, so existing databases don't need a new backtest.
    """
    return con.execute(
        f"""SELECT coalesce(city, 'ALL') AS city, season, model, avg(abs(predicted - actual)) AS mae,
                   avg(actual) AS mean_actual, count(*) AS n
            FROM (SELECT *, CASE WHEN month(date) IN {config.WINTER_MONTHS} THEN '{config.WINTER}' ELSE '{config.REST_OF_YEAR}' END AS season
                  FROM backtest_predictions WHERE actual IS NOT NULL)
            GROUP BY GROUPING SETS ((city, season, model), (season, model))
            ORDER BY city, season DESC, mae"""
    ).df()


ALERT_RULES = {"pulsecast": "PulseCast alert", "persistence": "Simple rule"}


def alert_scores(con):
    """How well alerts caught Poor-or-worse days in the backtest, next to a simple rule of thumb.

    caught = share of Poor days that had an alert; right = share of alerts that came true.
    The simple rule warns for the whole week whenever the latest reading was already Poor.
    """
    df = con.execute(
        f"""WITH p AS (
                SELECT city, model, actual > {config.ALERT_LEVEL} AS poor,
                       CASE WHEN model = 'pulsecast' THEN poor_air_chance >= {config.ALERT_CHANCE} ELSE predicted > {config.ALERT_LEVEL} END AS alert
                FROM backtest_predictions WHERE model IN ('pulsecast', 'persistence') AND actual IS NOT NULL)
            SELECT coalesce(city, 'ALL') AS city, model AS rule, count(*) AS days, count_if(poor) AS poor_days, count_if(alert) AS alerts,
                   count_if(alert AND poor) AS hits,
                   count_if(alert AND poor) / nullif(count_if(poor), 0) AS caught, count_if(alert AND poor) / nullif(count_if(alert), 0) AS "right"
            FROM p GROUP BY GROUPING SETS ((city, model), (model)) ORDER BY city, rule DESC"""
    ).df()
    counts = ["days", "poor_days", "alerts", "hits"]
    df[counts] = df[counts].astype(int)
    df["rule"] = df.rule.map(ALERT_RULES)
    return df


def alert_reliability(con):
    """When we said "X% chance", how often did it happen?"""
    return con.execute(
        """SELECT CASE WHEN poor_air_chance < 0.1 THEN 'Under 10%' WHEN poor_air_chance < 0.4 THEN '10-40%'
                       WHEN poor_air_chance < 0.7 THEN '40-70%' ELSE '70% or more' END AS forecast_chance,
                  count(*) AS days, avg(poor_air_chance) AS average_chance, avg(CASE WHEN actual > ? THEN 1 ELSE 0 END) AS happened
           FROM backtest_predictions WHERE model = 'pulsecast' AND actual IS NOT NULL GROUP BY 1 ORDER BY average_chance""",
        [config.ALERT_LEVEL],
    ).df()
