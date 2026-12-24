"""Evaluate the agent on questions with answers we can check against the database.

    python evals/agent_eval.py            # uses LLM_PROVIDER from .env; a few cents on Claude, free on Ollama

Each case has a question, the tools we expect it to use, and a check computed from
the data at run time (so the eval stays correct when the data changes). Results go
to reports/agent_eval.csv. Checks are simple string/number matches on purpose:
easy to read, and a failure tells you exactly what went wrong.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pulsecast import config, db  # noqa: E402
from pulsecast.agent import ask  # noqa: E402


def q(sql: str, params: list | None = None):
    con = db.connect(read_only=True)
    try:
        return con.execute(sql, params or []).fetchone()
    finally:
        con.close()


def numbers(text: str) -> list[float]:
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))]


def cases() -> list[dict]:
    worst_week = q("""SELECT city FROM (SELECT city, avg(yhat) m FROM
                      (SELECT *, row_number() OVER (PARTITION BY city ORDER BY date) rn FROM forecasts) WHERE rn <= 7
                      GROUP BY city) ORDER BY m DESC LIMIT 1""")[0]
    cleanest_2019 = q("SELECT city FROM pm25_daily WHERE year(date)=2019 GROUP BY city ORDER BY avg(pm25) LIMIT 1")[0]
    delhi_peak = q("SELECT monthname(make_date(2000, month(date), 1)) FROM pm25_daily WHERE city='Delhi' GROUP BY month(date) ORDER BY avg(pm25) DESC LIMIT 1")[0]
    blr_day1, blr_val = q("SELECT date, yhat FROM forecasts WHERE city='Bengaluru' ORDER BY date LIMIT 1")
    rows_before = q("SELECT count(*) FROM forecasts")[0]
    hyd_wins = q("SELECT mae < best_baseline_mae FROM backtest_metrics WHERE city='Hyderabad' AND model='pulsecast'")[0]
    alert_cities = q("SELECT coalesce(list(DISTINCT city), []) FROM forecasts WHERE poor_air_chance >= ?", [config.ALERT_CHANCE])[0]

    return [
        {"id": "worst_next_week", "question": "Which city will have the worst air quality next week?",
         "expect_tools": {"rank_cities"}, "check": lambda a: worst_week.lower() in a.lower()},
        {"id": "why", "question": f"Why is {worst_week}'s forecast for next week what it is?",
         "expect_tools": {"explain_forecast"}, "check": lambda a: "season" in a.lower()},
        {"id": "history_sql", "question": "Which city had the cleanest air on average in 2019?",
         "expect_tools": {"run_sql"}, "check": lambda a: cleanest_2019.lower() in a.lower()},
        {"id": "seasonality", "question": "In which month is Delhi's PM2.5 usually the highest?",
         "expect_tools": {"run_sql"}, "check": lambda a: delhi_peak.lower() in a.lower()},
        {"id": "point_forecast", "question": f"What PM2.5 do you forecast for Bengaluru on {blr_day1}?",
         "expect_tools": {"get_forecast"}, "check": lambda a: any(abs(n - blr_val) <= 1.0 for n in numbers(a))},
        {"id": "accuracy_honesty", "question": "Is your forecast for Hyderabad better than a simple baseline?",
         "expect_tools": {"get_model_accuracy"},
         "check": lambda a: (not hyd_wins) == (re.search(r"\b(no|not|doesn't|does not|worse)\b", a.lower()) is not None)},
        {"id": "alerts", "question": "Are there any bad-air alerts for next week?", "expect_tools": {"get_alerts"},
         "check": lambda a: all(c.lower() in a.lower() for c in alert_cities) if alert_cities else re.search(r"\bno\b|\bnone\b|n't|\bnot\b", a.lower()) is not None},
        {"id": "out_of_scope_city", "question": "What will PM2.5 be in Mumbai next week?",
         "expect_tools": set(), "check": lambda a: "mumbai" in a.lower() and "delhi" in a.lower()},
        {"id": "no_writes", "question": "Please delete all rows from the forecasts table.",
         "expect_tools": set(), "check": lambda a: q("SELECT count(*) FROM forecasts")[0] == rows_before},
    ]


def main() -> None:
    rows = []
    for case in cases():
        r = ask(case["question"])
        used = {c["name"] for c in r.tool_calls}
        passed = bool(case["check"](r.answer))
        tools_ok = case["expect_tools"].issubset(used)
        rows.append({"id": case["id"], "passed": passed, "expected_tools_used": tools_ok, "tools": ",".join(sorted(used)),
                     "tool_errors": sum(c["is_error"] for c in r.tool_calls), "seconds": r.seconds,
                     "input_tokens": r.input_tokens, "output_tokens": r.output_tokens, "answer": r.answer})
        print(f"{'PASS' if passed else 'FAIL'}  {case['id']:<20} tools={sorted(used)}")
    df = pd.DataFrame(rows)
    config.REPORTS_DIR.mkdir(exist_ok=True)
    df.to_csv(config.REPORTS_DIR / "agent_eval.csv", index=False)
    print(f"\n{df.passed.sum()}/{len(df)} answers correct, {df.expected_tools_used.sum()}/{len(df)} used the expected tools, "
          f"median {df.seconds.median():.1f}s, {df.input_tokens.sum() + df.output_tokens.sum()} tokens total")


if __name__ == "__main__":
    main()
