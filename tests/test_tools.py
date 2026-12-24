import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import duckdb
import pytest

from pulsecast import backtest, config, db
from pulsecast.tools import TOOL_SPECS, _error_for_window, call_tool, same_dates_in_past_years


def run(name, **args):
    text, is_error = call_tool(name, args)
    return json.loads(text), is_error


def test_every_spec_has_a_function_and_strict_schema():
    for spec in TOOL_SPECS:
        assert spec["strict"] is True
        assert spec["input_schema"]["additionalProperties"] is False
        out, err = call_tool(spec["name"], {"city": "Delhi", "days": 3, "query": "select 1 as x"} if spec["input_schema"]["properties"] else {})
        # extra args must not crash the dispatcher in a way the model can't read
        assert isinstance(json.loads(out), dict)


def test_forecast_shape_and_bounds():
    out, err = run("get_forecast", city="delhi", days=5)
    assert not err and out["city"] == "Delhi" and len(out["days"]) == 5
    for d in out["days"]:
        assert 0 <= d["yhat_lower"] <= d["yhat"] <= d["yhat_upper"]


def test_rank_covers_all_cities_worst_first():
    out, _ = run("rank_cities", days=7)
    means = [r["mean_pm25"] for r in out["ranking_worst_first"]]
    assert means == sorted(means, reverse=True)
    assert {r["city"] for r in out["ranking_worst_first"]} == set(config.CITIES)
    for r in out["ranking_worst_first"]:  # the same error whichever tool the agent picks
        assert r["average_error"] == run("explain_forecast", city=r["city"], days=7)[0]["typical_error_for_this_forecast"]["average_error"]


def test_unknown_city_is_a_readable_error():
    out, err = run("get_forecast", city="Mumbai", days=3)
    assert err and "Mumbai" in out["error"] and "Delhi" in out["error"]


def test_sql_is_read_only_and_sandboxed():
    for q in ["delete from forecasts", "drop table forecasts", "select 1; drop table forecasts",
              "select * from read_csv('/etc/passwd')", "copy forecasts to 'x.csv'"]:
        _, err = run("run_sql", query=q)
        assert err, q
    out, err = run("run_sql", query="select count(*) as n from forecasts")
    assert not err and out["rows"][0]["n"] == config.FORECAST_DAYS * len(config.CITIES)


def test_sql_row_limit():
    out, _ = run("run_sql", query="select * from pm25_daily")
    assert out["truncated"] and out["row_count"] == 200


def test_tools_work_from_several_threads_at_once():
    dashboard = db.connect(read_only=True)  # the dashboard may hold the file open too
    try:
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(lambda _: call_tool("explain_forecast", {"city": "Delhi", "days": 7}), range(40)))
    finally:
        dashboard.close()
    assert not [text for text, is_error in results if is_error]


@pytest.fixture
def small_db():
    con = duckdb.connect()
    con.execute("CREATE TABLE pm25_daily (city VARCHAR, date DATE, pm25 DOUBLE)")
    yield con
    con.close()


def test_same_dates_line_up_in_leap_years_and_across_new_year(small_db):
    small_db.execute("""INSERT INTO pm25_daily VALUES
        ('Delhi', '2019-07-01', 999), ('Delhi', '2019-07-02', 10), ('Delhi', '2019-07-08', 20), ('Delhi', '2019-07-09', 999),
        ('Delhi', '2018-12-27', 999), ('Delhi', '2018-12-28', 100), ('Delhi', '2019-01-03', 200), ('Delhi', '2019-01-04', 999)""")
    assert same_dates_in_past_years(small_db, "Delhi", date(2020, 7, 2), date(2020, 7, 8)) == 15
    assert same_dates_in_past_years(small_db, "Delhi", date(2019, 12, 28), date(2020, 1, 3)) == 150


def test_same_dates_skip_the_lockdown(small_db):
    small_db.execute("INSERT INTO pm25_daily VALUES ('Delhi', '2020-04-10', 1), ('Delhi', '2019-04-10', 50)")
    assert same_dates_in_past_years(small_db, "Delhi", date(2021, 4, 8), date(2021, 4, 14)) == 50


def test_tools_work_when_the_backtest_was_skipped(tmp_path, monkeypatch):
    path = tmp_path / "no_backtest.duckdb"
    con = duckdb.connect(str(path))
    con.execute(f"ATTACH '{config.DB_PATH}' AS full_db (READ_ONLY)")
    for table in ("pm25_daily", "forecasts"):
        con.execute(f"CREATE TABLE {table} AS SELECT * FROM full_db.{table}")
    backtest.ensure_tables(con)
    con.close()
    monkeypatch.setattr(config, "DB_PATH", path)
    out, err = run("explain_forecast", city="Delhi", days=7)
    assert not err and out["typical_error_for_this_forecast"] is None
    out, err = run("rank_cities", days=7)
    assert not err and out["ranking_worst_first"][0]["average_error"] is None
    out, err = run("get_model_accuracy", city="ALL")
    assert not err and "hasn't been run" in out["note"]


def test_accuracy_verdict_matches_the_backtest():
    con = db.connect(read_only=True)
    skill = dict(con.execute("SELECT city, skill_vs_best_baseline_pct FROM backtest_metrics WHERE model = 'pulsecast'").fetchall())
    con.close()
    for city, pct in skill.items():
        out, err = run("get_model_accuracy", city=city)
        assert not err and ("DOES NOT BEAT" in out["year_round_verdict"]) == (pct <= 0), city


def test_forecast_tools_state_the_category():
    for tool, value, category in [("get_forecast", "mean_pm25", "mean_category"), ("explain_forecast", "forecast_mean_pm25", "forecast_category"),
                                  ("explain_forecast", "last_14_days_actual_mean_pm25", "last_14_days_category")]:
        for city in config.CITIES:
            out, _ = run(tool, city=city, days=7)
            assert out[category] == config.pm25_category(out[value])


def test_accuracy_is_split_by_season_and_adds_up():
    out, err = run("get_model_accuracy", city="Delhi")
    assert not err and set(out["by_season"]) == {config.WINTER, config.REST_OF_YEAR}
    con = db.connect(read_only=True)
    df = db.errors_by_season(con)
    overall = dict(con.execute("SELECT city, mae FROM backtest_metrics WHERE model = 'pulsecast'").fetchall())
    con.close()
    for city, g in df[df.model == "pulsecast"].groupby("city"):
        assert (g.mae * g.n).sum() / g.n.sum() == pytest.approx(overall[city], abs=0.01)


def test_forecast_error_uses_the_season_it_falls_in():
    scores = {config.WINTER: {"average_error": 40.0, "verdict": "w"}, config.REST_OF_YEAR: {"average_error": 10.0, "verdict": "r"}}
    winter = [date(2026, 12, 30), date(2027, 1, 2)]
    out = _error_for_window(scores, "Delhi", winter, 160.0)
    assert (out["season"], out["average_error"], out["error_pct_of_forecast"]) == (config.WINTER, 40.0, 25)
    mixed = _error_for_window(scores, "Delhi", [date(2026, 2, 28), date(2026, 3, 1)], 100.0)
    assert mixed["average_error"] == 25.0 and mixed["verdicts"] == ["w", "r"]
    assert _error_for_window({config.REST_OF_YEAR: scores[config.REST_OF_YEAR]}, "Delhi", winter, 160.0) is None


def test_alerts_match_the_stored_chances():
    out, err = run("get_alerts", city="ALL")
    con = db.connect(read_only=True)
    expected = {r[0] for r in con.execute("SELECT DISTINCT city FROM forecasts WHERE poor_air_chance >= ?", [config.ALERT_CHANCE]).fetchall()}
    scores = db.alert_scores(con)
    con.close()
    assert not err and set(out["cities_with_alerts"]) == expected and len(out["cities"]) == len(config.CITIES)
    assert all(len(c["chance_pct_by_day"]) == config.ALERT_DAYS and 1 <= c["highest_chance_pct"] <= 99 for c in out["cities"])
    assert (scores.hits <= scores.alerts).all() and (scores.hits <= scores.poor_days).all()
    per_city, overall = scores[scores.city != "ALL"], scores[scores.city == "ALL"]
    assert per_city.groupby("rule").hits.sum().to_dict() == overall.set_index("rule").hits.to_dict()
