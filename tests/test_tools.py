import json

from pulsecast import config
from pulsecast.tools import TOOL_SPECS, call_tool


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
