import duckdb
import numpy as np
import pandas as pd
import pytest

from pulsecast import backtest, config, forecast, train
from pulsecast.forecast import baseline_predict


def series():
    idx = pd.date_range("2019-01-01", periods=21, freq="D")
    return pd.Series(np.arange(21, dtype=float), index=idx)


def test_baselines_use_only_the_past():
    s = series()
    future = pd.date_range("2019-01-22", periods=7, freq="D")
    assert (baseline_predict(s, future, "persistence") == 20).all()
    assert np.allclose(baseline_predict(s, future, "mean_7d"), np.arange(14, 21).mean())
    # seasonal naive: 22 Jan -> 15 Jan (value 14) ... 28 Jan -> 21 Jan (value 20)
    assert list(baseline_predict(s, future, "seasonal_naive")) == list(range(14, 21))


def test_backtest_without_enough_history_says_so(monkeypatch):
    short = pd.DataFrame({"pm25": 50.0, "is_imputed": False}, index=pd.date_range("2018-12-01", "2019-12-31"))
    monkeypatch.setattr(backtest, "load_series", lambda con: {c: short for c in config.CITIES})
    monkeypatch.setattr(config, "BACKTEST_START", "2019-01-01")
    monkeypatch.setattr(config, "BACKTEST_END", "2019-06-30")
    with pytest.raises(SystemExit, match="earlier data"):
        backtest.run_backtest()


def test_backtest_defaults_to_the_latest_year(monkeypatch):
    monkeypatch.setattr(config, "BACKTEST_START", "")
    monkeypatch.setattr(config, "BACKTEST_END", "")
    starts = backtest.origins(pd.Timestamp("2026-12-23"))
    assert len(starts) == 27 and starts[-1] + pd.Timedelta(days=config.BACKTEST_HORIZON - 1) <= pd.Timestamp("2026-12-23")


class FlatModel:
    """Stands in for a fitted Prophet model that always expects 50 µg/m³."""

    def predict(self, df):
        return pd.DataFrame({"yhat": np.full(len(df), np.log1p(50.0))})


def test_recent_miss_is_carried_forward_and_fades():
    history = pd.Series([50.0, 100.0], index=pd.date_range("2026-01-01", periods=2))
    shift = forecast.recent_correction(FlatModel(), history, pd.date_range("2026-01-03", periods=7))
    miss = np.log1p(100) - np.log1p(50)
    assert shift[0] == pytest.approx(forecast.CARRY * miss) and shift[1] == pytest.approx(shift[0] * forecast.FADE)
    # a gap before the forecast starts weakens it, and an old reading is ignored
    late = forecast.recent_correction(FlatModel(), history, pd.date_range("2026-01-05", periods=1))
    assert late[0] == pytest.approx(shift[2])
    assert (forecast.recent_correction(FlatModel(), history, pd.date_range("2026-02-01", periods=3)) == 0).all()


def test_poor_air_chance_follows_the_forecast_and_its_range():
    fc = pd.DataFrame({"yhat": [config.ALERT_LEVEL, 30, 200], "yhat_lower": [60, 20, 150], "yhat_upper": [135, 45, 266]})
    chance = forecast.poor_air_chance(fc)
    assert chance[0] == pytest.approx(0.5) and chance[1] < 0.01 and chance[2] > 0.95
    # if the top of the 80% interval sits on the alert level, the chance is 10%
    edge = pd.DataFrame({"yhat": [59.0], "yhat_lower": [np.expm1(2 * np.log1p(59) - np.log1p(90))], "yhat_upper": [90.0]})
    assert forecast.poor_air_chance(edge)[0] == pytest.approx(0.1)


def test_filled_days_are_not_used_as_readings():
    s = pd.DataFrame({"pm25": [10.0, 20.0, 30.0], "is_imputed": [False, True, False]})
    assert backtest.real_readings(s).isna().tolist() == [False, True, False]


def test_a_rebuild_replaces_the_stored_forecast():
    con = duckdb.connect()
    for value in (1.0, 2.0):
        train.store(con, pd.DataFrame({"city": ["Delhi"], "date": [pd.Timestamp("2026-12-24")], "yhat": [value]}))
    assert con.execute("SELECT yhat FROM forecasts").fetchall() == [(2.0,)]
