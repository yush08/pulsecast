import numpy as np
import pandas as pd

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
