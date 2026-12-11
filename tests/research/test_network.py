import numpy as np
import pandas as pd

from research import network


def frame():
    d = pd.to_datetime(["2024-07-01"] * 3 + ["2024-07-02"] * 3)
    return pd.DataFrame({"date": d, "o": list("ABC") * 2, "hour": 8,
                         "n": [100.0, 50.0, 10.0, 80.0, 40.0, 20.0], "p": [90.0, 60.0, 30.0, 100.0, 50.0, 50.0]})


def test_reconcile_hits_daily_totals_and_keeps_shares():
    x = frame()
    target = pd.Series([360.0, 100.0], index=pd.to_datetime(["2024-07-01", "2024-07-02"]))
    r = network.reconcile(x, "p", target)
    assert np.allclose(r.groupby(x.date).sum().values, target.values)
    for d, z in x.assign(r=r).groupby("date"):
        assert np.allclose(z.r / z.r.sum(), z.p / z.p.sum())


def test_oracle_scaling_removes_network_day_error_only():
    x = frame()
    o = network.oracle(x, "p")
    nd = x.assign(o=o).groupby("date")[["n", "o"]].sum()
    assert np.allclose(nd.n, nd.o)
    # allocation error stays: station shares are the model's, not the actual ones
    assert not np.allclose(o, x.n)


def days(n=500, seed=1):
    rng = np.random.default_rng(seed)
    d = pd.date_range("2023-01-01", periods=n, freq="D")
    hol = (d.dayofweek >= 5).astype(int)
    rain = rng.gamma(1.0, 5.0, n)
    B = np.full(n, 2.0e6)
    N = B * np.where(hol == 1, 0.5, 1.0) * np.exp(-0.01 * rain) * rng.lognormal(0, 0.01, n)
    return pd.DataFrame({"date": d, "N": N, "B": B, "weekend": hol, "rain": rain})


def test_network_model_learns_ratio_and_ignores_future_actuals():
    dd = days()
    feats = ["weekend", "rain"]
    cut, lo, hi = "2024-01-31", "2024-02-01", "2024-05-14"
    p, info = network.network_forecast(dd, feats, cut, lo, hi)
    sc = dd[(dd.date >= lo) & (dd.date <= hi)].set_index("date")
    assert abs(np.abs(p - sc.N).sum() / sc.N.sum()) < 0.03         # network-day WAPE < 3%
    assert info["chosen"] in ("ridge", "gbm")
    leaked = dd.copy()
    leaked.loc[leaked.date > cut, "N"] *= 3                          # change every actual after the cut
    p2, _ = network.network_forecast(leaked, feats, cut, lo, hi)
    assert np.allclose(p.values, p2.values)
