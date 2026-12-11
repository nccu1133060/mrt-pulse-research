import numpy as np
import pandas as pd

from research import stats


def ar1(n, phi, rng):
    e = rng.normal(0, 1, n)
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + e[i]
    return x


def test_dm_matches_statsmodels_hac_and_detects_a_real_gap():
    import statsmodels.api as sm
    rng = np.random.default_rng(0)
    d = ar1(300, 0.5, rng) + 0.5                       # autocorrelated loss differential with a real gap
    r = stats.dm_test(d, lag=7)
    ref = sm.OLS(d, np.ones(len(d))).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
    assert abs(r["t"] - ref.tvalues[0]) < 1e-8
    assert r["p_one_sided"] < 0.01


def test_dm_is_not_significant_without_a_gap():
    rng = np.random.default_rng(3)
    r = stats.dm_test(ar1(300, 0.5, rng), lag=7)
    assert r["p_one_sided"] > 0.05


def daily(n_weeks=30, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.date_range("2024-07-01", periods=7 * n_weeks, freq="D")       # starts on a Monday
    act = rng.uniform(1e6, 2e6, d.size)
    return pd.DataFrame({"date": d, "n": act, "err_base": act * 0.10, "err_model": act * 0.06})


def test_block_bootstrap_keeps_weeks_whole_and_is_reproducible():
    x = daily()
    rng = np.random.default_rng(5)
    idx = stats.week_block_indices(x.date, rng)
    wk = x.date.dt.to_period("W").values
    picked = pd.Series(wk[idx]).value_counts()
    assert (picked % 7 == 0).all()                        # every drawn week brings all its 7 days
    a = stats.block_bootstrap_improvement(x, n_boot=200, seed=1)
    b = stats.block_bootstrap_improvement(x, n_boot=200, seed=1)
    assert a == b
    assert abs(a["improvement"] - 0.4) < 1e-9 and a["ci95"][0] <= 0.4 <= a["ci95"][1]


def test_two_week_blocks_keep_pairs_of_weeks_together():
    x = daily(n_weeks=30)
    idx = stats.week_block_indices(x.date, np.random.default_rng(2), weeks=2)
    assert len(idx) == len(x)
    blocks = pd.Series((x.date.dt.to_period("W").values[idx])).value_counts()
    assert (blocks % 7 == 0).all()
