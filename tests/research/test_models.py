import numpy as np
import pandas as pd

from research import models


def synth(n_days=120, seed=0):
    """two stations x 3 hours; holidays carry half the baseline"""
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.date_range("2024-01-01", periods=n_days, freq="D"):
        hol = d.dayofweek >= 5
        for o, size in (("A", 1000.0), ("B", 50.0)):
            for h in (8, 12, 18):
                base = size * (1.5 if h == 8 else 1.0)
                n = base * (0.5 if hol else 1.0) * rng.lognormal(0, 0.02)
                rows.append({"o": o, "hour": h, "date": d, "n": n, "med4": base, "mean4": base, "lag1d": base,
                             "base_adj": base, "holiday_type": "週末假日" if hol else "none",
                             "is_makeup_workday": 0, "typhoon_off": 0, "typhoon_p1": 0, "typhoon_p2": 0,
                             "nye": 0, "st_weekend_ratio": 0.5, "fc_precip_day": 0.0, "dow": d.dayofweek})
    g = pd.DataFrame(rows)
    g["holiday_type"] = g.holiday_type.astype("category")
    g["o"] = g.o.astype("category")
    return g


def test_ridge_learns_day_type_ratio_and_is_non_negative():
    g = synth()
    fit, sc = g[g.date < "2024-04-01"], g[g.date >= "2024-04-01"]
    p = models.ridge_fit_predict(fit, sc)
    assert (p >= 0).all()
    hol = (sc.holiday_type.astype(str) != "none").values
    ratio_hol = p[hol].sum() / sc.base_adj[hol].sum()
    ratio_norm = p[~hol].sum() / sc.base_adj[~hol].sum()
    assert abs(ratio_hol - 0.5) < 0.05 and abs(ratio_norm - 1.0) < 0.05


def test_lgbm_l1w_uses_volume_weights():
    # features carry no signal -> the model predicts the weighted L1 optimum (weighted median)
    rows = [{"n": 1000.0, "base_adj": 1000.0}] * 30 + [{"n": 10.0, "base_adj": 10.0}] * 90
    g = pd.DataFrame(rows)
    g["med4"] = g.base_adj; g["mean4"] = g.base_adj; g["lag1d"] = g.base_adj; g["c"] = 1.0
    p = models.lgbm_fit_predict(g, g.head(1), ["c"], rounds=200)
    # unweighted median would be 10 (3x more small rows); volume weights pull it to the big station
    assert p[0] > 500
