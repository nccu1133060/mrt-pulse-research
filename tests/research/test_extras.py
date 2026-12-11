import numpy as np
import pandas as pd

from research import extras


def preds():
    rows = []
    for d in pd.date_range("2026-08-25", "2026-09-10", freq="D"):
        for o, err in (("A", 0.0), ("B", 0.1), ("南港展覽館", 0.5)):
            rows.append({"date": d, "o": o, "hour": 8, "n": 100.0, "m4": 100.0 * (1 + err), "m1": 120.0,
                         "day_type": "一般平日"})
    return pd.DataFrame(rows)


def test_sensitivity_drops_venue_stations_and_the_worst_station_days():
    r = extras.sensitivity(preds(), ["m1", "m4"], "m4")
    assert r["全部"]["m4"] > r["拿掉場館站"]["m4"]
    assert np.isclose(r["拿掉場館站"]["m4"], 5.0)                     # only A (0%) and B (10%) left
    assert r["拿掉最大 5% 站日"]["m4"] <= r["全部"]["m4"]


def test_mase_is_model_mae_over_the_training_naive_mae():
    df = preds()
    assert np.isclose(extras.mase(df, "m4", scale=10.0), df.assign(e=(df.n - df.m4).abs()).e.mean() / 10.0)


def test_proposal_mape_uses_sep_oct_normal_days_only():
    df = preds()
    r = extras.proposal_mape(df, ["m4"])
    assert r["天數"] == 10                                            # 09-01..09-10
