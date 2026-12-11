import numpy as np
import pandas as pd

from research.typhoon_fold import fold_typhoon_predict
import typhoon_v2 as tv


def rows(name, date, ratio):
    out = []
    for o in ("S1", "S2"):
        for hr in (8, 9):
            out.append({"o": o, "hour": hr, "date": pd.Timestamp(date), "base": 1000.0, "n": 1000.0 * ratio,
                        "typhoon_name": name, "typhoon_day_idx": 1, "dow": 2, "fc_wind_gust": 40.0,
                        "fc_precip_mm": 1.0, "fc_precip_day": 10.0, "fc_gust_day_max": 60.0})
    return pd.DataFrame(out)


def test_only_typhoons_before_the_cut_are_used():
    t = pd.concat([rows("A", "2023-08-03", 0.2), rows("B", "2024-07-24", 0.6), rows("C", "2024-10-02", 0.9)])
    x, info = fold_typhoon_predict(t, cut="2024-06-30", test_names=["B", "C"])
    assert info["train"] == ["A"]
    assert info["chosen"] == "常數（其他颱風平均）"          # fewer than 3 past typhoons -> no selection
    assert np.allclose(x.p, 200.0)                       # A's ratio only, B/C never seen
    assert set(x.typhoon_name) == {"B", "C"}


def test_selection_runs_only_with_enough_past_typhoons():
    t = pd.concat([rows("A", "2023-08-03", 0.2), rows("B", "2024-07-24", 0.25), rows("C", "2024-10-02", 0.22),
                   rows("D", "2025-08-01", 0.9)])
    x, info = fold_typhoon_predict(t, cut="2024-12-31", test_names=["D"])
    assert info["train"] == ["A", "B", "C"]
    assert info["chosen"] in tv.SPECS
    assert set(info["inner_scores"]) == set(tv.SPECS)


def test_rows_after_the_cut_never_train_even_within_one_typhoon():
    # A spans the cut: its post-cut day must not leak into training
    t = pd.concat([rows("A", "2024-06-30", 0.2), rows("A", "2024-07-01", 0.6), rows("B", "2024-07-24", 0.9)])
    x, info = fold_typhoon_predict(t, cut="2024-06-30", test_names=["A", "B"])
    assert np.allclose(x.p, 200.0)                       # only A's 06-30 ratio 0.2
    assert set(x.date) == {pd.Timestamp("2024-07-01"), pd.Timestamp("2024-07-24")}


def test_no_past_typhoon_returns_nothing_instead_of_nan():
    t = pd.concat([rows("B", "2024-07-24", 0.6)])
    x, info = fold_typhoon_predict(t, cut="2024-06-30", test_names=["B"])
    assert len(x) == 0 and info["chosen"] is None
