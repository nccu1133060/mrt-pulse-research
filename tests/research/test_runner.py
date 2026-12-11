import pandas as pd
import pytest

from research.run_walkforward import should_skip, check_table


def test_resume_skips_only_complete_runs_with_the_same_config():
    cfg = {"models": ["m0", "m4"], "table": "t.pkl"}
    res = {"F1": {"config": cfg, "metrics": {}}}
    assert should_skip(res, "F1", cfg, pred_exists=True)
    assert not should_skip(res, "F1", cfg, pred_exists=False)                         # predictions missing
    assert not should_skip({}, "F1", cfg, pred_exists=True)                           # metrics never written
    assert not should_skip(res, "F1", {**cfg, "models": ["m0", "m2", "m4"]}, True)    # different models
    assert not should_skip(res, "F1", {**cfg, "table": "other.pkl"}, True)            # different table


def test_tables_without_2023_are_refused():
    ok = pd.DataFrame({"date": pd.to_datetime(["2023-01-01", "2026-10-31"])})
    check_table(ok)
    with pytest.raises(ValueError):
        check_table(pd.DataFrame({"date": pd.to_datetime(["2024-01-01", "2026-10-31"])}))


def test_needed_columns_cover_models_typhoon_module_and_evaluation():
    from research.run_walkforward import needed_columns, KEEP
    import typhoon_v2 as tv
    feats = ["lag7", "med4", "holiday_type", "fc_precip_day"]
    cols = needed_columns(feats)
    for c in feats + KEEP + tv.COLS + ["typhoon_name", "base_adj", "mean4", "lag1d", "sun4", "is_makeup_workday",
                                       "typhoon_p1", "typhoon_p2", "nye", "st_weekend_ratio"]:
        assert c in cols, c


def test_typhoon_values_can_overwrite_float32_model_columns():
    import numpy as np
    from research.run_walkforward import put_rows
    out = pd.DataFrame({"m4": np.array([1.0, 2.0, 3.0], dtype="float32")})
    hit = np.array([False, True, True])
    put_rows(out, ["m4"], hit, np.array([76.21219178, 109.80921367]))
    assert out.m4.dtype == "float64" and np.isclose(out.m4.iloc[2], 109.80921367)


def _synthetic_table():
    import numpy as np
    rng = np.random.default_rng(0)
    rows = []
    days = pd.date_range("2024-05-01", "2024-08-31", freq="D")
    ty = {pd.Timestamp("2024-06-10"): "A", pd.Timestamp("2024-06-20"): "B", pd.Timestamp("2024-06-25"): "C",
          pd.Timestamp("2024-07-24"): "D"}
    for d in days:
        for o in ("S1", "S2"):
            for h in (8, 18):
                base = 1000.0 if o == "S1" else 100.0
                t = d in ty
                rows.append({"o": o, "hour": h, "date": d, "dow": d.dayofweek, "n": base * (0.2 if t else 1) * rng.lognormal(0, .05),
                             "med4": base, "mean4": base, "lag1d": base, "base_adj": base, "sun4": base, "lag7": base,
                             "holiday_type": "none", "is_makeup_workday": 0, "typhoon_off": int(t), "typhoon_p1": 0,
                             "typhoon_p2": 0, "nye": 0, "st_weekend_ratio": 0.8, "fc_precip_day": 30.0 if t else 1.0,
                             "typhoon_name": ty.get(d, ""), "typhoon_day_idx": int(t), "zone": "z", "fc_wind_gust": 20.0,
                             "fc_precip_mm": 1.0, "fc_gust_day_max": 40.0, "st_am_share": .5})
    g = pd.DataFrame(rows)
    g["holiday_type"] = g.holiday_type.astype("category")
    g["o"] = g.o.astype("category")
    g["y"] = np.log1p(g.n)
    return g


def test_run_fold_end_to_end_on_synthetic_data(monkeypatch):
    import numpy as np
    import research.run_walkforward as rw
    import train_tabular as tt
    monkeypatch.setitem(rw.FOLDS, "T", ("2024-06-30", "2024-07-01", "2024-08-31"))
    monkeypatch.setattr(tt, "XGB_ROUNDS", 20)
    g = _synthetic_table()
    has_hist = pd.Series(True, index=g.index)
    has_hist[(g.o == "S2") & (g.date == "2024-08-01")] = False             # a cold-start row
    fit, sc = rw.split(g, "T", has_hist)
    cold = ~has_hist.loc[sc.index].values
    feats = ["lag7", "med4", "hour", "typhoon_off", "fc_precip_day"]
    out, info, timing = rw.run_fold(fit, sc, cold, feats, "T", ["m0", "m1", "m2", "m3", "m4"], rw.typhoon_rows(g))
    assert info["train"] == ["A", "B", "C"] and info["typhoons"] == ["D"]
    for m in ("m0", "m1", "m2", "m3", "m4", "m4_raw"):
        assert np.isfinite(out[m]).all() and (out[m] >= 0).all(), m
    d = out[out.typhoon_off == 1]
    assert np.allclose(d.m2, d.m4) and np.allclose(d.m3, d.m4)              # same typhoon module for M2-M4
    assert np.isclose(out.loc[cold, "m4"], out.loc[cold, "m1"]).all()


def test_metrics_only_runs_resume_without_a_prediction_file():
    from research.run_walkforward import should_skip
    cfg = {"models": ["m4"], "table": "t.pkl", "extra": ["rain"], "metrics_only": True}
    assert should_skip({"F1": {"config": cfg}}, "F1", cfg, pred_exists=False)


def test_parse_kv_types_values():
    from research.run_walkforward import parse_kv
    assert parse_kv("num_leaves=63,learning_rate=0.08,feature_fraction=0.6") == \
        {"num_leaves": 63, "learning_rate": 0.08, "feature_fraction": 0.6}
    assert parse_kv("") == {}


def test_merge_update_replaces_only_the_rerun_columns_by_key():
    import numpy as np
    from research.run_walkforward import merge_update
    old = pd.DataFrame({"o": ["A", "B"], "hour": [8, 8], "date": pd.to_datetime(["2024-07-01"] * 2),
                        "n": [10.0, 20.0], "m3": [1.0, 2.0], "m4": [5.0, 6.0]})
    new = old[["o", "hour", "date"]].iloc[::-1].assign(m3=[22.0, 11.0])          # different row order
    out = merge_update(old, new, ["m3"])
    assert out.m3.tolist() == [11.0, 22.0] and out.m4.tolist() == [5.0, 6.0]


def test_shap_groups_sum_contributions_by_feature_group():
    import numpy as np
    from research.run_walkforward import shap_by_group
    feats = ["lag7", "med4", "typhoon_off", "fc_precip_day"]
    contrib = np.array([[1.0, -1.0, 2.0, 0.5, 9.0], [1.0, 1.0, -2.0, 0.5, 9.0]])   # last column = bias
    r = shap_by_group(contrib, feats)
    assert np.isclose(r["歷史人數（過去幾週同時段）"], 2.0)                       # mean |1|+|1| over lag7, med4
    assert np.isclose(r["颱風"], 2.0) and np.isclose(r["天氣（預報雨量）"], 0.5)


def test_xgb_fit_predict_can_return_the_model():
    import numpy as np
    import train_tabular as tt
    rng = np.random.default_rng(0)
    g = pd.DataFrame({"a": rng.normal(size=200), "med4": 100.0, "mean4": 100.0, "lag1d": 100.0, "base_adj": 100.0})
    g["n"] = np.expm1(5 + g.a); g["y"] = np.log1p(g.n)
    old = tt.XGB_ROUNDS
    tt.XGB_ROUNDS = 5
    try:
        p, imp, model = tt.fit_predict("xgb_l1w", g, g, ["a"], return_model=True)
    finally:
        tt.XGB_ROUNDS = old
    assert len(p) == 200 and hasattr(model, "predict")


def test_shap_result_survives_the_typhoon_module(monkeypatch):
    import research.run_walkforward as rw
    import train_tabular as tt
    monkeypatch.setitem(rw.FOLDS, "T", ("2024-06-30", "2024-07-01", "2024-08-31"))
    monkeypatch.setattr(tt, "XGB_ROUNDS", 5)
    monkeypatch.setattr(rw, "SHAP_SAMPLE", 50)
    g = _synthetic_table()
    has_hist = pd.Series(True, index=g.index)
    fit, sc = rw.split(g, "T", has_hist)
    out, info, _ = rw.run_fold(fit, sc, ~has_hist.loc[sc.index].values, ["lag7", "med4", "hour"], "T", ["m4"],
                               rw.typhoon_rows(g))
    assert "shap" in info and info["typhoons"] == ["D"]


def test_merge_update_refuses_a_different_row_set():
    import pytest
    from research.run_walkforward import merge_update
    old = pd.DataFrame({"o": ["A", "B"], "hour": [8, 8], "date": pd.to_datetime(["2024-07-01"] * 2),
                        "n": [10.0, 20.0], "m3": [1.0, 2.0]})
    with pytest.raises(ValueError):
        merge_update(old, old.iloc[:1].assign(m3=[5.0]), ["m3"])


def test_update_columns_include_m4_raw_with_m4():
    from research.run_walkforward import update_columns
    assert update_columns(["m4"], ["o", "m4", "m4_raw"]) == ["m4", "m4_raw"]
    assert update_columns(["m3"], ["o", "m3"]) == ["m3"]


def test_slim_table_is_reused_when_the_full_table_was_deleted(monkeypatch):
    from pathlib import Path
    import research.run_walkforward as rw
    d = Path(__file__).parent / "_tmp" / "data" / "processed"
    d.mkdir(parents=True, exist_ok=True)
    (d / "t_slim.pkl").write_bytes(b"x")
    monkeypatch.setattr(rw, "ROOT", d.parents[1])
    assert rw.slim_table("t.pkl") == d / "t_slim.pkl"          # no rebuild, no error
