import numpy as np
import pandas as pd

from research import analyze


def test_network_day_mape():
    df = pd.DataFrame({"date": pd.to_datetime(["2024-07-01"] * 2 + ["2024-07-02"] * 2),
                       "n": [60.0, 40.0, 100.0, 100.0], "p": [55.0, 55.0, 150.0, 150.0]})
    # day 1: 110 vs 100 -> 10%; day 2: 300 vs 200 -> 50%; mean 30%
    assert np.isclose(analyze.network_day_mape(df, "p"), 30.0)


def test_pair_correlations_separate_neighbours_same_type_and_random():
    # residuals: stations 0,1 adjacent and move together; 2,3 same type as 0 but far, move with a type factor
    rng = np.random.default_rng(0)
    T = 400
    local = rng.normal(0, 1, T)
    typef = rng.normal(0, 1, T)
    R = np.c_[local + typef, local + typef, typef + rng.normal(0, 1, T), typef + rng.normal(0, 1, T),
              rng.normal(0, 1, T)]
    H = np.array([[0, 1, 5, 6, 3], [1, 0, 4, 5, 3], [5, 4, 0, 1, 3], [6, 5, 1, 0, 3], [3, 3, 3, 3, 0]], float)
    types = np.array(["a", "a", "a", "a", "b"])
    r = analyze.pair_correlations(R, H, types, rng=np.random.default_rng(1))
    assert r["相鄰站"] > r["同類型但不相鄰"] > r["隨機兩站"] - 0.05


def _fold(start, rng, names, scale):
    rows = []
    for d in pd.date_range(start, periods=10, freq="D"):
        common = rng.normal(0, 0.2)
        for o in names:
            for h in (8, 18):
                b = 1000.0
                rows.append({"date": d, "hour": h, "o": o, "m1": b, "m4": b * np.exp(common * 0.5),
                             "n": b * np.exp(common * scale), "typhoon_off": 0})
    return pd.DataFrame(rows)


def test_spatial_parameters_use_only_earlier_folds():
    rng = np.random.default_rng(0)
    names = ["台北車站", "中山", "雙連", "民權西路"]
    order = ["F0", "F1", "F2"]
    preds = {f: _fold(s, rng, names, 1.0) for f, s in zip(order, ["2024-01-20", "2024-07-01", "2025-01-01"])}
    grid = {"dist": [("hops", 1.0, 2)], "rho": [0.0, 0.5, 1.0]}
    res = analyze.spatial_time_ordered(preds, order, names, grid)
    assert res["F0"]["rho"] == 0.0 and res["F0"]["learned_on"] == []
    assert res["F1"]["learned_on"] == ["F0"] and res["F2"]["learned_on"] == ["F0", "F1"]
    changed = {k: v.copy() for k, v in preds.items()}
    changed["F2"]["n"] = changed["F2"]["n"] * 0.1                     # future actuals change
    res2 = analyze.spatial_time_ordered(changed, order, names, grid)
    assert res["F1"]["rho"] == res2["F1"]["rho"]
    assert np.allclose(preds["F1"]["m4s"], changed["F1"]["m4s"])


def test_analysis_refuses_metrics_only_or_missing_runs(monkeypatch):
    import json
    import pytest
    from pathlib import Path
    tmp_path = Path(__file__).parent / "_tmp"          # the system temp folder is not writable on this machine
    tmp_path.mkdir(exist_ok=True)
    monkeypatch.setattr(analyze, "OUT", tmp_path)
    (tmp_path / "metrics_x.json").write_text(json.dumps({"F1": {"config": {"models": ["m4"], "metrics_only": True}}}))
    with pytest.raises(ValueError):
        analyze.check_run("x", ["F1"])


def test_command_line_entry_runs_from_the_repo_root():
    import subprocess, sys
    from research import ROOT
    r = subprocess.run([sys.executable, "src/research/analyze.py", "__no_such_tag__"], cwd=ROOT,
                       capture_output=True, text=True)
    assert "No module named 'research'" not in r.stderr


def test_output_name_keeps_grid_variants_apart():
    assert analyze.output_path("main22").name == "analysis_main22.json"
    assert analyze.output_path("main22", "_grid16").name == "analysis_main22_grid16.json"


def test_typhoon_spatial_parameters_are_chosen_on_the_other_typhoons():
    rng = np.random.default_rng(3)
    names = ["台北車站", "中山", "雙連", "民權西路"]
    rows = []
    for name, d in (("A", "2024-07-24"), ("B", "2024-10-02"), ("C", "2026-07-10")):
        for o in names:
            for h in (8, 18):
                rows.append({"date": pd.Timestamp(d), "hour": h, "o": o, "m1": 1000.0, "m4": 300.0,
                             "n": 300.0 * rng.lognormal(0, 0.3), "typhoon_off": 1, "typhoon_name": name})
    df = pd.DataFrame(rows)
    grid = {"dist": [("hops", 1.0, 2)], "rho": [0.0, 0.5]}
    r1 = analyze.typhoon_spatial_nested(df, names, grid)
    changed = df.copy()
    changed.loc[changed.typhoon_name == "A", "n"] *= 5               # the held-out typhoon's own actuals
    r2 = analyze.typhoon_spatial_nested(changed, names, grid)
    assert r1["逐場"]["A"]["選到"] == r2["逐場"]["A"]["選到"]
    assert set(r1["逐場"]) == {"A", "B", "C"}
