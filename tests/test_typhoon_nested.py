import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "v2"))

from typhoon_nested import nested_loto  # noqa: E402
import typhoon_v2 as tv  # noqa: E402


def make_rows(name, date, ratio, rain=10.0, stations=("S1", "S2"), hours=(8, 9)):
    """station-hour rows of one typhoon day with actual = base x ratio"""
    rows = []
    for o in stations:
        for hr in hours:
            rows.append({"o": o, "hour": hr, "date": pd.Timestamp(date), "base": 1000.0, "n": 1000.0 * ratio,
                         "typhoon_name": name, "typhoon_day_idx": 1, "dow": 2, "fc_wind_gust": 40.0,
                         "fc_precip_mm": 1.0, "fc_precip_day": rain, "fc_gust_day_max": 60.0})
    return pd.DataFrame(rows)


def test_predict_spec_constant_uses_training_ratio_only():
    t = pd.concat([make_rows("A", "2024-07-24", 0.2), make_rows("B", "2024-10-02", 0.2),
                   make_rows("C", "2025-08-01", 0.9)])
    h = tv.hourly_table(t)
    tr, te = h[h.name != "C"], h[h.name == "C"]
    ttr, tte = t[t.typhoon_name != "C"], t[t.typhoon_name == "C"]

    x = tv.predict_spec(tr, te, ttr, tte, tv.SPECS["常數（其他颱風平均）"])

    assert len(x) == len(tte)
    # C's own ratio (0.9) must not leak in: prediction = base x 0.2 from A and B
    assert np.allclose(x.p, 200.0)


def pooled_wape(x):
    return float(np.abs(x.n - x.p).sum() / x.n.sum() * 100)


def test_outer_typhoon_never_used_for_selection_or_training():
    names = ["A", "B", "C", "D"]

    def predict(spec, train, test):
        return pd.DataFrame({"n": [100.0], "p": [100.0]})

    out = nested_loto(names, ["s1", "s2"], predict, pooled_wape)

    assert [r["name"] for r in out] == names
    for r in out:
        held = r["name"]
        # inner loop: 3 remaining typhoons x 2 specs, none may see the outer typhoon
        assert len(r["inner_calls"]) == 6
        for spec, train, test in r["inner_calls"]:
            assert held not in train and test != held
        spec, train, test = r["outer_call"]
        assert test == held and held not in train and set(train) == set(names) - {held}


def test_each_outer_fold_picks_its_own_inner_best_spec():
    # "s1" is perfect when typhoon A is in the training set, 50% off otherwise; "s2" is always 20% off.
    names = ["A", "B", "C", "D"]

    def predict(spec, train, test):
        if spec == "s1":
            p = 100.0 if "A" in train else 150.0
        else:
            p = 120.0
        return pd.DataFrame({"n": [100.0], "p": [p]})

    out = {r["name"]: r for r in nested_loto(names, ["s1", "s2"], predict, pooled_wape)}

    # without A, s1 is always 50% off in the inner loop -> s2 wins
    assert out["A"]["chosen"] == "s2"
    assert out["A"]["inner_scores"] == {"s1": 50.0, "s2": 20.0}
    # with A in the pool, s1 misses only the inner fold that holds A out: 50/3 < 20
    for nm in "BCD":
        assert out[nm]["chosen"] == "s1"
        assert round(out[nm]["inner_scores"]["s1"], 2) == 16.67
    # the reported outer error comes from the chosen spec refit on all other typhoons
    assert pooled_wape(out["A"]["outer"]) == 20.0
    assert pooled_wape(out["B"]["outer"]) == 0.0


def test_make_predict_trains_only_on_listed_typhoons():
    from typhoon_nested import make_predict
    t = pd.concat([make_rows("A", "2024-07-24", 0.2), make_rows("B", "2024-10-02", 0.6),
                   make_rows("C", "2025-08-01", 0.9)])
    predict = make_predict(t, {"const": tv.SPECS["常數（其他颱風平均）"]})

    x = predict("const", ["A"], "C")

    assert set(x.typhoon_name) == {"C"}
    assert np.allclose(x.p, 200.0)          # only A's ratio 0.2, B (0.6) is excluded


def test_score_ignores_rows_before_start():
    from typhoon_nested import score_from
    x = pd.DataFrame({"date": pd.to_datetime(["2023-08-03", "2024-07-24"]), "n": [100.0, 100.0],
                      "p": [300.0, 110.0]})
    assert score_from(x, "2024-01-01") == 10.0


def test_cluster_shrinkage_pulls_sparse_stations_to_their_cluster_not_to_zero():
    # cluster c: station A has 1 day at +ratio, B has 4 days; both far above the network
    rows = []
    for i, (d, ratio_a, ratio_b) in enumerate([("2024-07-24", 0.6, 0.6), ("2024-07-25", None, 0.6),
                                               ("2024-10-02", None, 0.6), ("2024-10-03", None, 0.6)]):
        for o, r in (("A", ratio_a), ("B", ratio_b), ("C", 0.2), ("D", 0.2)):
            if r is None:
                continue
            rows.append({"o": o, "hour": 8, "date": pd.Timestamp(d), "n": 1000.0 * r, "base": 1000.0})
    t = pd.DataFrame(rows)
    clusters = {"A": "c", "B": "c", "C": "k", "D": "k"}
    plain = tv.station_factor(t)
    shr = tv.station_factor_cluster(t, clusters)
    # plain shrinks A toward 0 (the network); cluster shrinkage keeps A close to its cluster mate B
    assert shr["A"] > plain["A"]
    assert abs(shr["A"] - shr["B"]) < abs(plain["A"] - plain["B"])


def test_interval_coverage_is_nominal_when_residuals_match():
    from typhoon_nested import interval_coverage
    rng = np.random.default_rng(0)
    def frame(n):
        p = rng.uniform(100, 1000, n)
        return pd.DataFrame({"date": pd.Timestamp("2024-07-24"), "p": p, "n": (p + 1) * np.exp(rng.normal(0, 0.3, n)) - 1})
    cov = interval_coverage(frame(20000), frame(20000), level=0.9)
    assert abs(cov["站×時涵蓋率"] - 0.9) < 0.02
    assert cov["區間（log 殘差）"][0] < 0 < cov["區間（log 殘差）"][1]


def test_nested_loto_keeps_the_inner_predictions_of_the_chosen_spec():
    names = ["A", "B", "C"]

    def predict(spec, train, test):
        return pd.DataFrame({"n": [100.0], "p": [100.0 if spec == "s1" else 150.0], "test": [test]})

    out = nested_loto(names, ["s1", "s2"], predict, pooled_wape)
    r = out[0]
    assert r["chosen"] == "s1" and set(r["inner_pred"].test) == {"B", "C"}
