import numpy as np

from research import spatial


def test_weights_decay_with_distance_rows_normalised_isolated_zero():
    D = np.array([[0, 1, 2, 9],
                  [1, 0, 1, 9],
                  [2, 1, 0, 9],
                  [9, 9, 9, 0]], float)
    W = spatial.weights(D, lam=1.0, max_d=3)
    assert np.allclose(np.diag(W), 0)
    assert W[0, 1] > W[0, 2] > 0                       # closer neighbour weighs more
    assert np.allclose(W[:3].sum(1), 1)
    assert np.allclose(W[3], 0)                        # nobody within max_d


def test_hops_follow_the_lines_including_transfers():
    lines = [["A", "B", "C"], ["D", "B"]]
    H = spatial.hop_matrix(["A", "C", "D"], lines)
    assert H.tolist() == [[0, 2, 2], [2, 0, 2], [2, 2, 0]]


def test_real_network_names_resolve():
    names = ["BL板橋", "Y板橋", "台北車站", "中山", "大橋頭站", "淡水"]
    H = spatial.hop_matrix(names)
    i = {n: k for k, n in enumerate(names)}
    assert H[i["BL板橋"], i["Y板橋"]] == 0             # two codes of one transfer station
    assert H[i["台北車站"], i["中山"]] == 1
    assert np.isfinite(H).all()                         # every station is on the network graph (大橋頭站 alias)
    K = spatial.km_matrix(names)
    assert K[i["BL板橋"], i["Y板橋"]] < 0.5 and 0.3 < K[i["台北車站"], i["中山"]] < 2


def test_all_120_stations_connected_incl_new_xinyi_extension():
    import json
    from research import ROOT
    names = [r["name"] for r in json.load(open(ROOT / "site" / "data" / "stations.json", encoding="utf-8"))]
    H = spatial.hop_matrix(names)
    assert len(names) == 120 and np.isfinite(H).all()
    i = {n: k for k, n in enumerate(names)}
    assert H[i["象山"], i["廣慈/奉天宮"]] == 1


def test_spatial_lag_formula():
    D = np.array([[0, 1, 3], [1, 0, 2], [3, 2, 0]], float)
    W = spatial.weights(D, lam=1.0, max_d=3)
    S = np.array([[0.5, 0.5, 0.5], [1.0, 0.0, 0.0]])
    assert np.allclose(spatial.spatial_lag(S, W, 0.0), S)
    assert np.allclose(spatial.spatial_lag(S[:1], W, 0.3), S[:1] * 1.3)    # equal scores: scaled by 1 + rho
    out = spatial.spatial_lag(S[1:], W, 0.5)[0]
    assert out[1] > out[2] > 0                                            # nearer neighbour moves more


def test_prediction_update_never_reads_actuals():
    import pandas as pd
    names = ["A", "B", "C"]
    D = np.array([[0, 1, 3], [1, 0, 2], [3, 2, 0]], float)
    W = spatial.weights(D, lam=1.0, max_d=3)
    df = pd.DataFrame({"date": pd.Timestamp("2024-07-24"), "hour": 8, "o": names,
                       "p": [50.0, 100.0, 100.0], "base": [100.0, 100.0, 100.0]})   # no 'n' column at all
    out = spatial.update_predictions(df, "p", "base", W, names, rho=0.5)
    # A drops (score < 0); its neighbours have score 0, so A itself is unchanged, B (near) drops more than C
    assert len(out) == 3 and np.isclose(out[0], 50) and out[1] < 100 and 0 < abs(out[2] - 100) < abs(out[1] - 100)


def test_station_missing_from_the_weight_matrix_keeps_its_prediction():
    import pandas as pd
    names = ["A", "B"]
    W = spatial.weights(np.array([[0, 1], [1, 0]], float), lam=1.0, max_d=3)
    df = pd.DataFrame({"date": pd.Timestamp("2026-09-01"), "hour": 8, "o": ["A", "B", "NEW"],
                       "p": [50.0, 100.0, 70.0], "base": [100.0, 100.0, 100.0]})
    out = spatial.update_predictions(df, "p", "base", W, names, rho=0.5)
    assert np.isclose(out[2], 70.0) and out[1] < 100


def test_lag_feature_is_the_weighted_neighbour_average_per_day_and_hour():
    import pandas as pd
    names = ["A", "B", "C"]
    D = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]], float)
    W = spatial.weights(D, lam=1.0, max_d=1)                     # A-B, B-A/C, C-B
    df = pd.DataFrame({"date": pd.Timestamp("2024-07-24"), "hour": 8, "o": ["A", "B", "C", "NEW"],
                       "x": [10.0, 20.0, 40.0, 7.0]})
    out = spatial.lag_feature(df, "x", W, names)
    assert np.allclose(out[:3], [20.0, 25.0, 20.0])               # B's neighbours A, C equally weighted
    assert np.isclose(out[3], 7.0)                                # unknown station keeps its own value


def test_lag_feature_renormalises_over_available_neighbours_and_falls_back():
    import pandas as pd
    names = ["A", "B", "C"]
    D = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]], float)
    W = spatial.weights(D, lam=1.0, max_d=1)
    df = pd.DataFrame({"date": pd.Timestamp("2024-07-24"), "hour": 8, "o": names, "x": [np.nan, 20.0, 40.0]})
    out = spatial.lag_feature(df, "x", W, names)
    assert np.isclose(out[1], 40.0)            # B: neighbour A missing -> average of the available one (C)
    df2 = df.assign(x=[10.0, np.nan, 40.0])
    out2 = spatial.lag_feature(df2, "x", W, names)
    assert np.isclose(out2[0], 10.0)           # A's only neighbour B missing -> A keeps its own value, not 0
