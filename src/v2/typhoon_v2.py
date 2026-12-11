"""Typhoon day-off module v2: predict each hour's network ratio to the Sunday baseline from the DAY-AHEAD
hourly forecast (gust, rain), then station-hour prediction = sun4 x ratio(hour) [x station-type factor].

Evaluated leave-one-typhoon-out on the 10 typhoon day-off days 2023-2026 (6 typhoons) against the frozen
walk-forward model (results/v2/wf_fixed_*.pkl). 2023 卡努 uses observed weather as a forecast stand-in.
Usage: python src/v2/typhoon_v2.py            # leave-one-typhoon-out comparison of 8 specs
       python src/v2/typhoon_v2.py --apply    # wf_fixed_* -> wf_final_* (strict time order), walkforward_final.json
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "v2"
COLS = ["o", "hour", "date", "n", "typhoon_off", "typhoon_name", "typhoon_day_idx", "sun4", "base_adj", "dow",
        "zone", "fc_wind_gust", "fc_precip_mm", "fc_precip_day", "fc_gust_day_max", "st_weekend_ratio", "st_am_share"]


def load():
    g = pd.read_pickle(ROOT / "data" / "processed" / "model_table_allwx.pkl")
    t = g.loc[g.typhoon_off > 0, [c for c in COLS if c in g.columns]].copy()
    del g
    t["o"] = t.o.astype(str)
    P = pd.concat([pd.read_pickle(RES / f"wf_fixed_{f}.pkl")[["o", "hour", "date", "model"]] for f in ["F1", "F2", "F3", "MAIN"]])
    P["o"] = P.o.astype(str)
    t = t.merge(P, on=["o", "hour", "date"], how="left")
    t["base"] = t.sun4.fillna(t.base_adj).fillna(0)
    return t


def hourly_table(t):
    """network-hour points: ratio to Sunday baseline + forecast weather (mean over zones, Taipei-weighted by base)"""
    t = t.copy()
    t["wg"] = t.fc_wind_gust * t.base
    t["wr"] = t.fc_precip_mm * t.base
    h = t.groupby(["date", "hour"]).agg(n=("n", "sum"), base=("base", "sum"), wg=("wg", "sum"), wr=("wr", "sum"),
                                        name=("typhoon_name", "first"), dow=("dow", "first"),
                                        idx=("typhoon_day_idx", "max"), rain_day=("fc_precip_day", "mean"),
                                        gust_day=("fc_gust_day_max", "max")).reset_index()
    h["gust"], h["rain"] = h.wg / h.base, h.wr / h.base
    h = h.sort_values(["date", "hour"])
    # smoothed forecast around the hour (people react to the storm over a few hours)
    for c in ("gust", "rain"):
        h[c + "3"] = h.groupby("date")[c].transform(lambda s: s.rolling(3, center=True, min_periods=1).mean())
    h["ratio"] = (h.n / h.base).clip(0.02, 3)
    h["sat"] = (h.dow == 5).astype(float)
    h["late"] = h.hour.isin([0, 1, 22, 23]).astype(float)
    return h


SPECS = {   # name -> (regression features, use hour shape, use station factor)
    "常數（其他颱風平均）": ([], False, False),
    "全天最大陣風": (["lg_day"], False, False),
    "逐時陣風＋雨量": (["lg3", "lr3"], False, False),
    "逐時雨量": (["lr3"], False, False),
    "全天雨量": (["lr_day"], False, False),
    "全天雨量＋時段形狀": (["lr_day"], True, False),
    "全天雨量＋時段形狀＋車站係數": (["lr_day"], True, True),
    "常數＋時段形狀＋車站係數": ([], True, True),
}
# candidate added 2026-12 (REVIEW_NOTES 5.6/5.8): station factor pooled toward its K-means cluster. Only used by
# typhoon_nested.py --with-cluster, so the walk-forward runs (which select among SPECS) are unchanged.
CLUSTER_SPEC = {"全天雨量＋時段形狀＋群收縮車站係數": (["lr_day"], True, "cluster")}
SHRINK_H, SHRINK_S = 2.0, 3.0      # pseudo-days pulling hour shape / station factor toward 0


def hour_shape(htr):
    """mean over training days of log(ratio_h) - log(day ratio), shrunk toward 0; volume-weighted day ratio"""
    d = htr.groupby("date").apply(lambda x: np.log(x.n.sum() / x.base.sum()))
    dev = np.log(htr.ratio) - htr.date.map(d)
    g = dev.groupby(htr.hour)
    return (g.sum() / (g.count() + SHRINK_H)).to_dict()


def station_factor(ttr):
    """per station: log(station day ratio) - log(network day ratio), averaged over training days, shrunk"""
    sd = ttr.groupby(["date", "o"])[["n", "base"]].sum()
    nd = ttr.groupby("date")[["n", "base"]].sum()
    sd = sd[sd.base > 500]
    dev = np.log((sd.n + 50) / (sd.base + 50)) - np.log(nd.n / nd.base).reindex(sd.index.get_level_values(0)).values
    g = dev.groupby(level=1)
    return (g.sum() / (g.count() + SHRINK_S)).to_dict()



def station_factor_cluster(ttr, clusters, k=SHRINK_S):
    """like station_factor, but each station is shrunk toward its behavioural cluster's mean deviation
    (empirical Bayes partial pooling) instead of toward 0; clusters: station -> cluster id"""
    sd = ttr.groupby(["date", "o"])[["n", "base"]].sum()
    nd = ttr.groupby("date")[["n", "base"]].sum()
    sd = sd[sd.base > 500]
    dev = np.log((sd.n + 50) / (sd.base + 50)) - np.log(nd.n / nd.base).reindex(sd.index.get_level_values(0)).values
    st = dev.groupby(level=1).agg(["sum", "count"])
    cl = st.index.map(lambda o: clusters.get(o, "new"))
    cmean = (st["sum"].groupby(cl).sum() / st["count"].groupby(cl).sum())
    prior = cmean.reindex(cl).values
    return ((st["sum"] + k * prior) / (st["count"] + k)).to_dict()


def load_clusters():
    f = ROOT / "data" / "processed" / "station_clusters.csv"
    c = pd.read_csv(f)
    return dict(zip(c.o.astype(str), c.cluster.astype(str)))


def design(h, feats):
    X = pd.DataFrame({"c": 1.0}, index=h.index)
    X["lg_day"] = np.log1p(h.gust_day)
    X["lr_day"] = np.log1p(h.rain_day)
    X["lg3"] = np.log1p(h.gust3)
    X["lr3"] = np.log1p(h.rain3)
    X["sat"] = h.sat
    return X[["c"] + feats].values.astype(float)


def fit_ratio(htr, hte, feats, ridge=1.0):
    w = htr.base.values                                   # weight by volume (WAPE counts people)
    X, y = design(htr, feats), np.log(htr.ratio.values)
    A = X.T @ (X * w[:, None]) + ridge * np.diag([0] + [1] * (X.shape[1] - 1)) * w.mean()
    b = np.linalg.solve(A, X.T @ (y * w))
    return np.exp(design(hte, feats) @ b), b


def wape(a, p):
    return float(np.abs(a - p).sum() / a.sum() * 100)


def predict_spec(tr, te, ttr, tte, spec):
    """Fit one spec on training typhoons (tr: network-hour, ttr: station-hour) and predict the test rows
    tte; returns tte rows with predicted ratio r and prediction p."""
    f, use_h, use_s = spec
    if use_h:   # fit the day-level regression on day totals, then add the hour shape
        dtr = tr.groupby("date").agg(n=("n", "sum"), base=("base", "sum"), rain_day=("rain_day", "first"),
                                     gust_day=("gust_day", "first"), gust3=("gust3", "mean"),
                                     rain3=("rain3", "mean"), sat=("sat", "first"))
        dtr["ratio"] = dtr.n / dtr.base
        r, _ = fit_ratio(dtr, te, f)
        r = r * np.exp(te.hour.map(hour_shape(tr)).fillna(0).values)
    else:
        r, _ = fit_ratio(tr, te, f)
    x = tte.merge(te.assign(r=np.clip(r, 0.03, 1.2))[["date", "hour", "r"]], on=["date", "hour"])
    x["p"] = x.base * x.r
    if use_s == "cluster":
        x["p"] *= np.exp(x.o.map(station_factor_cluster(ttr, load_clusters())).fillna(0))
    elif use_s:
        x["p"] *= np.exp(x.o.map(station_factor(ttr)).fillna(0))
    return x


def main():
    t = load()
    h = hourly_table(t)
    names = sorted(h.name.unique(), key=lambda n: h.loc[h.name == n, "date"].min())
    print("typhoons:", names)
    res = {k: [] for k in SPECS}
    for nm in names:                                   # leave one typhoon out
        tr, te = h[h.name != nm], h[h.name == nm]
        ttr, tte = t[t.typhoon_name != nm], t[t.typhoon_name == nm].copy()
        for k, spec in SPECS.items():
            res[k].append(predict_spec(tr, te, ttr, tte, spec))
    res = {k: pd.concat(v) for k, v in res.items()}
    ev = lambda x: x[x.date >= "2024-01-01"]           # 卡努 2023 has no walk-forward model prediction
    base = res[list(SPECS)[0]]
    out = {}
    for k, x, col in [("現在的模型", base, "model"), ("週日基準（不調整）", base, "base")] + [(k, x, "p") for k, x in res.items()]:
        y = ev(x)
        r = {"2024–26（9天）": wape(y.n, y[col]), "2026（4天）": wape(y[y.date >= "2026"].n, y[y.date >= "2026"][col]),
             "預測÷實際": float(y[col].sum() / y.n.sum())}
        for nm in names[1:]:
            z = y[y.typhoon_name == nm]
            r[nm] = wape(z.n, z[col])
        out[k] = r
    df = pd.DataFrame(out).T.round(2)
    pd.set_option("display.width", 250)
    print(df.to_string())
    day = {k: ev(x).groupby("date").apply(lambda z: round(float(z.p.sum() / z.n.sum()), 2)) for k, x in res.items()
           if k in ("全天雨量＋時段形狀＋車站係數", "常數＋時段形狀＋車站係數")}
    day["現在的模型"] = ev(base).groupby("date").apply(lambda z: round(float(z.model.sum() / z.n.sum()), 2))
    print("\npredicted / actual by day:\n", pd.DataFrame(day).to_string())
    (RES / "typhoon_v2_loto.json").write_text(df.to_json(force_ascii=False, indent=1), encoding="utf-8")
    return res


FINAL = (["lr_day"], True, True)     # chosen spec: daily rain forecast + hour shape + station factor


def predict_typhoon(h_tr, t_tr, h_te, t_te, spec=FINAL):
    """fit on past typhoon days only; return station-hour predictions for t_te rows"""
    f, use_h, use_s = spec
    dtr = h_tr.groupby("date").agg(n=("n", "sum"), base=("base", "sum"), rain_day=("rain_day", "first"),
                                   gust_day=("gust_day", "first"), gust3=("gust3", "mean"),
                                   rain3=("rain3", "mean"), sat=("sat", "first"))
    dtr["ratio"] = dtr.n / dtr.base
    r, b = fit_ratio(dtr, h_te, f)
    if use_h:
        r = r * np.exp(h_te.hour.map(hour_shape(h_tr)).fillna(0).values)
    x = t_te.merge(h_te.assign(r=np.clip(r, 0.03, 1.2))[["date", "hour", "r"]], on=["date", "hour"], how="left")
    p = x.base * x.r
    if use_s:
        p = p * np.exp(x.o.map(station_factor(t_tr)).fillna(0))
    return p.values, b


def walkforward_apply(src_tag="fixed", dst_tag="final"):
    """Replace the XGBoost prediction on typhoon day-off rows by the typhoon module, trained only on
    typhoon days BEFORE each fold's training cut (same cuts as walkforward.py). Keeps the XGBoost value
    in column model_xgb. Writes wf_{dst_tag}_*.pkl and walkforward_{dst_tag}.json."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from common import evaluate, save
    folds = {"F1": "2024-06-30", "F2": "2024-12-31", "F3": "2025-06-30", "MAIN": "2025-12-31"}
    t = load()
    h = hourly_table(t)
    res, cols = {}, ["baseline", "baseline_adj", "model"]
    for f, cut in folds.items():
        p = pd.read_pickle(RES / f"wf_{src_tag}_{f}.pkl")
        p["model_xgb"] = p.model
        ty_dates = sorted(set(p.date[p.typhoon_off > 0]))
        if ty_dates:
            h_tr, t_tr = h[h.date <= cut], t[t.date <= cut]
            h_te, t_te = h[h.date.isin(ty_dates)], t[t.date.isin(ty_dates)]
            pred, b = predict_typhoon(h_tr, t_tr, h_te, t_te)
            key = pd.MultiIndex.from_frame(t_te[["o", "hour", "date"]])
            m = pd.Series(pred, index=key)
            idx = pd.MultiIndex.from_frame(p[["o", "hour", "date"]].astype({"o": str}))
            hit = idx.isin(key)
            p.loc[hit, "model"] = m.reindex(idx[hit]).values
            print(f"{f}: {len(ty_dates)} typhoon days, trained on {h_tr.date.nunique()} earlier typhoon days, "
                  f"coef {np.round(b, 3)}, rows replaced {int(hit.sum())}")
        p.to_pickle(RES / f"wf_{dst_tag}_{f}.pkl")
        res[f] = evaluate(p, cols)
        if f == "MAIN":
            for half, (lo, hi) in {"2026H1": ("2026-01-01", "2026-06-30"), "2026H2": ("2026-07-01", "2026-10-31")}.items():
                res[half] = evaluate(p[(p.date >= lo) & (p.date <= hi)], cols)
    for k, r in res.items():
        print(f"  {k}: model {r['model']['station_hour_wape']}  network-day {r['model']['network_day_wape']}  "
              f"{r['model']['by_day_type']}")
    save(f"walkforward_{dst_tag}.json", res)
    imp = RES / f"wf_{src_tag}_importance.csv"
    if imp.exists():
        (RES / f"wf_{dst_tag}_importance.csv").write_bytes(imp.read_bytes())


if __name__ == "__main__":
    import sys
    walkforward_apply() if "--apply" in sys.argv else main()
