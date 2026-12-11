"""Post-hoc analysis on the saved walk-forward predictions (results/research/pred_<tag>_<fold>.pkl):
metrics by day type (RQ2) and station type (RQ3), network-day MAPE, DM test and block bootstrap (RQ1),
supporting analysis A (oracle network total), supporting analysis B (spatial lag + pair correlations),
M5 (top-down) and M6 (stacking). Writes results/research/analysis_<tag>.json."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # run as a script from the repo root

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import research  # noqa: F401,E402
from common import day_type, wape


def network_day_mape(df, col):
    """mean over days of |sum pred - sum actual| / sum actual (the proposal's daily MAPE), in %"""
    d = df.groupby("date")[["n", col]].sum()
    return float((np.abs(d[col] - d.n) / d.n).mean() * 100)


def pair_correlations(R, H, types, rng=None, n_random=2000):
    """R: days x stations residual matrix (common network part removed). H: hop matrix. Mean correlation of
    adjacent pairs (1 hop), same-type pairs at least 3 hops apart, and random pairs."""
    rng = rng or np.random.default_rng(0)
    C = np.corrcoef(R.T)
    n = len(types)
    iu = np.triu_indices(n, 1)
    adj = H[iu] == 1
    same_far = (types[iu[0]] == types[iu[1]]) & (H[iu] >= 3)
    pick = rng.choice(len(iu[0]), size=min(n_random, len(iu[0])), replace=False)
    c = C[iu]
    return {"相鄰站": float(np.nanmean(c[adj])), "同類型但不相鄰": float(np.nanmean(c[same_far])),
            "隨機兩站": float(np.nanmean(c[pick])),
            "pairs": {"相鄰站": int(adj.sum()), "同類型但不相鄰": int(same_far.sum()), "隨機兩站": int(len(pick))}}


import json  # noqa: E402

from research import OUT, ROOT  # noqa: E402
from research.folds import FOLDS, DEV, fold_bounds  # noqa: E402
from research import network, spatial, stacking, stats  # noqa: E402
from research.station_types import station_types  # noqa: E402

DAY_LABEL = {"normal": "一般日", "holiday": "國定假日", "typhoon_off": "颱風停班", "typhoon_after": "颱風隔天",
             "makeup_workday": "補班日", "nye": "跨年"}


def load_preds(tag, folds):
    return {f: pd.read_pickle(OUT / f"pred_{tag}_{f}.pkl") for f in folds if (OUT / f"pred_{tag}_{f}.pkl").exists()}


def label(df, stypes):
    df = df.copy()
    df["day_type"] = pd.Series(day_type(df), index=df.index).map(DAY_LABEL).fillna("其他")
    df["weekend"] = df.date.dt.dayofweek >= 5
    df.loc[(df.day_type == "一般日") & df.weekend, "day_type"] = "一般週末"
    df.loc[df.day_type == "一般日", "day_type"] = "一般平日"
    df["st_type"] = df.o.astype(str).map(stypes).fillna("通勤站")
    return df


def metrics(df, cols):
    out = {}
    for c in cols:
        sd = df.groupby(["o", "date"], observed=True)[["n", c]].sum()
        nd = df.groupby("date")[["n", c]].sum()
        out[c] = {"站×時 WAPE": round(wape(df.n, df[c]), 2), "站×日 WAPE": round(wape(sd.n, sd[c]), 2),
                  "全網×日 WAPE": round(wape(nd.n, nd[c]), 2), "全網×日 MAPE": round(network_day_mape(df, c), 2),
                  "日子類型": {k: round(wape(x.n, x[c]), 2) for k, x in df.groupby("day_type")},
                  "車站類型": {k: round(wape(x.n, x[c]), 2) for k, x in df.groupby("st_type")}}
    out["天數"] = df.groupby("day_type").date.nunique().to_dict()
    out["站數"] = df.groupby("st_type").o.nunique().to_dict()
    return out


def daily_loss(df, col):
    return (df.n - df[col]).abs().groupby(df.date).sum()


def rq1_test(df, model="m4", base="m1"):
    """the single pre-registered hypothesis: M4 (fixed in advance, not picked after looking) beats M1"""
    lb, lm = daily_loss(df, base), daily_loss(df, model)
    d = (lb - lm).sort_index()
    daily = pd.DataFrame({"date": lb.index, "err_base": lb.values, "err_model": lm.values})
    return {"模型": model, "對照": base, "DM": stats.dm_test(d.values, lag=7),
            "週區塊 bootstrap（1 週）": stats.block_bootstrap_improvement(daily, 2000, 0, weeks=1),
            "週區塊 bootstrap（2 週，敏感度）": stats.block_bootstrap_improvement(daily, 2000, 0, weeks=2)}


def analysis_a(df, cols):
    """oracle network-day total: how much of each model's error is the network level"""
    out = {}
    for c in cols:
        o = network.oracle(df, c)
        x = df.assign(o=o)
        out[c] = {k: {"WAPE": round(wape(z.n, z[c]), 2), "神諭總量後": round(wape(z.n, z.o), 2),
                      # NOT an error share (absolute errors do not decompose): the relative change after the oracle
                      "神諭縮放後誤差變化%": round(100 * (wape(z.n, z.o) / max(wape(z.n, z[c]), 1e-9) - 1), 1)}
                  for k, z in [("全部", x)] + list(x.groupby("day_type"))}
    return out


DAY_FEATS = ["dow", "weekend", "is_workday", "is_makeup_workday", "holiday", "holiday_block_len", "holiday_block_pos",
             "pre_long_holiday", "post_long_holiday", "typhoon_off", "typhoon_day_idx", "typhoon_p1", "sea_warning",
             "land_warning", "labor_day", "weekday_off", "cny", "chuxi", "long_weekend", "zhongyuan", "nye",
             "fc_precip_day", "fc_wet_hours_day", "month"]


DAY_TABLE = "model_table_allwx22_slim.pkl"     # research tables use the 22:00 cutoff


def day_table(table=None):
    """one row per date: N (actual network entries), B (network day-type baseline), day-level features.
    Cached per source table; built once from the (slim) model table."""
    table = table or DAY_TABLE
    path = OUT / f"day_{Path(table).stem}.pkl"
    src = ROOT / "data" / "processed" / table
    if path.exists() and (not src.exists() or path.stat().st_mtime >= src.stat().st_mtime):
        return pd.read_pickle(path)
    import train_tabular as tt
    g = pd.read_pickle(ROOT / "data" / "processed" / table)
    g["b"] = tt.base_pred(g, adj=True).values
    g["holiday"] = (~g.holiday_type.astype(str).isin(["none"])).astype(int)
    g["weekend"] = (g.dow >= 5).astype(int)
    g["month"] = g.date.dt.month
    num = [c for c in DAY_FEATS if c in g.columns]
    agg = {c: "mean" if c.startswith("fc_") else "first" for c in num}
    d = g.groupby("date").agg(N=("n", "sum"), B=("b", "sum"), **{c: (c, f) for c, f in agg.items()}).reset_index()
    d.to_pickle(path)
    return d


def m5_fold(df, dd, fold):
    """M5: network-day forecast (trained on days before the cut) x M4 shares; typhoon day-offs keep M4
    (the typhoon module is itself network ratio x hour shape x station factor)"""
    cut, lo, hi = fold_bounds(fold)
    feats = [c for c in DAY_FEATS if c in dd.columns]
    p, info = network.network_forecast(dd, feats, cut, lo, hi)
    # use the fold's own baseline sum (same rows as the predictions) for the scored days
    bs = df.groupby("date").m1.sum()
    p = p * (bs / dd.set_index("date").B.reindex(bs.index))
    m5 = network.reconcile(df, "m4", p)
    ty = df.typhoon_off.values > 0
    m5[ty] = df.m4.values[ty]
    return m5.values, info


def residual_matrix(df, col):
    """days x stations: log(actual / predicted) per station-day minus the day's network-wide part"""
    sd = df.groupby(["date", "o"], observed=True)[["n", col]].sum()
    r = np.log((sd.n + 1) / (sd[col] + 1)).unstack()
    return r.sub(r.mean(axis=1), axis=0)


def spatial_select(dev, names, grid):
    """choose (distance kind, lambda, rho) on the development folds (non-typhoon days), by station-hour WAPE"""
    best, table = None, []
    for kind, lam, max_d in grid["dist"]:
        D = spatial.hop_matrix(names) if kind == "hops" else spatial.km_matrix(names)
        W = spatial.weights(D, lam, max_d)
        for rho in grid["rho"]:
            e = n = 0.0
            for df in dev:
                x = df[df.typhoon_off == 0]
                p = spatial.update_predictions(x, "m4", "m1", W, names, rho) if rho else x.m4.values
                e += np.abs(x.n.values - p).sum()
                n += x.n.sum()
            table.append({"dist": kind, "lambda": lam, "max_d": max_d, "rho": rho, "WAPE": round(100 * e / n, 3)})
            if best is None or e / n < best[0]:
                best = (e / n, kind, lam, max_d, rho, W)
    return best, table




def typhoon_names():
    """date -> typhoon name for typhoon day-offs (Taipei or New Taipei), from the calendars"""
    parts = []
    for f in ("calendar_daily_2023.csv", "calendar_daily.csv"):
        c = pd.read_csv(ROOT / "data" / "external" / "calendar" / f, parse_dates=["date"])
        c = c[(c.typhoon_off_tpe.fillna(0) > 0) | (c.typhoon_off_ntpc.fillna(0) > 0)]
        parts.append(c[["date", "typhoon_name"]])
    return pd.concat(parts).drop_duplicates("date").set_index("date").typhoon_name


def typhoon_spatial_nested(ty, names, grid):
    """typhoon day-offs: (distance, lambda, rho) for each typhoon chosen on the OTHER typhoons only
    (leave-one-typhoon-out), applied to the held-out one. ty: typhoon rows with typhoon_name, m4, m1, n."""
    cands = []
    for kind, lam, max_d in grid["dist"]:
        D = spatial.hop_matrix(names) if kind == "hops" else spatial.km_matrix(names)
        W = spatial.weights(D, lam, max_d)
        for rho in grid["rho"]:
            cands.append(((kind, lam, max_d, rho), W))
    preds = {}
    for key, W in cands:
        rho = key[3]
        preds[key] = spatial.update_predictions(ty, "m4", "m1", W, names, rho) if rho else ty.m4.values
    names_ty = sorted(ty.typhoon_name.astype(str).unique())
    tn = ty.typhoon_name.astype(str).values
    per, outer_err, outer_n, base_err = {}, 0.0, 0.0, 0.0
    for held in names_ty:
        tr, te = tn != held, tn == held
        score = {k: np.abs(ty.n.values[tr] - p[tr]).sum() for k, p in preds.items()}
        best = min(score, key=score.get)
        p = preds[best][te]
        e, n0 = np.abs(ty.n.values[te] - p).sum(), ty.n.values[te].sum()
        e0 = np.abs(ty.n.values[te] - ty.m4.values[te]).sum()
        per[held] = {"選到": {"dist": best[0], "lambda": best[1], "max_d": best[2], "rho": best[3]},
                     "WAPE": round(100 * e / n0, 2), "ρ=0 的 WAPE": round(100 * e0 / n0, 2)}
        outer_err, outer_n, base_err = outer_err + e, outer_n + n0, base_err + e0
    return {"逐場": per, "合計 WAPE": round(100 * outer_err / outer_n, 2), "合計 ρ=0": round(100 * base_err / outer_n, 2)}


def spatial_time_ordered(preds, order, names, grid):
    """supporting analysis B, time-respecting: fold k's (distance, lambda, rho) are chosen on the folds before k
    only (the first fold gets rho = 0, i.e. no spatial term). Adds column m4s to every fold in place."""
    out = {}
    for i, f in enumerate(order):
        past = [preds[k] for k in order[:i]]
        if past:
            best, table = spatial_select(past, names, grid)
            _, kind, lam, max_d, rho, W = best
        else:
            kind, lam, max_d, rho, W, table = None, None, None, 0.0, None, []
        df = preds[f]
        df["m4s"] = spatial.update_predictions(df, "m4", "m1", W, names, rho) if rho else df.m4.values
        out[f] = {"dist": kind, "lambda": lam, "max_d": max_d, "rho": rho, "learned_on": list(order[:i]),
                  "grid": table}
    return out


def check_run(tag, folds):
    """refuse prediction files that do not belong to the recorded run (metrics-only runs keep no predictions)"""
    mpath = OUT / f"metrics_{tag}.json"
    if not mpath.exists():
        raise ValueError(f"no metrics_{tag}.json: run run_walkforward.py first")
    m = json.loads(mpath.read_text(encoding="utf-8"))
    for f in folds:
        cfg = m.get(f, {}).get("config", {})
        if cfg.get("metrics_only"):
            raise ValueError(f"{tag}/{f} was a metrics-only run: its prediction file (if any) is not from that run")
        p = OUT / f"pred_{tag}_{f}.pkl"
        if p.exists() and p.stat().st_mtime > mpath.stat().st_mtime + 60:
            raise ValueError(f"pred_{tag}_{f}.pkl is newer than its metrics: rerun the fold")


SPATIAL_GRID = {"dist": [("hops", 1.0, 2), ("hops", 2.0, 2), ("km", 0.8, 3.0), ("km", 1.5, 3.0)],
                "rho": [0.0, 0.1, 0.25, 0.5]}


def output_path(tag, suffix=""):
    return OUT / f"analysis_{tag}{suffix}.json"


def main(tag="base", folds=("F0", "F1", "F2", "F3", "MAIN"), suffix=""):
    check_run(tag, folds)
    preds = load_preds(tag, folds)
    allrows = pd.concat([df[["o", "st_weekend_ratio"]].assign(o=df.o.astype(str)) for df in preds.values()])
    ratio = allrows.groupby("o").st_weekend_ratio.first()          # union of stations over all folds
    stypes = station_types(ratio)
    names = sorted(map(str, ratio.index))
    preds = {f: label(df.assign(o=df.o.astype(str)), stypes) for f, df in preds.items()}
    res = {"車站類型": stypes.value_counts().to_dict(), "folds": {}}
    dd = day_table()
    for f, df in preds.items():
        if "m4" in df:
            df["m5"], info = m5_fold(df, dd, f)
            res["folds"].setdefault(f, {})["M5 全網模型"] = info
    # supporting analysis B: spatial lag on M4; each fold's parameters come from the earlier folds only
    order = [f for f in ("F0", "F1", "F2", "F3", "MAIN") if f in preds]
    if all("m4" in preds[f] for f in order):
        grid = SPATIAL_GRID
        res["補充分析B 參數（只用更早的期間挑）"] = spatial_time_ordered(preds, order, names, grid)
        ty = pd.concat([preds[f][preds[f].typhoon_off > 0] for f in order])
        if "typhoon_name" not in ty:
            ty = ty.assign(typhoon_name=ty.date.map(typhoon_names()))
        if "typhoon_name" in ty and ty.typhoon_name.nunique() > 2:
            res["補充分析B 颱風日（巢狀留一颱風挑參數）"] = typhoon_spatial_nested(ty, names, grid)
        H = spatial.hop_matrix(names)
        types = stypes.reindex(names).fillna("通勤站").values
        corr = {}
        for k in ("一般平日", "一般週末", "國定假日", "颱風停班"):
            for col in ("m4", "m4s"):
                rows = pd.concat([d[d.day_type == k] for d in preds.values()])
                if rows.date.nunique() < 2:
                    continue
                R = residual_matrix(rows, col).reindex(columns=names).fillna(0).values
                corr[f"{k}|{col}"] = pair_correlations(R, H, types)
        res["補充分析B 誤差相關"] = corr
    # M6: time-ordered stacking of M2-M5
    order = [f for f in ("F0", "F1", "F2", "F3", "MAIN") if f in preds]
    cols6 = [c for c in ("m2", "m3", "m4", "m5") if all(c in preds[f] for f in order)]
    if len(order) > 1 and cols6:
        st = stacking.stack(preds, order, cols6)
        for f, r in st.items():
            preds[f]["m6"] = r["pred"]
            res["folds"].setdefault(f, {})["M6 權重"] = dict(zip(cols6, np.round(r["weights"], 3).tolist()))
            res["folds"][f]["M6 學自"] = r["learned_on"]
    for f, df in preds.items():
        cols = [c for c in ("m0", "m1", "m2", "m3", "m4", "m4_raw", "m5", "m4s", "m6") if c in df]
        r = res["folds"].setdefault(f, {})
        r["指標"] = metrics(df, cols)
        r["RQ1 檢定（事先指定 M4 對 M1）"] = rq1_test(df, "m4", "m1") if "m4" in df else None
        r["補充分析A"] = analysis_a(df, [c for c in ("m4", "m5") if c in df])
    res["空間滯後參數組合"] = SPATIAL_GRID
    output_path(tag, suffix).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return res


if __name__ == "__main__":
    import sys
    main(*(sys.argv[1:2] or ["base"]))
