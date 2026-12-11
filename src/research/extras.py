"""Extra evaluation tables from the saved predictions (Task 5): MASE, sensitivity table, K-means appendix table,
and the comparison with the midterm proposal's preliminary MAPE. Run: python src/research/extras.py [tag]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from research import OUT, ROOT  # noqa: E402
from common import wape  # noqa: E402

VENUE_STATIONS = ["國父紀念館", "市政府", "台北小巨蛋", "南京復興", "南港展覽館", "南港"]


def _sd(df, cols):
    return df.groupby(["o", "date"], observed=True)[["n"] + cols].sum()


def sensitivity(df, cols, ref="m4"):
    """station-day WAPE: all, without the venue stations, normal days only, and without the station-days with
    the largest |error| of the reference model (top 1% / 5%; the same station-days are dropped for every model)"""
    sd = _sd(df, cols)
    out = {"全部": {c: round(wape(sd.n, sd[c]), 2) for c in cols}}
    nv = sd[~sd.index.get_level_values(0).astype(str).isin(VENUE_STATIONS)]
    out["拿掉場館站"] = {c: round(wape(nv.n, nv[c]), 2) for c in cols}
    if "day_type" in df:
        nd = _sd(df[df.day_type.isin(["一般平日", "一般週末"])], cols)
        out["只看一般日"] = {c: round(wape(nd.n, nd[c]), 2) for c in cols}
    err = (sd.n - sd[ref]).abs()
    order = np.argsort(-err.values, kind="stable")          # drop exactly the top share, ties broken by order
    for q in (0.01, 0.05):
        k = int(np.ceil(q * len(err)))
        keep = np.ones(len(err), bool)
        keep[order[:k]] = False
        x = sd[keep]
        out[f"拿掉最大 {int(q * 100)}% 站日"] = {c: round(wape(x.n, x[c]), 2) for c in cols}
    k1 = int(np.ceil(0.01 * len(err)))
    out["最大 1% 站日占總誤差"] = round(float(err.values[order[:k1]].sum() / err.sum()), 3)
    return out


def mase(df, col, scale):
    """mean absolute error of the model / the in-sample MAE of the seasonal (same weekday, clean lag-7) naive"""
    return float((df.n - df[col]).abs().mean() / scale)


def naive_scale(fold, table="model_table_allwx22_slim.pkl"):
    """in-sample MAE of the clean lag-7 naive forecast over the fold's training rows"""
    from research.folds import fold_bounds
    g = pd.read_pickle(ROOT / "data" / "processed" / table)[["date", "n", "lag7"]]
    tr = g[(g.date <= fold_bounds(fold)[0]) & g.lag7.notna()]
    return float((tr.n - tr.lag7).abs().mean())


def proposal_mape(df, cols):
    """network-day MAPE on ordinary days of 2026-09..10, the window of the proposal's preliminary numbers
    (baseline 3.68%, LightGBM 2.82%)"""
    from research.analyze import network_day_mape
    x = df[(df.date >= "2026-09-01") & (df.date <= "2026-10-31")]
    if "day_type" in x:
        x = x[x.day_type.isin(["一般平日", "一般週末"])]
    return {"天數": int(x.date.nunique()), **{c: round(network_day_mape(x, c), 2) for c in cols}}


def kmeans_table(df, cols):
    c = pd.read_csv(ROOT / "data" / "processed" / "station_clusters.csv")
    m = dict(zip(c.o.astype(str), c.cluster.astype(str)))
    x = df.assign(cl=df.o.astype(str).map(m).fillna("new"))
    return {k: {"站數": int(z.o.nunique()), **{cc: round(wape(z.n, z[cc]), 2) for cc in cols}} for k, z in x.groupby("cl")}


def main(tag="main22"):
    from research.analyze import label
    from research.station_types import station_types
    res = {}
    for f in ("F1", "F2", "F3", "MAIN"):
        df = pd.read_pickle(OUT / f"pred_{tag}_{f}.pkl")
        df = label(df.assign(o=df.o.astype(str)), station_types(df.groupby("o", observed=True).st_weekend_ratio.first()))
        cols = [c for c in ("m0", "m1", "m2", "m3", "m4") if c in df]
        s = naive_scale(f)
        r = {"敏感度（站×日 WAPE）": sensitivity(df, cols), "MASE 尺度（訓練期 lag-7 MAE）": round(s, 2),
             "MASE": {c: round(mase(df, c, s), 3) for c in cols}, "K-means 5 群（站×時 WAPE）": kmeans_table(df, cols)}
        if f == "MAIN":
            r["提案初步 MAPE 對照（2026/9–10 一般日）"] = proposal_mape(df, cols)
        res[f] = r
    (OUT / f"extras_{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["main22"]))
