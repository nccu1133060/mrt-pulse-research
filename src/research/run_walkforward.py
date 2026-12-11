"""Run M0-M4 over the walk-forward folds under one protocol and save predictions + metrics.

  M0 clean 4-week median          M1 day-type baseline (Sunday baseline on off-days)
  M2 Ridge (one-hot interactions)  M3 LightGBM l1 + volume weights   M4 XGBoost l1 + volume weights (v2 final)
Rows without history (new stations) fall back to M1 for M2-M4 (v2 cold-start rule). Typhoon day-off rows of
M2-M4 come from the typhoon module fitted on typhoons before the fold's cut only (research/typhoon_fold.py);
`m4_raw` keeps XGBoost's own prediction for the reproduction check against results/v2/walkforward_fixed.json.

Usage (repo root): python src/research/run_walkforward.py --table model_table_allwx.pkl --tag base \
                       --folds F0,F1,F2,F3,MAIN --models m0,m1,m2,m3,m4
A fold is skipped only when its predictions and metrics exist with the same models and table (resume after a
crash); --force reruns it. Tables without 2023 are refused (station profile features would leak).
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from research import OUT, ROOT  # noqa: E402
from research.folds import FOLDS, split, fold_bounds  # noqa: E402
from research import models  # noqa: E402
from research.features import add_improvement_features  # noqa: E402
from research.typhoon_fold import fold_typhoon_predict  # noqa: E402
from common import load, evaluate  # noqa: E402
import train_tabular as tt  # noqa: E402
import typhoon_v2 as tv  # noqa: E402

KEEP = ["o", "hour", "date", "n", "dow", "holiday_type", "is_makeup_workday", "typhoon_off", "typhoon_p1",
        "typhoon_p2", "nye", "st_weekend_ratio", "fc_precip_day", "base_adj", "med4", "typhoon_name"]
LEARNED = ("m2", "m3", "m4")


DAY_TYPE_COLS = ["holiday_type", "is_makeup_workday", "typhoon_off", "typhoon_p1", "typhoon_p2", "nye"]
BASE_COLS = ["med4", "mean4", "lag1d", "base_adj", "sun4"]


def needed_columns(feats):
    """columns the models, the typhoon module and the evaluation read (the rest of the 82 are dropped to fit
    the run in 8 GB of RAM)"""
    cols = list(feats) + KEEP + DAY_TYPE_COLS + BASE_COLS + tv.COLS + ["typhoon_name", "y"]
    return list(dict.fromkeys(cols))


def put_rows(out, cols, hit, values):
    """overwrite rows `hit` of each model column (XGBoost returns float32; pandas 3 refuses lossy setitem)"""
    for m in cols:
        out[m] = out[m].astype("float64")
        out.loc[hit, m] = values


LGB_OVERRIDE, LGB_ROUNDS = {}, 1500
SHAP_SAMPLE = 0                         # >0: SHAP (pred_contribs) of M4 on this many scored rows     # M3 tuning (same budget as the v2 XGBoost tuning, chosen on F2)


def parse_kv(text):
    """'a=1,b=0.5' -> {'a': 1, 'b': 0.5} (no JSON on the command line: PowerShell 5.1 strips quotes)"""
    out = {}
    for kv in filter(None, text.split(",")):
        k, v = kv.split("=")
        out[k.strip()] = float(v) if "." in v else int(v)
    return out


def merge_update(old, new, cols):
    """replace columns `cols` of an existing prediction file with a rerun, matched by (o, hour, date)"""
    key = ["o", "hour", "date"]
    if len(new) != len(old):
        raise ValueError(f"--update: rerun has {len(new):,} rows, existing predictions {len(old):,} (different table?)")
    n = new[key + cols].assign(o=new.o.astype(str))
    o = old.drop(columns=[c for c in cols if c in old]).assign(_o=old.o.astype(str))
    m = o.merge(n.rename(columns={"o": "_o"}), on=["_o", "hour", "date"], how="left", validate="one_to_one")
    m = m.drop(columns="_o")[list(old.columns) + [c for c in cols if c not in old.columns]]
    if m[cols].isna().any().any():
        raise ValueError("--update: rows of the existing predictions have no match in the rerun (different table?)")
    return m


def update_columns(mods, available):
    """columns replaced by --update: the rerun models, plus m4_raw whenever m4 is rerun"""
    cols = [m for m in mods if m in available]
    if "m4" in cols and "m4_raw" in available:
        cols.append("m4_raw")
    return cols


# feature groups copied from src/v2/explain_final.py (that module runs its analysis on import)
SHAP_GROUPS = {
    "歷史人數（過去幾週同時段）": ["lag7", "lag14", "lag21", "lag28", "med4", "mean4", "lag1d", "sun4", "wk4"],
    "依日子類型切換的基準": ["base_adj"],
    "颱風": ["typhoon_off", "typhoon_off_tpe", "typhoon_off_ntpc", "typhoon_day_idx", "typhoon_p1",
            "sea_warning", "land_warning", "warn_gust"],
    "節日與假期": ["is_workday", "is_makeup_workday", "holiday_type", "holiday_block_len", "holiday_block_pos",
                "pre_long_holiday", "post_long_holiday", "nye", "labor_day", "weekday_off", "cny", "chuxi",
                "long_weekend", "zhongyuan", "vac_mismatch"],
    "天氣（預報雨量）": ["fc_precip_day", "fc_wet_hours_day"],
    "車站特性": ["o", "st_weekend_ratio", "st_am_share", "st_daily_mean", "months_open"],
    "時段與星期": ["hour", "dow", "month"],
}


def shap_by_group(contrib, feats):
    """mean |SHAP| per feature group (groups as in src/v2/explain_final.py); contrib has a trailing bias column"""
    import numpy as np
    absmean = np.abs(np.asarray(contrib)[:, :len(feats)]).mean(0)
    out = {}
    for g, cols in SHAP_GROUPS.items():
        idx = [i for i, f in enumerate(feats) if f in cols]
        out[g] = float(absmean[idx].sum()) if idx else 0.0
    other = [i for i, f in enumerate(feats) if not any(f in c for c in SHAP_GROUPS.values())]
    if other:
        out["其他（場館活動等）"] = float(absmean[other].sum())
    return out


def should_skip(res, fold, config, pred_exists):
    """resume only when the fold's predictions AND metrics exist and were made with the same config"""
    same = res.get(fold, {}).get("config") == config
    return same and (bool(pred_exists) or bool(config.get("metrics_only")))


def check_table(g):
    """station profile features (st_*) come from 2023 only when 2023 is in the table; without it they are
    computed up to 2025-12 and folds F0-F3 would see the future"""
    if g.date.min() > pd.Timestamp("2023-01-31"):
        raise ValueError("table has no 2023 data: station profiles would leak into F0-F3 (rebuild with 2023)")


def typhoon_rows(g):
    t = g.loc[g.typhoon_off > 0, [c for c in tv.COLS if c in g.columns]].copy()
    t["o"] = t.o.astype(str)
    t["base"] = t.sun4.fillna(t.base_adj).fillna(0)
    return t


GROUPS = ("base", "cal", "wxlite", "event")


def slim_table(name):
    """one-off copy of the table with only the needed columns (smaller to load once per fold)"""
    src = ROOT / "data" / "processed" / name
    dst = src.with_name(src.stem + "_slim.pkl")
    if not dst.exists() or (src.exists() and dst.stat().st_mtime < src.stat().st_mtime):   # full table may be deleted (disk)
        g, feats = load(GROUPS, table=src)
        g.drop(columns=[c for c in g.columns if c not in needed_columns(feats)], inplace=True)
        g.to_pickle(dst)
        del g
        gc.collect()
    return dst


def run_fold(fit, sc, cold, feats, f, mods, t_all):
    cut = fold_bounds(f)[0]
    out = sc[[c for c in KEEP if c in sc]].copy()
    info, timing = {}, {}
    for m in mods:
        t0 = time.time()
        if m == "m0":
            out[m] = tt.base_pred(sc).values
        elif m == "m1":
            out[m] = tt.base_pred(sc, adj=True).values
        elif m == "m2":
            out[m] = models.ridge_fit_predict(fit, sc)
        elif m == "m3":
            out[m] = models.lgbm_fit_predict(fit, sc, feats, LGB_OVERRIDE, LGB_ROUNDS)
        elif m == "m4":
            if SHAP_SAMPLE:
                import numpy as np
                import xgboost as xgb
                out[m], _, booster = tt.fit_predict("xgb_l1w", fit, sc, feats, return_model=True)
                idx = np.random.default_rng(0).choice(len(sc), size=min(SHAP_SAMPLE, len(sc)), replace=False)
                contrib = booster.predict(xgb.DMatrix(sc[feats].iloc[idx], enable_categorical=True), pred_contribs=True)
                info["shap"] = shap_by_group(contrib, feats)
            else:
                out[m], _ = tt.fit_predict("xgb_l1w", fit, sc, feats)
        timing[m] = round(time.time() - t0)
        print(f"  {m}: {timing[m]}s", flush=True)
    b1 = tt.base_pred(sc, adj=True).values
    put_rows(out, [m for m in LEARNED if m in mods], cold, b1[cold])
    if "m4" in mods:
        out["m4_raw"] = out["m4"]
    ty = sc.typhoon_off.values > 0
    if ty.any() and any(m in mods for m in LEARNED):
        names = sorted(set(sc.loc[ty, "typhoon_name"].astype(str)))
        x, tinfo = fold_typhoon_predict(t_all, cut, names)
        key = pd.MultiIndex.from_frame(x[["o", "hour", "date"]])
        pm = pd.Series(x.p.values, index=key)
        idx = pd.MultiIndex.from_frame(out[["o", "hour", "date"]].astype({"o": str}))
        hit = idx.isin(key)
        put_rows(out, [m for m in LEARNED if m in mods], hit, pm.reindex(idx[hit]).values)
        info = {**info, "typhoons": names, "rows": int(hit.sum()), **{k: v for k, v in tinfo.items() if k != "inner_scores"},
                "inner_scores": {k: round(v, 2) for k, v in tinfo["inner_scores"].items()}}
        print(f"  typhoon module: {names} trained on {tinfo['train']} -> {tinfo['chosen']}", flush=True)
    return out, info, timing


def main():
    global LGB_OVERRIDE, LGB_ROUNDS, SHAP_SAMPLE
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="model_table_allwx.pkl")
    ap.add_argument("--tag", default="base")
    ap.add_argument("--folds", default="F0,F1,F2,F3,MAIN")
    ap.add_argument("--models", default="m0,m1,m2,m3,m4")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--metrics-only", action="store_true", help="do not save per-row predictions (disk space)")
    ap.add_argument("--lgb-params", default="", help="M3 overrides, e.g. num_leaves=63,learning_rate=0.08")
    ap.add_argument("--lgb-rounds", type=int, default=1500)
    ap.add_argument("--groups", default=",".join(GROUPS), help="feature groups (ablation): base,cal,wxlite,event")
    ap.add_argument("--shap", type=int, default=0, help="SHAP of M4 on this many scored rows")
    ap.add_argument("--update", action="store_true", help="rerun only --models into the existing predictions of --tag")
    ap.add_argument("--extra", default="", help="improvement features (Task 2b): rain,trend,holiday")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tt.XGB_EXTRA.update({"eta": 0.05})          # frozen v2 config (walkforward.py)
    tt.XGB_ROUNDS = 1500
    mods = a.models.split(",")
    LGB_OVERRIDE, LGB_ROUNDS = parse_kv(a.lgb_params), a.lgb_rounds
    SHAP_SAMPLE = a.shap
    groups = tuple(a.groups.split(","))
    if not set(groups) <= set(GROUPS):      # the slim table only keeps the default groups' columns (Codex round 3 #6)
        raise SystemExit(f"--groups {a.groups}: only subsets of {','.join(GROUPS)} are supported with the slim table")
    slim = slim_table(a.table)
    t_all = None
    mpath = OUT / f"metrics_{a.tag}.json"
    res = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
    for f in a.folds.split(","):
        ppath = OUT / f"pred_{a.tag}_{f}.pkl"
        extra = [e for e in a.extra.split(",") if e]
        config = {"models": mods, "table": a.table, "extra": extra}
        lgb = parse_kv(a.lgb_params)
        if groups != GROUPS:
            config["groups"] = list(groups)
        if a.shap:
            config["shap"] = a.shap
        if lgb or a.lgb_rounds != 1500:
            config["lgb"] = {**lgb, "rounds": a.lgb_rounds}
        if a.update:
            prev = res.get(f, {}).get("config", {})
            if not ppath.exists() or not prev:
                raise SystemExit(f"--update needs an existing run of {a.tag}/{f}")
            if not a.force and prev.get("updated") == config:
                print(f"== {f}: update already applied, skipped", flush=True)
                continue
        if a.metrics_only:
            config["metrics_only"] = True
        if not a.update and not a.force and should_skip(res, f, config, ppath.exists()):
            print(f"== {f}: done with the same config, skipped", flush=True)
            continue
        # memory (8 GB machine): load the table per fold, keep only this fold's rows, free the rest before training
        g, feats = load(groups, table=slim)
        check_table(g)
        if t_all is None:
            t_all = typhoon_rows(g)
        if extra:
            feats = feats + add_improvement_features(g, extra)
        has_hist = g.med4.notna() | g.mean4.notna()
        fit, sc = split(g, f, has_hist)
        cold = ~has_hist.loc[sc.index].values
        print(f"== {f}: table {g.date.min().date()}..{g.date.max().date()}, {len(feats)} features; "
              f"fit {len(fit):,} rows ({fit.date.min().date()}..{fold_bounds(f)[0]}), score {len(sc):,}", flush=True)
        del g, has_hist
        gc.collect()
        out, info, timing = run_fold(fit, sc, cold, feats, f, mods, t_all)
        del fit, sc
        gc.collect()
        if a.update:
            out = merge_update(pd.read_pickle(ppath), out, update_columns(mods, out.columns))
            cols = [c for c in ("m0", "m1", "m2", "m3", "m4", "m4_raw") if c in out]
            old = res[f]
            config = {**old["config"], "updated": config}
            timing = {**old.get("seconds", {}), **timing}
            info = {**old.get("typhoon", {}), **({"shap": info["shap"]} if "shap" in info else {})}
        else:
            cols = [c for c in mods + ["m4_raw"] if c in out]
        if not a.metrics_only:
            out.to_pickle(ppath)
        res[f] = {"metrics": evaluate(out, cols), "typhoon": info, "seconds": timing, "features": feats,
                  "config": config}
        mpath.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print("  " + "  ".join(f"{c} {res[f]['metrics'][c]['station_hour_wape']}" for c in cols), flush=True)


if __name__ == "__main__":
    main()
