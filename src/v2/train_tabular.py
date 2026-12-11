"""Baselines + gradient-boosted tree models on the v2 table.

Protocol: fit on train, score val (model choice); refit on train+val, score test (reported once).
Usage: python src/v2/train_tabular.py [--groups base,cal,wx] [--models b0,b1,lgbm,lgbm_ratio,xgb,cat]
"""
import argparse
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb

from common import load, evaluate, save, day_type, OUT, CAT

XGB_EXTRA = {}          # extra/override xgboost params (set from --xgb-params for tuning runs)
XGB_ROUNDS = 800

LGB_PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=127, min_data_in_leaf=100,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  verbose=-1, seed=0, num_threads=0)


def base_pred(df, adj=False):
    """B0 = clean 4-week median; with adj=True the day-type-matched baseline (Sunday baseline on
    weekday off-days and typhoon days, weekday baseline on make-up workdays) from EDA v2."""
    b = df.base_adj if adj and "base_adj" in df else df.med4
    return b.fillna(df.med4).fillna(df.mean4).fillna(df.lag1d).fillna(0).clip(lower=0)


def event_multipliers(train, adj=False):
    """B1: network ratio actual / baseline per day type, learned on the fitting period."""
    t = train.assign(day_type=day_type(train), b0=base_pred(train, adj))
    s = t.groupby("day_type")[["n", "b0"]].sum()
    return (s.n / s.b0).to_dict()


def fit_predict(name, fit, score, feats, return_model=False):
    t0 = time.time()
    cats = [c for c in CAT if c in feats]
    if name in ("lgbm", "lgbm_ratio"):
        off_fit = np.log1p(base_pred(fit, adj=True)) if name == "lgbm_ratio" else 0
        off_sc = np.log1p(base_pred(score, adj=True)) if name == "lgbm_ratio" else 0
        m = lgb.train(LGB_PARAMS, lgb.Dataset(fit[feats], fit.y - off_fit, categorical_feature=cats),
                      num_boost_round=1500)
        p = np.expm1(m.predict(score[feats]) + off_sc)
        imp = pd.Series(m.feature_importance("gain"), index=feats).sort_values(ascending=False)
    elif name.startswith("xgb"):
        # Training-objective variants (WAPE = sum|n - p| / sum n weights every trip equally, so big
        # station-hours dominate; plain log-MSE weights every row equally):
        #   xgb       log1p target, squared error (original)
        #   xgb_w     log1p target, squared error, rows weighted by baseline volume
        #   xgb_l1w   log1p target, absolute error, weighted by volume  (|n-p| ~ n*|log n - log p|)
        #   xgb_tw    raw counts, Tweedie (power 1.3)
        #   xgb_pois  raw counts, Poisson
        params = dict(eta=0.08, max_depth=10, subsample=0.8, colsample_bytree=0.8, tree_method="hist",
                      max_cat_to_onehot=1, nthread=0)
        params.update(XGB_EXTRA)
        rounds = XGB_ROUNDS
        w = base_pred(fit, adj=True).clip(lower=1).values if name in ("xgb_w", "xgb_l1w") else None
        raw = name in ("xgb_tw", "xgb_pois")
        label = fit.n.values if raw else fit.y.values
        params["objective"] = {"xgb": "reg:squarederror", "xgb_w": "reg:squarederror",
                               "xgb_l1w": "reg:absoluteerror", "xgb_tw": "reg:tweedie",
                               "xgb_pois": "count:poisson"}[name]
        if name == "xgb_tw":
            params["tweedie_variance_power"] = 1.3
        if raw:
            params["max_delta_step"] = 0.7
        dfit = xgb.DMatrix(fit[feats], label, weight=w, enable_categorical=True)
        m = xgb.train(params, dfit, num_boost_round=rounds)
        pr = m.predict(xgb.DMatrix(score[feats], enable_categorical=True))
        p = pr if raw else np.expm1(pr)
        imp = pd.Series(m.get_score(importance_type="gain")).sort_values(ascending=False)
    elif name == "cat":
        from catboost import CatBoostRegressor     # optional dependency, only for the CatBoost comparison
        X = fit[feats].copy(); Xs = score[feats].copy()
        for c in cats:
            X[c] = X[c].astype(str); Xs[c] = Xs[c].astype(str)
        m = CatBoostRegressor(iterations=1500, learning_rate=0.1, depth=8, loss_function="RMSE",
                              verbose=0, random_seed=0, thread_count=-1)
        m.fit(X, fit.y, cat_features=cats)
        p = np.expm1(m.predict(Xs))
        imp = pd.Series(m.get_feature_importance(), index=feats).sort_values(ascending=False)
    else:
        raise ValueError(name)
    print(f"  {name}: {time.time() - t0:.0f}s", flush=True)
    if return_model:     # 2026-12 research: SHAP needs the fitted booster
        return np.clip(p, 0, None), imp, m
    return np.clip(p, 0, None), imp


def run(groups, models, tag=None, stages=("val", "test")):
    tag = tag or "_".join(groups)
    g, feats = load(groups)
    g = g[g.med4.notna() | g.mean4.notna()]               # need at least some history
    print(f"features ({len(feats)}): {feats}", flush=True)
    results, importances = {}, {}
    plan = {"val": (g[g.split == "train"], g[g.split == "val"]),
            "test": (g[g.split != "test"], g[g.split == "test"])}
    for stage in stages:
        fit, score = plan[stage]
        print(f"== {stage}: fit {len(fit):,} rows, score {len(score):,} rows", flush=True)
        out = score[["o", "hour", "date", "n"] + [c for c in score.columns if c in (
            "holiday_type", "is_makeup_workday", "typhoon_off", "typhoon_p1", "typhoon_p2", "nye",
            "st_weekend_ratio")]].copy()
        if "b0" in models:
            out["b0"] = base_pred(score)
        if "b0adj" in models:
            out["b0adj"] = base_pred(score, adj=True)
        if "b1" in models and "holiday_type" in g:
            mult = event_multipliers(fit, adj=True)
            out["b1"] = base_pred(score, adj=True) * pd.Series(day_type(score), index=score.index).map(mult).fillna(1)
        for m in [m for m in models if m not in ("b0", "b0adj", "b1")]:
            out[m], imp = fit_predict(m, fit, score, feats)
            if stage == "test":
                importances[m] = imp.head(25).round(1).to_dict()
        preds = [c for c in out.columns if c in models]
        results[stage] = evaluate(out, preds)
        out.to_pickle(OUT / f"{stage}_preds_{tag}.pkl")
    save(f"metrics_tabular_{tag}.json", {"features": feats, "results": results, "importance": importances})
    for stage in results:
        print(f"\n[{stage}] station-hour WAPE / by day type")
        for m, r in results[stage].items():
            print(f"  {m:11s} {r['station_hour_wape']:6.2f}  {r['by_day_type']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="base,cal,wx")
    ap.add_argument("--models", default="b0,b0adj,b1,lgbm,lgbm_ratio,xgb,cat")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--stages", default="val,test")
    # key=value pairs (no JSON: PowerShell 5.1 strips embedded double quotes from native-exe arguments)
    ap.add_argument("--xgb-params", default="", help="overrides, e.g. max_depth=8,eta=0.05")
    ap.add_argument("--xgb-rounds", type=int, default=800)
    a = ap.parse_args()
    for kv in filter(None, a.xgb_params.split(",")):
        k, v = kv.split("=")
        XGB_EXTRA[k.strip()] = float(v) if "." in v else int(v)
    XGB_ROUNDS = a.xgb_rounds
    run(a.groups.split(","), a.models.split(","), a.tag, a.stages.split(","))
