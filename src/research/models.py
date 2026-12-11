"""M0-M4 under one protocol. M0/M1 baselines and M4 (xgb_l1w) reuse the v2 code; M2 Ridge and M3 LightGBM
are the fair benchmarks the proposal asked for (same rows, same baseline, volume weights)."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import Ridge

import research  # noqa: F401  (puts src/v2 on the path)
from common import day_type
import train_tabular as tt


def _groups(df):
    """day group used for interactions: weekday / weekend / holiday / typhoon"""
    dt = pd.Series(day_type(df), index=df.index)
    g = np.where(df.dow.values >= 5, "weekend", "weekday").astype(object)
    g[(dt != "normal").values] = dt[(dt != "normal").values].values
    return pd.Series(g, index=df.index)


def _onehot(keys_fit, keys_sc):
    cats = pd.Index(pd.unique(keys_fit))
    def enc(k):
        idx = cats.get_indexer(k)
        ok = idx >= 0
        return sp.csr_matrix((np.ones(ok.sum()), (np.flatnonzero(ok), idx[ok])), shape=(len(k), len(cats)))
    return enc(keys_fit), enc(keys_sc)


def _design(fit, sc):
    gf, gs = _groups(fit), _groups(sc)
    blocks_f, blocks_s = [], []
    for kf, ks in [(gf + "|" + fit.hour.astype(str), gs + "|" + sc.hour.astype(str)),          # day type x hour
                   (gf + "|" + fit.o.astype(str), gs + "|" + sc.o.astype(str))]:                # station x day type
        a, b = _onehot(kf.values, ks.values)
        blocks_f.append(a); blocks_s.append(b)
    for df, blocks, g in ((fit, blocks_f, gf), (sc, blocks_s, gs)):
        rain = np.log1p(df.fc_precip_day.fillna(0).values)
        wk = (g == "weekend").values
        blocks.append(sp.csr_matrix(np.c_[rain * ~wk, rain * wk]))                              # rain by weekday/weekend
    return sp.hstack(blocks_f).tocsr(), sp.hstack(blocks_s).tocsr()


def ridge_fit_predict(fit, sc, alpha=1.0):
    """M2: log(actual / day-type baseline) ~ one-hot interactions + rain, volume-weighted ridge"""
    bf, bs = tt.base_pred(fit, adj=True), tt.base_pred(sc, adj=True)
    y = np.log((fit.n.values + 1) / (bf.values + 1))
    Xf, Xs = _design(fit, sc)
    m = Ridge(alpha=alpha).fit(Xf, y, sample_weight=bf.clip(lower=1).values)
    return np.clip((bs.values + 1) * np.exp(m.predict(Xs)) - 1, 0, None)


LGB_L1W = dict(objective="l1", learning_rate=0.05, num_leaves=127, min_data_in_leaf=100, feature_fraction=0.8,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=0, num_threads=0)


def lgbm_fit_predict(fit, sc, feats, params=None, rounds=1500):
    """M3: LightGBM with the same objective as M4 (log1p target, absolute error, rows weighted by volume)"""
    import lightgbm as lgb
    from common import CAT
    p = {**LGB_L1W, **(params or {})}
    w = tt.base_pred(fit, adj=True).clip(lower=1).values
    cats = [c for c in CAT if c in feats]
    ds = lgb.Dataset(fit[feats], np.log1p(fit.n.values), weight=w, categorical_feature=cats or "auto")
    m = lgb.train(p, ds, num_boost_round=rounds)
    return np.clip(np.expm1(m.predict(sc[feats])), 0, None)
