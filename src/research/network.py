"""M5 hierarchical decomposition (top-down reconciliation) and supporting analysis A (oracle network total).

A network-day model predicts how many times the day-type baseline the whole network will carry; the station-hour
model (M4) only supplies the shares within the day."""
import numpy as np
import pandas as pd


def reconcile(df, pred_col, target):
    """scale df[pred_col] within each date so the day sums equal target (Series indexed by date)"""
    s = df.groupby("date")[pred_col].transform("sum")
    t = df.date.map(target)
    return (df[pred_col] * (t / s.where(s > 0))).fillna(df[pred_col])


def oracle(df, pred_col):
    """predictions rescaled to the ACTUAL network-day total: what is left is allocation error"""
    return reconcile(df, pred_col, df.groupby("date").n.sum())


def _ridge(Xtr, ytr, wtr, Xte, alpha=1.0):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    A1, B1 = np.c_[np.ones(len(A)), A], np.c_[np.ones(len(B)), B]
    P = np.eye(A1.shape[1]) * alpha
    P[0, 0] = 0
    beta = np.linalg.solve(A1.T @ (A1 * wtr[:, None]) + P, A1.T @ (ytr * wtr))
    return B1 @ beta


def _gbm(Xtr, ytr, wtr, Xte):
    import xgboost as xgb
    m = xgb.train(dict(eta=0.05, max_depth=3, subsample=0.8, objective="reg:absoluteerror", nthread=0, seed=0),
                  xgb.DMatrix(Xtr, ytr, weight=wtr), num_boost_round=300)
    return m.predict(xgb.DMatrix(Xte))


MODELS = {"ridge": _ridge, "gbm": _gbm}


def network_forecast(dd, feats, cut, lo, hi, val_days=180):
    """dd: one row per date with N (actual network total), B (network baseline), feats.
    Target log(N/B). Model choice (ridge vs small GBM) on the last val_days before the cut, refit on all days up
    to the cut, predict lo..hi. Returns (Series of predicted N indexed by date, info)."""
    tr = dd[dd.date <= cut].dropna(subset=["N", "B"])
    tr = tr[(tr.N > 0) & (tr.B > 0)]
    sc = dd[(dd.date >= lo) & (dd.date <= hi)]
    vcut = pd.Timestamp(cut) - pd.Timedelta(days=val_days)
    a, v = tr[tr.date <= vcut], tr[tr.date > vcut]
    X = lambda z: z[feats].fillna(0).values.astype(float)
    y = lambda z: np.log(z.N.values / z.B.values)
    err = {}
    for k, f in MODELS.items():
        pv = v.B.values * np.exp(f(X(a), y(a), a.B.values, X(v)))
        err[k] = float(np.abs(pv - v.N.values).sum() / v.N.sum())
    chosen = min(err, key=err.get)
    p = sc.B.values * np.exp(MODELS[chosen](X(tr), y(tr), tr.B.values, X(sc)))
    return pd.Series(p, index=sc.date.values), {"chosen": chosen, "val_wape": {k: round(e * 100, 2) for k, e in err.items()}}
