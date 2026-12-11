"""Geographic correlation (地緣相關) of model residuals.

1. Same day: does a station's residual move with its track neighbours'? (vs random stations)
2. Usable signal? Do neighbours' residuals from D-1 / D-7 predict today's residual?
3. Typhoon station factors: does the neighbours' pattern in one typhoon predict another?
4. Examples of days where adjacent stations were jointly under-predicted.
Run: python scripts/review/spatial_residuals.py
"""
import numpy as np
import pandas as pd

from _data import ALIAS, neighbours, station_days

nb = neighbours()
sd = station_days()
sd["key"] = sd.o.map(lambda s: ALIAS.get(s, s))
sd = sd[(sd.p > 500) & (sd.b > 0)].copy()
sd["r"] = np.log((sd.n + 50) / (sd.p + 50))
sd["rl"] = sd.r - sd.groupby("date").r.transform("median")  # remove network-wide part
rng = np.random.default_rng(0)


def same_day(sub, label):
    piv = sub.groupby(["date", "key"]).rl.mean().unstack()
    xs, ys, zs = [], [], []
    for k in piv.columns:
        ns = [n for n in nb.get(k, ()) if n in piv.columns]
        if not ns:
            continue
        others = [c for c in piv.columns if c != k and c not in ns]
        xs.append(piv[k].values)
        ys.append(piv[ns].mean(axis=1).values)
        zs.append(piv[list(rng.choice(others, len(ns), replace=False))].mean(axis=1).values)
    x, y, z = map(np.concatenate, (xs, ys, zs))
    m = ~(np.isnan(x) | np.isnan(y) | np.isnan(z))
    print(f"{label:<14} corr with neighbours {np.corrcoef(x[m], y[m])[0, 1]:.3f}"
          f" | with random stations {np.corrcoef(x[m], z[m])[0, 1]:.3f}")


print("== 1. same-day residual correlation")
same_day(sd[sd.type == "normal"], "normal")
same_day(sd[(sd.type == "normal") & sd.dow.isin(["六", "日"])], "normal weekend")
same_day(sd[(sd.type == "normal") & ~sd.dow.isin(["六", "日"])], "normal weekday")
same_day(sd[sd.type == "holiday"], "holiday")
same_day(sd[sd.type == "typhoon"], "typhoon")

print("\n== 2. lagged residuals as a feature (normal days)")
piv = sd.pivot_table(index="date", columns="key", values="rl")
piv.index = pd.to_datetime(piv.index)
typ = sd.drop_duplicates("date").set_index(pd.to_datetime(sd.drop_duplicates("date").date)).type
keys = [k for k in piv.columns if any(n in piv.columns for n in nb.get(k, ()))]
nbm = pd.DataFrame({k: piv[[n for n in nb[k] if n in piv.columns]].mean(axis=1) for k in keys})
own = piv[keys]
for lag in (1, 7):
    o1 = own.shift(lag, freq="D").reindex(own.index)
    n1 = nbm.shift(lag, freq="D").reindex(own.index)
    ok = (typ.reindex(own.index) == "normal").values & \
         (typ.reindex(own.index - pd.Timedelta(days=lag)).values == "normal")
    x, y, z = own[ok].values.ravel(), o1[ok].values.ravel(), n1[ok].values.ravel()
    m = ~(np.isnan(x) | np.isnan(y) | np.isnan(z))
    print(f"D-{lag}: corr(today, own lag) {np.corrcoef(x[m], y[m])[0, 1]:.3f}"
          f" | corr(today, neighbours lag) {np.corrcoef(x[m], z[m])[0, 1]:.3f}")

print("\n== 3. typhoon station deviations: own previous typhoon vs neighbours")
sd["ratio"] = np.log((sd.n + 50) / (sd.b + 50))
R = sd.pivot_table(index="date", columns="key", values="ratio")
for tgt, src in [("2026-10-23", "2026-07-10"), ("2026-07-10", "2026-10-23")]:
    a = R.loc[tgt] - R.loc[tgt].median()
    b = R.loc[src] - R.loc[src].median()
    ks = [k for k in a.index if k in nb and k in b.index and not np.isnan(a[k])]
    nbv = pd.Series({k: b[[n for n in nb[k] if n in b.index]].mean() for k in ks})
    A, B = a[ks], b[ks]
    print(f"{tgt} from {src}: corr own {A.corr(B):.3f} | neighbours {A.corr(nbv):.3f}"
          f" | avg {A.corr((B + nbv) / 2):.3f}")

print("\n== 4. days with adjacent stations jointly under-predicted (act/pred > 1.4, >3000 riders)")
sd["ratio_ap"] = sd.n / sd.p
hot = sd[(sd.type == "normal") & (sd.ratio_ap > 1.4) & (sd.n > 3000)]
for d, g in hot.groupby("date"):
    ks = set(g.key)
    pairs = sorted({tuple(sorted((k, n))) for k in ks for n in nb.get(k, ()) if n in ks})
    if pairs:
        print(d, {k: round(v, 2) for k, v in g.set_index("key").ratio_ap.items()}, "adjacent:", pairs)
