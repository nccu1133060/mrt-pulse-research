"""Where does the 2026 error come from? (cluster, day type, weekend, hour group, station size)

Run: python scripts/review/error_breakdown.py
"""
import numpy as np
import pandas as pd

from _data import days, hourly, station_days, wape

h = hourly()
sd = station_days()
h["ae"] = (h.n - h.p).abs()
h["we"] = h.dow.isin(["六", "日"])

print("overall station-hour WAPE", round(wape(h.n, h.p), 2))

print("\n== share of total abs error by day type (%)")
print((h.groupby("type").ae.sum() / h.ae.sum() * 100).round(1).to_dict())
nn = h.type == "normal"
print("normal weekend share", round(h[nn & h.we].ae.sum() / h.ae.sum() * 100, 1),
      "| normal weekday share", round(h[nn & ~h.we].ae.sum() / h.ae.sum() * 100, 1))
for we, g in h[nn].groupby("we"):
    print("weekend" if we else "weekday", "WAPE", round(wape(g.n, g.p), 2),
          "bias(pred/act-1)", round(g.p.sum() / g.n.sum() - 1, 4))

print("\n== RQ3 preview: station-day WAPE by cluster, model vs 4-week median")
for c, g in sd.groupby("cl"):
    print(f"{c:<10} model {wape(g.n, g.p):5.2f}  med4 {wape(g.n, g.b):5.2f}  stations {g.o.nunique()}")

print("\n== station-hour WAPE by cluster x day type")
print(h.groupby(["cl", "type"]).apply(lambda g: round(wape(g.n, g.p), 1)).unstack().to_string())

pb = sd.groupby("o").apply(lambda g: pd.Series({"model": wape(g.n, g.p), "med4": wape(g.n, g.b)}))
pb["improvement"] = 1 - pb.model / pb.med4
print("\n== per-station improvement vs med4 (station-day): least improved")
print(pb.sort_values("improvement").head(8).round(3).to_string())
print("stations where model beats med4:", int((pb.model < pb.med4).sum()), "/", len(pb))

hr = h.hour.replace({0: 24, 1: 25})
grp = pd.cut(hr, [4, 6, 9, 16, 19, 23, 25],
             labels=["05-06", "07-09 peak", "10-16", "17-19 peak", "20-23", "00-01"])
print("\n== normal days by hour group")
for k, g in h[nn].groupby(grp[nn], observed=True):
    print(k, round(wape(g.n, g.p), 2), "bias", round(g.p.sum() / g.n.sum() - 1, 4))

vol = h.groupby("o").n.sum()
q = pd.qcut(vol.rank(method="first"), 5, labels=["smallest20%", "q2", "q3", "q4", "largest20%"])
print("\n== by station size quintile")
for k, g in h.groupby(h.o.map(q), observed=True):
    print(k, round(wape(g.n, g.p), 2))

print("\n== worst normal days")
nd = h[nn].groupby("date").apply(
    lambda g: pd.Series({"wape": wape(g.n, g.p), "bias": g.p.sum() / g.n.sum() - 1, "dow": g.dow.iloc[0]}))
print(nd.sort_values("wape", ascending=False).head(12).to_string())
