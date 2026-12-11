"""Typhoon days: how much error is network level vs station/hour distribution,
and what a Saturday baseline switch would do.

Run: python scripts/review/typhoon_decomposition.py
"""
import numpy as np
import pandas as pd

from _data import hourly, station_days, wape

h = hourly()
sd = station_days()
ty = h[h.type == "typhoon"].copy()

print("== per typhoon day")
for d, g in ty.groupby("date"):
    sc = g.n.sum() / g.p.sum()
    gs = g.groupby("o")[["n", "p"]].transform("sum")
    st_fix = g.p * (gs.n / gs.p.replace(0, np.nan)).fillna(1)
    b = sd[sd.date == d]
    print(d, g.dow.iloc[0],
          "WAPE", round(wape(g.n, g.p), 1),
          "| pred/act", round(g.p.sum() / g.n.sum(), 2),
          "| if network total were right", round(wape(g.n, g.p * sc), 1),
          "| if each station-day total were right", round(wape(g.n, st_fix), 1),
          "| act/med4", round(b.n.sum() / b.b.sum(), 3))

scale = ty.groupby("date").apply(lambda x: x.n.sum() / x.p.sum())
ty["p_net"] = ty.p * ty.date.map(scale)
print("\nALL typhoon days WAPE", round(wape(ty.n, ty.p), 1),
      "-> with correct network total", round(wape(ty.n, ty.p_net), 1))

print("\n== cluster pred/actual after fixing network total (station factor problem shows on Saturday)")
print(ty.groupby(["date", "cl"]).apply(lambda x: round(x.p_net.sum() / x.n.sum(), 2)).unstack().to_string())

print("\n== simulation: multiply Saturday typhoon predictions by 1.21 (Saturday vs Sunday base)")
for k in [1.0, 1.21]:
    p = np.where(ty.dow == "六", ty.p * k, ty.p)
    per = {d: round(wape(g.n, p[(ty.date == d).values]), 1) for d, g in ty.groupby("date")}
    print("scale", k, "all", round(wape(ty.n, p), 1), per)
