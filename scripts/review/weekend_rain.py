"""Is the clean baseline 'wet'? Relation between rain on the 4 baseline days and next-day bias.

Baseline days are approximated as the previous 4 same-weekday days that were 'normal'
in days.json (same idea as the clean lags in src/v2/dataset.py).
Run: python scripts/review/weekend_rain.py
"""
import numpy as np
import pandas as pd

from _data import days

d = days()
d["date"] = pd.to_datetime(d.date)
d = d.set_index("date").sort_index()
d["under"] = d.act / d.pred - 1  # >0 means model under-predicted


def base_rain(t):
    cands = [t - pd.Timedelta(days=7 * k) for k in range(1, 9)]
    cands = [x for x in cands if x in d.index and d.loc[x, "type"] == "normal"][:4]
    return np.mean([d.loc[x, "rain"] for x in cands]) if len(cands) == 4 else np.nan


d["base_rain"] = [base_rain(t) for t in d.index]
n = d[(d.type == "normal") & d.base_rain.notna()].copy()
n["we"] = n.dow.isin(["六", "日"])
n["rain_vs_base"] = n.rain - n.base_rain

for we, g in n.groupby("we"):
    print("weekend" if we else "weekday", "days", len(g))
    print("  corr(base rain, under)", round(g[["base_rain", "under"]].corr().iloc[0, 1], 3),
          "| corr(today rain, under)", round(g[["rain", "under"]].corr().iloc[0, 1], 3),
          "| corr(today - base, under)", round(g[["rain_vs_base", "under"]].corr().iloc[0, 1], 3))
    print(g.groupby(pd.cut(g.base_rain, [-1, 2, 8, 100]), observed=True)
          .under.agg(["mean", "count"]).round(3).to_string())

print("\n== today's rain vs under-prediction")
for we, g in n.groupby("we"):
    print("weekend" if we else "weekday")
    print(g.groupby(pd.cut(g.rain, [-1, 0.5, 5, 20, 200]), observed=True)
          .under.agg(["mean", "count"]).round(3).to_string())
