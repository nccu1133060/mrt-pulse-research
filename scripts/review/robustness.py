"""Do special events / outliers change the main conclusion (model beats 4-week median)?

Run: python scripts/review/robustness.py
"""
import numpy as np
import pandas as pd

from _data import VENUE_STATIONS, hourly, station_days, wape

h = hourly()
sd = station_days()

print("station-hour WAPE all", round(wape(h.n, h.p), 2),
      "| without venue stations", round(wape(h[~h.o.isin(VENUE_STATIONS)].n, h[~h.o.isin(VENUE_STATIONS)].p), 2))

rows = [("all", sd), ("without venue stations", sd[~sd.o.isin(VENUE_STATIONS)]),
        ("normal days only", sd[sd.type == "normal"])]
sd["ae"] = (sd.n - sd.p).abs()
for q in (0.99, 0.95):
    rows.append((f"drop worst {round((1 - q) * 100)}% station-days", sd[sd.ae <= sd.ae.quantile(q)]))

print("\n== station-day WAPE: model vs 4-week median")
for lab, x in rows:
    m, b = wape(x.n, x.p), wape(x.n, x.b)
    print(f"{lab:<30} model {m:5.2f}  med4 {b:5.2f}  improvement {1 - m / b:.3f}")

s = sd.sort_values("ae", ascending=False)
print("\nworst 1% station-days carry", round(s.ae.head(int(len(s) * 0.01)).sum() / s.ae.sum() * 100, 1), "% of error")
d = sd[sd.type == "normal"].groupby("date").apply(lambda x: wape(x.n, x.p) < wape(x.n, x.b))
print("normal days where model beats med4:", int(d.sum()), "/", len(d))
