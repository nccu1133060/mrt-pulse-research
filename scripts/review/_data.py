"""Shared loaders for the review analyses.

All inputs come from the published website data in site/data/ (2026 replay),
so these scripts run without rebuilding the large model tables.
Caveat: 2026 was looked at many times during development, so results here are
diagnostics, not a clean test.
"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SITE = ROOT / "site" / "data"
CACHE = ROOT / "scripts" / "review" / ".cache"

# names that differ between flow_edges.json and the hourly files
ALIAS = {"BL板橋": "板橋", "Y板橋": "板橋", "大橋頭站": "大橋頭"}
VENUE_STATIONS = ["國父紀念館", "市政府", "台北小巨蛋", "南京復興", "南港展覽館", "南港"]


def wape(a, p):
    a = np.asarray(a, float)
    p = np.asarray(p, float)
    return np.abs(a - p).sum() / a.sum() * 100


def days():
    """One row per 2026 date: dow, type (normal/holiday/typhoon/...), label, rain, act, pred, base, events."""
    d = pd.DataFrame(json.load(open(SITE / "days.json", encoding="utf-8")))
    return d.rename(columns={"d": "date"})


def stations():
    """Station name -> K-means cluster label used on the site."""
    s = pd.DataFrame(json.load(open(SITE / "stations.json", encoding="utf-8")))
    return s[["name", "type"]].rename(columns={"name": "o", "type": "cl"})


def hourly():
    """Station x hour actual/pred for 2026 (missing = -1 dropped). Cached as pickle."""
    CACHE.mkdir(exist_ok=True)
    f = CACHE / "hourly.pkl"
    if f.exists():
        return pd.read_pickle(f)
    rows = []
    for fn in sorted(glob.glob(str(SITE / "hourly_2026-*.json"))):
        d = json.load(open(fn, encoding="utf-8"))
        st, hrs = d["stations"], d["hours"]
        for date, v in d["days"].items():
            A = np.array(v["act"], float)
            P = np.array(v["pred"], float)
            for i, s in enumerate(st):
                for j, h in enumerate(hrs):
                    rows.append((date, s, h, A[i, j], P[i, j]))
    h = pd.DataFrame(rows, columns=["date", "o", "hour", "n", "p"])
    h = h[(h.n >= 0) & (h.p >= 0)]
    h = h.merge(days()[["date", "type", "dow"]], on="date").merge(stations(), on="o", how="left")
    h.to_pickle(f)
    return h


def station_days():
    """Station x day actual / model pred / base (4-week median) for 2026."""
    sd = json.load(open(SITE / "station_days.json", encoding="utf-8"))
    A, P, B = (np.array(sd[k], float) for k in ("act", "pred", "base"))
    rows = [
        (dt, s, A[i, j], P[i, j], B[i, j])
        for i, dt in enumerate(sd["dates"])
        for j, s in enumerate(sd["stations"])
    ]
    df = pd.DataFrame(rows, columns=["date", "o", "n", "p", "b"])
    df = df[(df.n >= 0) & (df.b >= 0)]
    return df.merge(days()[["date", "type", "dow"]], on="date").merge(stations(), on="o", how="left")


def neighbours():
    """Adjacency (track neighbours) from flow_edges.json, keyed by station name."""
    e = json.load(open(SITE / "flow_edges.json", encoding="utf-8"))
    names = e["stations"]
    nb = {}
    for a, b, _ in e["segs"]:
        A, B = names[a], names[b]
        nb.setdefault(A, set()).add(B)
        nb.setdefault(B, set()).add(A)
    return nb
