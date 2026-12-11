"""Spatial lag (the teacher's suggestion; supporting analysis B).

Each station first gets its own score from its features (here: the model's log ratio to the baseline). Then
neighbours' scores, weighted by a distance-decay, are added:  s_i' = s_i + rho * sum_j w_ij s_j.
Distances: straight-line km from station coordinates, or hops along the MRT lines (data/geo)."""
import numpy as np


def weights(D, lam, max_d):
    """w_ij = exp(-d_ij / lam) for d_ij <= max_d (j != i; two names of one transfer station have d = 0), rows
    normalised to 1; rows without a
    neighbour stay 0"""
    D = np.asarray(D, float)
    W = np.exp(-D / lam)
    W[(D > max_d)] = 0
    np.fill_diagonal(W, 0)
    s = W.sum(1, keepdims=True)
    return np.divide(W, s, out=np.zeros_like(W), where=s > 0)


import json  # noqa: E402
from collections import deque  # noqa: E402

from research import ROOT  # noqa: E402

ALIAS = {"BL板橋": "板橋", "Y板橋": "板橋", "大橋頭站": "大橋頭"}     # table name -> OSM line name
# opened 2026-08-30 (Xinyi line east extension), not yet in the OSM extract
EXTRA_LINES = [["象山", "廣慈/奉天宮"]]


def _lines():
    osm = json.load(open(ROOT / "data" / "geo" / "osm_metro_lines.json", encoding="utf-8"))["lines"]
    return [l["stations"] for l in osm] + EXTRA_LINES


def hop_matrix(names, lines=None):
    """number of stops between stations along the MRT lines (transfers free); inf if unreachable"""
    lines = lines if lines is not None else _lines()
    adj = {}
    for seq in lines:
        for a, b in zip(seq, seq[1:]):
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
    nodes = [ALIAS.get(n, n) for n in names]
    H = np.full((len(names), len(names)), np.inf)
    for i, src in enumerate(nodes):
        dist, q = {src: 0}, deque([src])
        while q:
            u = q.popleft()
            for v in adj.get(u, ()):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        for j, dst in enumerate(nodes):
            if dst in dist:
                H[i, j] = dist[dst]
    return H


def km_matrix(names):
    """straight-line distance (km) from the station coordinates used by the website (site/data/stations.json)"""
    s = {r["name"]: (r["lat"], r["lon"]) for r in json.load(open(ROOT / "site" / "data" / "stations.json", encoding="utf-8"))}
    lat, lon = np.radians(np.array([s[n] for n in names])).T
    dlat, dlon = lat[:, None] - lat[None], lon[:, None] - lon[None]
    a = np.sin(dlat / 2) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None]) * np.sin(dlon / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def spatial_lag(S, W, rho):
    """S: rows = (date, hour) slices, columns = stations (same order as W). s' = s + rho * W s"""
    return S + rho * S @ W.T


def update_predictions(df, pred_col, base_col, W, names, rho):
    """score = log((pred+1)/(base+1)) per station within each (date, hour); add the spatial lag; back to counts.
    Uses only the model's predictions and the baseline (both known the evening before), never actuals."""
    s = np.log((df[pred_col].values + 1) / (df[base_col].values + 1))
    k = df[["date", "hour"]].astype(str).agg("|".join, axis=1).values
    rows, ri = np.unique(k, return_inverse=True)
    col = {n: i for i, n in enumerate(names)}
    ci = df.o.astype(str).map(col)
    known = ci.notna().values                       # a station outside W (e.g. opened later) keeps its score
    ci = ci.fillna(-1).astype(int).values
    S = np.zeros((len(rows), len(names)))
    S[ri[known], ci[known]] = s[known]
    S2 = spatial_lag(S, W, rho)
    s2 = s.copy()
    s2[known] = S2[ri[known], ci[known]]
    return np.clip((df[base_col].values + 1) * np.exp(s2) - 1, 0, None)


def lag_feature(df, col, W, names):
    """spatially lagged feature: sum_j w_ij x_j within each (date, hour); stations outside W (or without
    neighbours) keep their own value. Inputs are forecasts known the evening before."""
    x = df[col].values.astype(float)
    k = df[["date", "hour"]].astype(str).agg("|".join, axis=1).values
    rows, ri = np.unique(k, return_inverse=True)
    col_of = {n: i for i, n in enumerate(names)}
    ci = df.o.astype(str).map(col_of)
    known = ci.notna().values
    ci = ci.fillna(-1).astype(int).values
    X = np.full((len(rows), len(names)), np.nan)
    X[ri[known], ci[known]] = x[known]
    avail = ~np.isnan(X)
    num = np.where(avail, X, 0) @ W.T                 # weighted sum over neighbours with a value
    den = avail.astype(float) @ W.T                   # weight of those neighbours (renormalise, Codex round 3 #7)
    L = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    out = x.copy()
    v = L[ri[known], ci[known]]
    idx = np.flatnonzero(known)
    ok = ~np.isnan(v)
    out[idx[ok]] = v[ok]                              # no neighbour with a value -> keep the station's own value
    return out
