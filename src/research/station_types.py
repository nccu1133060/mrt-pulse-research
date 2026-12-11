"""RQ3 station types, as in the midterm proposal (commute / transfer / tourism), by objective rules:
  轉乘站 (transfer): served by 2+ lines on the network data (the proposal's degree centrality)
  觀光站 (tourism):  otherwise, weekend daily trips >= weekday (st_weekend_ratio >= 1; profile from 2023 only)
  通勤站 (commute):  everything else
K-means clusters stay inside the model (typhoon shrinkage) and in an appendix table."""
import pandas as pd

from research.spatial import ALIAS


def line_count():
    """distinct lines per station, by line colour: the Orange line's two OSM branches share one colour (one
    line); the Xiaobitan and Xinbeitou branches have their own colour (a change of train = a transfer)"""
    import json
    from research import ROOT
    from research.spatial import EXTRA_LINES
    osm = json.load(open(ROOT / "data" / "geo" / "osm_metro_lines.json", encoding="utf-8"))["lines"]
    seqs = [(l["color"], l["stations"]) for l in osm] + [("#e3002c", s) for s in EXTRA_LINES]
    cnt = {}
    for color, seq in seqs:
        for s in seq:
            cnt.setdefault(s, set()).add(color)
    return {s: len(v) for s, v in cnt.items()}


def station_types(weekend_ratio):
    """weekend_ratio: Series station -> weekend/weekday daily ratio. Returns Series station -> type."""
    lc = line_count()
    out = {}
    for o, r in weekend_ratio.items():
        if lc.get(ALIAS.get(o, o), 1) >= 2:
            out[o] = "轉乘站"
        elif r >= 1:
            out[o] = "觀光站"
        else:
            out[o] = "通勤站"
    return pd.Series(out)
