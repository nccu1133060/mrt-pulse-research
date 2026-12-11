"""Improvement features for the best model (Task 2b), computed from columns already in the model table, so the
table does not need a rebuild. Every value uses only days before the target day (known the evening before)."""
import numpy as np
import pandas as pd

LAGS = (7, 14, 21, 28)


def base_rain(g, rain_daily):
    """base_rain_mean: mean OBSERVED daily rain over the baseline days that med4 actually used (lag{7k} present
    = that same-weekday day was clean); rain_vs_base: today's forecast daily rain - base_rain_mean.
    rain_daily: Series indexed by (zone, date)."""
    tot, cnt = np.zeros(len(g)), np.zeros(len(g))
    for k in LAGS:
        used = g[f"lag{k}"].notna().values
        key = pd.MultiIndex.from_arrays([g.zone.astype(str).values, (g.date - pd.Timedelta(days=k)).values])
        r = rain_daily.reindex(key).values
        ok = used & ~np.isnan(r)
        tot[ok] += r[ok]
        cnt[ok] += 1
    m = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    return pd.DataFrame({"base_rain_mean": m, "rain_vs_base": g.fc_precip_day.values - m}, index=g.index)


def trend2(g):
    """mean of the two most recent same-weekday clean days / med4 (> 1 when the level is rising)"""
    return ((g.lag7 + g.lag14) / 2 / g.med4.where(g.med4 > 0)).rename("trend2")


def prev_holiday_ratio(g, shrink_days=4.0):
    """For holiday rows: the station's actual / day-type baseline on the SAME holiday group in EARLIER years,
    shrunk (in log space, by station-days) toward the network ratio of those years. NaN on the first occurrence
    and on non-holiday rows. Uses only years before the target row's year."""
    h = g.holiday_type.astype(str)
    hol = ~h.isin(["none", "其他假日"])
    x = g.loc[hol, ["o", "date", "n", "base_adj"]].assign(grp=h[hol].values, yr=g.loc[hol, "date"].dt.year.values)
    x["o"] = x.o.astype(str)
    st = x.groupby(["grp", "o", "yr"]).agg(n=("n", "sum"), b=("base_adj", "sum"), days=("date", "nunique"))
    net = x.groupby(["grp", "yr"])[["n", "base_adj"]].sum()
    out = pd.Series(np.nan, index=g.index, dtype=float)
    for (grp, o, yr), idx in x.groupby(["grp", "o", "yr"]).groups.items():
        s = st.loc[(grp, o)]
        s = s[s.index < yr]
        nt = net.loc[grp]
        nt = nt[nt.index < yr]
        if s.empty or s.b.sum() <= 0:
            continue
        r_st = np.log(s.n.sum() / s.b.sum())
        r_net = np.log(nt.n.sum() / nt.base_adj.sum())
        w = s.days.sum() / (s.days.sum() + shrink_days)
        out.loc[idx] = np.exp(w * r_st + (1 - w) * r_net)
    return out.rename("hol_prev_ratio")


def observed_rain_daily(root=None):
    """observed daily rain (mm) per weather zone and date, from the hourly observations (2023 + 2024-26 files)"""
    import research
    ext = (root or research.ROOT) / "data" / "external" / "weather"
    parts = []
    for f in ("weather_hourly_2023_obs.csv", "weather_hourly.csv"):
        if (ext / f).exists():
            parts.append(pd.read_csv(ext / f, usecols=["zone", "datetime", "obs_precip_mm"], parse_dates=["datetime"]))
    w = pd.concat(parts).drop_duplicates(["zone", "datetime"], keep="last")
    w["date"] = w.datetime.dt.normalize()
    return w.groupby(["zone", "date"]).obs_precip_mm.sum(min_count=1)


EXTRA = ("base_rain_mean", "rain_vs_base", "trend2", "hol_prev_ratio")


def add_improvement_features(g, which):
    """which: subset of {'rain', 'trend', 'holiday', 'spatialwx'}; adds the columns in place, returns their names"""
    added = []
    if "rain" in which:
        r = base_rain(g, observed_rain_daily())
        g["base_rain_mean"], g["rain_vs_base"] = r.base_rain_mean.astype("float32"), r.rain_vs_base.astype("float32")
        added += ["base_rain_mean", "rain_vs_base"]
    if "trend" in which:
        g["trend2"] = trend2(g).astype("float32")
        added.append("trend2")
    if "spatialwx" in which:      # Task 3b: neighbours' forecast rain / gust, distance-decayed (hops, lambda 1, <= 2)
        from research import spatial
        names = sorted(map(str, g.o.astype(str).unique()))
        W = spatial.weights(spatial.hop_matrix(names), 1.0, 2)
        for c in ("fc_precip_day", "fc_gust_day_max"):
            if c in g:
                g[c + "_sp"] = spatial.lag_feature(g, c, W, names).astype("float32")
                added.append(c + "_sp")
    if "holiday" in which:
        g["hol_prev_ratio"] = prev_holiday_ratio(g).astype("float32")
        added.append("hol_prev_ratio")
    return added
