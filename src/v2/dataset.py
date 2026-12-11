"""v2 modelling table: station x hour x day (2023-01 .. 2026-10 when the 2023 months exist) with clean lags,
event-calendar features, venue events and day-ahead forecast weather.

Inputs
  data/processed/entries.csv (+ data/processed/monthly_hist/entries_2023*.csv)   (date, hour, o, n)
  data/external/calendar/calendar_daily.csv (+ calendar_daily_2023.csv)
  data/external/weather/weather_hourly.csv (+ weather_hourly_2023_obs.csv with --wx-proxy)
  data/external/events/*.csv, data/external/typhoon_history/typhoons.csv (warning times)
Output
  data/processed/<--out>, final run: python src/v2/dataset.py --ev-rule all --wx-proxy --out model_table_allwx.pkl
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
EXT = ROOT / "data" / "external"
HOURS = [0, 1] + list(range(5, 24))            # regular service hours; 02-04 only exist on New Year's Eve

ZONES = {"taipei_center": (25.0478, 121.5170), "banqiao": (25.0143, 121.4672),
         "tamsui": (25.1677, 121.4456), "nangang": (25.0553, 121.6170)}
EXTRA_COORDS = {"BL板橋": "板橋", "Y板橋": "板橋", "大橋頭站": "大橋頭"}
NEW_STATION_COORDS = {"廣慈/奉天宮": (25.0300, 121.5860)}   # approximate; only used to pick a weather zone

TRAIN_END, VAL_END, TEST_END = "2025-12-31", "2026-06-30", "2026-10-31"

HOLIDAY_GROUPS = [("除夕", "春節"), ("小年夜", "春節"), ("春節", "春節"), ("初", "春節"), ("清明", "清明兒童"), ("兒童", "清明兒童"),
                  ("端午", "端午"), ("中秋", "中秋"), ("國慶", "國慶"), ("開國", "元旦"), ("元旦", "元旦"),
                  ("和平", "228"), ("勞動", "勞動節"), ("教師", "教師節"), ("孔子", "教師節"), ("光復", "光復節"),
                  ("行憲", "行憲"), ("掃墓", "清明兒童")]
LATE_HOURS = {20, 21, 22, 23, 0, 1}      # not yet observed by the forecast cutoff (20:00 on D-1)
CUTOFF_HOUR = 20                         # v2 default; the 2026-12 research rebuild uses 22 (midterm proposal)


def cutoff_params(cutoff_hour=CUTOFF_HOUR):
    """(service hours of D-1 not yet observed at the cutoff, time from the cutoff to D 00:00).
    Hours 0-1 (after midnight) are never observed by an evening cutoff."""
    late = set(range(cutoff_hour, 24)) | {0, 1}
    return late, pd.Timedelta(hours=24 - cutoff_hour)


def warnings_at_cutoff(dates, cutoff_hour=CUTOFF_HOUR, table=None):
    """Typhoon sea/land warning in effect at the cutoff on D-1 (default 20:00), from the CWA warning
    issue/lift times — a warning first issued after the cutoff is not known the evening before."""
    t = table if table is not None else pd.read_csv(EXT / "typhoon_history" / "typhoons.csv")
    out = pd.DataFrame({"date": dates, "sea_warning": 0, "land_warning": 0})
    cut = out.date - cutoff_params(cutoff_hour)[1]  # D 00:00 - (24 - h) hours = D-1 h:00
    for kind in ("sea", "land"):
        iss = pd.to_datetime(t[f"{kind}_issue"], errors="coerce")
        lift = pd.to_datetime(t[f"{kind}_lift"], errors="coerce")
        for a, b in zip(iss, lift):
            if pd.isna(a):
                continue
            b = b if pd.notna(b) else a + pd.Timedelta(days=3)
            out.loc[(cut >= a) & (cut < b), f"{kind}_warning"] = 1
    return out


def station_zones(stations):
    coords = json.load(open(ROOT / "data" / "geo" / "osm_metro_lines.json", encoding="utf-8"))["coords"]
    out = {}
    for s in stations:
        xy = coords.get(s) or coords.get(EXTRA_COORDS.get(s, "")) or NEW_STATION_COORDS.get(s)
        if xy is None:
            out[s] = "taipei_center"
            continue
        out[s] = min(ZONES, key=lambda z: (ZONES[z][0] - xy[0]) ** 2 + (ZONES[z][1] - xy[1]) ** 2)
    return out


def holiday_group(name):
    if not isinstance(name, str) or not name.strip():
        return "none"
    for key, grp in HOLIDAY_GROUPS:
        if key in name:
            return grp
    return "其他假日"


def load_calendar(dates, cutoff_hour=CUTOFF_HOUR):
    f = EXT / "calendar" / "calendar_daily.csv"
    cal = pd.DataFrame({"date": dates})
    if not f.exists():
        print("calendar_daily.csv not found - calendar features skipped")
        cal["special"] = (cal.date.dt.strftime("%m-%d") == "12-31").astype(int)
        return cal, False
    c = pd.read_csv(f, parse_dates=["date"])
    f23 = EXT / "calendar" / "calendar_daily_2023.csv"
    if f23.exists():
        c = pd.concat([pd.read_csv(f23, parse_dates=["date"]), c], ignore_index=True).drop_duplicates("date", keep="last")
    cal = cal.merge(c, on="date", how="left")
    for col in ["is_workday", "is_holiday", "is_makeup_workday", "holiday_block_len", "holiday_block_pos",
                "typhoon_off_tpe", "typhoon_off_ntpc", "sea_warning", "land_warning", "school_vacation"]:
        cal[col] = pd.to_numeric(cal.get(col), errors="coerce").fillna(0)
    # review fix: the calendar's flags mean "in effect at any time on D" (leaks warnings issued during D)
    if (EXT / "typhoon_history" / "typhoons.csv").exists():
        w = warnings_at_cutoff(cal.date, cutoff_hour)
        cal["sea_warning"], cal["land_warning"] = w.sea_warning.values, w.land_warning.values
    named = cal.holiday_name.fillna("").str.strip() != ""
    cal["holiday_type"] = np.where(named & (cal.is_workday == 0), cal.holiday_name.map(holiday_group), "none")
    # "補假" (make-up day off) belongs to the nearest named holiday within 3 days
    real = cal.holiday_type.where(~cal.holiday_type.isin(["none", "其他假日"]))
    near = real.bfill(limit=3).where(lambda s: s.notna(), real.ffill(limit=3))
    is_bujia = cal.holiday_name.fillna("").str.contains("補假|調整放假") & (cal.is_workday == 0)
    cal.loc[is_bujia & near.notna(), "holiday_type"] = near[is_bujia & near.notna()]
    cal["typhoon_off"] = cal[["typhoon_off_tpe", "typhoon_off_ntpc"]].max(axis=1)
    off = cal.typhoon_off.values > 0
    idx = np.zeros(len(cal), int)
    for i in range(len(cal)):
        idx[i] = (idx[i - 1] + 1 if i and off[i - 1] else 1) if off[i] else 0
    cal["typhoon_day_idx"] = idx
    prev1 = np.r_[False, off[:-1]]
    prev2 = np.r_[False, False, off[:-2]]
    cal["typhoon_p1"] = (prev1 & ~off).astype(int)
    cal["typhoon_p2"] = (prev2 & ~prev1 & ~off).astype(int)
    nxt_off = np.r_[cal.is_workday.values[1:] == 0, False]
    prv_off = np.r_[False, cal.is_workday.values[:-1] == 0]
    blk_next = np.r_[cal.holiday_block_len.values[1:], 0]
    blk_prev = np.r_[0, cal.holiday_block_len.values[:-1]]
    cal["pre_long_holiday"] = ((cal.is_workday == 1) & nxt_off & (blk_next >= 3)).astype(int)
    cal["post_long_holiday"] = ((cal.is_workday == 1) & prv_off & (blk_prev >= 3)).astype(int)
    cal["custom"] = cal.custom_name.fillna("").str.strip().replace("", "none")
    cal["nye"] = (cal.date.dt.strftime("%m-%d") == "12-31").astype(int)
    # EDA v2: Labour Day is a workday on the office calendar but ridership drops ~20% (commuter -37%)
    cal["labor_day"] = ((cal.date.dt.strftime("%m-%d") == "05-01") & (cal.is_workday == 1)).astype(int)
    wd = cal.date.dt.weekday
    cal["weekday_off"] = ((cal.is_workday == 0) & (wd < 5)).astype(int)         # off-day on Mon-Fri
    cal["cny"] = (cal.holiday_type == "春節").astype(int)
    cal["chuxi"] = cal.holiday_name.fillna("").str.contains("除夕").astype(int)
    cal["long_weekend"] = (cal.holiday_block_len >= 3).astype(int)
    cal["zhongyuan"] = cal.custom.str.contains("中元").astype(int)
    # school-vacation mismatch: today's status minus the share of vacation days among the 4 lag dates
    sv = cal.set_index("date").school_vacation
    lagfrac = sum(sv.shift(7 * k) for k in (1, 2, 3, 4)) / 4
    cal["vac_mismatch"] = (sv - lagfrac).fillna(0).values
    # a day is "special" (excluded from clean lags) if it is not an ordinary workday/weekend
    cal["special"] = ((cal.holiday_type != "none") | (cal.is_makeup_workday == 1) | (cal.typhoon_off > 0)
                      | (cal.typhoon_p1 == 1) | (cal.typhoon_p2 == 1) | (cal.nye == 1)
                      | (cal.labor_day == 1)).astype(int)
    return cal, True


VENUE_STATIONS = {"taipei_dome": ("國父紀念館", "市政府"), "taipei_arena": ("台北小巨蛋", "南京復興"),
                  "tainex": ("南港展覽館", "南港")}


def load_events():
    """Station x date event features from data/external/events/*.csv (venue schedules).
    The venue's own station gets the flags; the second-nearest station gets ev_near=1."""
    files = [f for f in (EXT / "events").glob("*.csv")] if (EXT / "events").exists() else []
    if not files:
        print("no venue event files - event features skipped")
        return None
    ev = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    ev["date"] = pd.to_datetime(ev.date, errors="coerce")
    ev = ev.dropna(subset=["date"])
    t = ev.event_type.fillna("other").str.lower()
    pub = pd.to_numeric(ev.get("public_day"), errors="coerce")
    ev["concert"] = t.eq("concert").astype(int)
    ev["baseball"] = t.isin(["baseball", "sports"]).astype(int)
    ev["expo_public"] = (t.str.startswith("exhibition") & (pub.fillna(1) == 1)).astype(int)
    ev["expo_trade"] = (t.str.startswith("exhibition") & (pub == 0)).astype(int)
    ev["other"] = t.eq("other").astype(int)
    rows = []
    for venue, (main, near) in VENUE_STATIONS.items():
        v = ev[ev.venue == venue]
        if v.empty:
            continue
        agg = v.groupby("date")[["concert", "baseball", "expo_public", "expo_trade", "other"]].sum().clip(upper=1)
        # co-located sub-shows are listed separately (e.g. 8 rows/day for one trade fair): cap the count
        agg["ev_n"] = v.groupby("date").event_name.nunique().clip(upper=3)
        rows.append(agg.assign(o=main, ev_near=0).reset_index())
        rows.append(agg.assign(o=near, ev_near=1).reset_index())
    out = pd.concat(rows, ignore_index=True)
    out = out.groupby(["o", "date"]).agg({"concert": "max", "baseball": "max", "expo_public": "max",
                                          "expo_trade": "max", "other": "max", "ev_n": "sum",
                                          "ev_near": "min"}).reset_index()
    out.columns = ["o", "date", "ev_concert", "ev_baseball", "ev_expo_public", "ev_expo_trade", "ev_other",
                   "ev_n", "ev_near"]
    print(f"event features: {len(out):,} station-days from {len(files)} file(s)")
    return out


def load_weather(wx_proxy=False):
    f = EXT / "weather" / "weather_hourly.csv"
    if not f.exists():
        print("weather_hourly.csv not found - weather features skipped")
        return None
    w = pd.read_csv(f, parse_dates=["datetime"])
    f23 = EXT / "weather" / "weather_hourly_2023_obs.csv"
    if wx_proxy and f23.exists():
        # day-ahead forecasts are not archived before 2024-01-19: fill the forecast columns with OBSERVED
        # weather there. Training-only stand-in (every evaluation window from 2024-07 has real forecasts).
        o = pd.read_csv(f23, parse_dates=["datetime"])
        o = o[o.datetime < w.datetime.min()]
        w = pd.concat([o, w], ignore_index=True)
        for fc, ob in [("fc_precip_mm", "obs_precip_mm"), ("fc_temp", "obs_temp"),
                       ("fc_apparent_temp", "obs_apparent_temp"), ("fc_wind_gust", "obs_wind_gust")]:
            if ob in w:
                w[fc] = w[fc].fillna(w[ob])
        print(f"weather: forecast gaps before {w.dropna(subset=['fc_temp']).datetime.min()} filled with observations")
    w["date"], w["hour"] = w.datetime.dt.normalize(), w.datetime.dt.hour
    w = w.sort_values(["zone", "datetime"])
    w["fc_precip_prev1h"] = w.groupby("zone").fc_precip_mm.shift(1)
    # day-ahead rain probability is not archived anywhere for this period, so proxy it with the
    # shape of the day-ahead rain forecast: how many service hours are forecast wet, and the peak hour
    w["fc_wet_hour"] = (w.fc_precip_mm >= 0.5).astype(float).where(w.fc_precip_mm.notna())
    day = w[w.hour.between(6, 23)].groupby(["zone", "date"]).agg(
        fc_precip_day=("fc_precip_mm", "sum"), fc_pop_day_max=("fc_precip_prob", "max"),
        fc_wet_hours_day=("fc_wet_hour", "sum"), fc_precip_max_hour=("fc_precip_mm", "max"),
        fc_gust_day_max=("fc_wind_gust", "max"),
        obs_precip_day=("obs_precip_mm", "sum")).reset_index()
    # a day with no forecast at all (before 2024-01-19) must stay missing, not become "0 mm"
    nfc = w[w.hour.between(6, 23)].groupby(["zone", "date"]).fc_precip_mm.count().values
    day.loc[nfc == 0, ["fc_precip_day", "fc_wet_hours_day"]] = np.nan
    keep = ["zone", "date", "hour", "fc_precip_mm", "fc_precip_prob", "fc_temp", "fc_apparent_temp",
            "fc_wind_gust", "fc_precip_prev1h", "obs_precip_mm", "obs_temp"]
    return w[[c for c in keep if c in w.columns]].merge(day, on=["zone", "date"], how="left")


def build(ev_rule="rare", out_name="model_table.pkl", with_2023=True, wx_proxy=False, cutoff_hour=CUTOFF_HOUR):
    late_hours = cutoff_params(cutoff_hour)[0]
    e = pd.read_csv(PROC / "entries.csv", parse_dates=["date"])
    if with_2023:   # 2023 months downloaded for walk-forward validation (2017-19 typhoon windows are not used here)
        h = sorted((PROC / "monthly_hist").glob("entries_2023*.csv"))
        if len(h) == 12:
            e = pd.concat([pd.concat([pd.read_csv(f, parse_dates=["date"]) for f in h]), e], ignore_index=True)
            e = e.groupby(["date", "hour", "o"], as_index=False).n.sum()
            print("including 2023 from monthly_hist")
        else:
            print(f"2023 incomplete ({len(h)}/12 months) - starting at 2024")
    e = e[e.hour.isin(HOURS)]
    stations = sorted(e.o.unique())
    dates = pd.date_range(e.date.min(), e.date.max(), freq="D")
    g = pd.MultiIndex.from_product([stations, HOURS, dates], names=["o", "hour", "date"]).to_frame(index=False)
    g = g.merge(e, on=["o", "hour", "date"], how="left")
    # opening date = first day with >= 100 entries (廣慈/奉天宮 has stray rows from 2026-08-01 but opened
    # 2026-08-30; counting the empty weeks as history made its lags 0 and its predictions ~0)
    daily = e.groupby(["o", "date"]).n.sum()
    first = daily[daily >= 100].reset_index().groupby("o").date.min()
    g = g[g.date >= g.o.map(first)]                     # drop days before a station opened
    g["n"] = g.n.fillna(0)                              # a missing station-hour on an existing day = 0 trips
    # review fix: station closures (e.g. Circular Line 橋和/中原/板新 shut 2024-04-04..12-11 after the earthquake).
    # A station-day below 2% of the station's median day is a closure: kept out of history, training and scoring.
    sday = g.groupby(["o", "date"]).n.sum()
    closed = sday < 0.02 * sday.groupby(level=0).transform("median")
    closed_idx = closed[closed].index
    g["closed"] = pd.MultiIndex.from_frame(g[["o", "date"]]).isin(closed_idx)
    print(f"closed station-days: {len(closed_idx)} "
          f"({closed[closed].groupby(level=0).size().sort_values(ascending=False).head(8).to_dict()})")

    cal, has_cal = load_calendar(dates, cutoff_hour)
    g = g.merge(cal, on="date", how="left")
    if has_cal:   # a near-empty commuter station on a typhoon day-off is real behaviour, not a closure
        # ...but a station with exactly 0 trips all day is shut (中原/板新/橋和 during the 2024 closure)
        zero = pd.MultiIndex.from_frame(g[["o", "date"]]).isin(sday[sday == 0].index)
        g.loc[(g.typhoon_off > 0) & ~zero, "closed"] = False
    # review fix (evaluation): a closure is only "known in advance" if the station was also closed on D-1.
    # Known closures are dropped from training and scoring; a surprise outage stays in (scored), only out of history.
    cs = g[["o", "date", "closed"]].drop_duplicates(["o", "date"])
    prev = cs.assign(date=cs.date + pd.Timedelta(days=1)).rename(columns={"closed": "closed_prev"})
    g = g.merge(prev, on=["o", "date"], how="left")
    g["closed_known"] = g.closed & g.closed_prev.fillna(False).astype(bool)
    g = g.drop(columns="closed_prev")
    print(f"closed station-days known in advance (dropped): {g.loc[g.closed_known, ['o', 'date']].drop_duplicates().shape[0]}")

    evf = load_events()
    if evf is not None:
        g = g.merge(evf, on=["o", "date"], how="left")
        for c in ["ev_concert", "ev_baseball", "ev_expo_public", "ev_expo_trade", "ev_other", "ev_n"]:
            g[c] = g[c].fillna(0)
        g["ev_near"] = g.ev_near.fillna(-1)                # -1 = no event at/near this station
        if has_cal:   # citywide typhoon day-off: venue events are cancelled/postponed (see events/CORRECTIONS.md)
            ty = g.typhoon_off > 0
            g.loc[ty, ["ev_concert", "ev_baseball", "ev_expo_public", "ev_expo_trade", "ev_other", "ev_n"]] = 0
            g.loc[ty, "ev_near"] = -1
        ev_here = (g.ev_n > 0) & (g.ev_near == 0)          # the venue's own station on an event day
    else:
        ev_here = pd.Series(False, index=g.index)

    # clean lags: same station-hour, k weeks back, skipping special days (and a venue station's event days)
    g = g.sort_values(["o", "hour", "date"]).reset_index(drop=True)
    # only RARE big events leave the clean history (concerts, public expos, other). Baseball (~every weekend
    # in season at the Dome) and trade fairs are part of the station's normal pattern: excluding them left
    # only the few game-free weekends in the baseline and pushed 2026 game-day predictions ~16% too low.
    if evf is None:
        ev_here = ev_here.reindex(g.index)
    elif ev_rule == "all":      # every event day at the venue's own station leaves the clean history
        ev_here = (g.ev_near == 0) & (g.ev_n > 0)
    else:                       # "rare": only concerts, public expos, other big events
        ev_here = (g.ev_near == 0) & ((g.ev_concert + g.ev_expo_public + g.ev_other) > 0)
    g["n_clean"] = g.n.where((g.special == 0) & ~ev_here & ~g.closed)
    by = g.groupby(["o", "hour"]).n_clean
    for k in (1, 2, 3, 4, 5, 6):
        g[f"lag{7 * k}"] = by.shift(7 * k)
    lags4 = g[["lag7", "lag14", "lag21", "lag28"]]
    lags6 = g[["lag7", "lag14", "lag21", "lag28", "lag35", "lag42"]]
    g["med4"] = lags4.median(axis=1).fillna(lags6.median(axis=1))
    g["mean4"] = lags4.mean(axis=1).fillna(lags6.mean(axis=1))
    # fallback when the last 6 weeks hold no clean day (a station reopening after a long closure, e.g.
    # 橋和/板新/中原 2024-12; a venue station with events every week): the last 4 clean same-weekday values,
    # however old. Without it those rows had all-NaN history and the model predicted ~10k at 05:00.
    g["dow_"] = g.date.dt.weekday
    src = g.loc[g.n_clean.notna(), ["o", "hour", "dow_", "date", "n_clean"]].sort_values(["o", "hour", "dow_", "date"])
    rg = src.groupby(["o", "hour", "dow_"]).n_clean
    src["any_med"] = rg.transform(lambda s: s.rolling(4, min_periods=1).median())
    src["any_mean"] = rg.transform(lambda s: s.rolling(4, min_periods=1).mean())
    src = src.drop(columns="n_clean").sort_values("date")
    left = g[["o", "hour", "dow_", "date"]].reset_index().sort_values("date")
    fb = pd.merge_asof(left, src, on="date", by=["o", "hour", "dow_"], allow_exact_matches=False).set_index("index")
    nofill = g.med4.isna()
    g["med4"] = g.med4.fillna(fb.any_med.reindex(g.index))
    g["mean4"] = g.mean4.fillna(fb.any_mean.reindex(g.index))
    print(f"med4 filled from older clean history: {int((nofill & g.med4.notna()).sum()):,} rows")
    g = g.drop(columns="dow_")
    # yesterday (known the evening before), but only if yesterday was an ordinary day: after a typhoon
    # day-off the raw value is ~10% of normal and dragged next-day predictions down by 20-40%
    # review fix: hours 20-01 of D-1 are not observed by the 20:00 cutoff -> use D-2 for those hours
    g["lag1d"] = np.where(g.hour.isin(late_hours), by.shift(2), by.shift(1))

    # EDA v2: day-type-matched baselines. sun4 = median of the last 4 clean Sundays (same station-hour),
    # wk4 = median of the last 4 clean Mon-Fri days. Weekday off-days behave like Sundays,
    # make-up workdays like weekdays.
    def last4(mask, name):
        src = g.loc[mask & g.n_clean.notna(), ["o", "hour", "date", "n_clean"]].sort_values(["o", "hour", "date"])
        src[name] = (src.groupby(["o", "hour"]).n_clean
                     .transform(lambda s: s.rolling(4, min_periods=2).median()))
        src = src.drop(columns="n_clean").rename(columns={"date": "cut"}).sort_values("cut")
        # review fix (leakage): for hours 20-01, D-1's value is not observed by D-1 20:00 -> source must be < D-1
        left = g[["o", "hour", "date"]].reset_index()
        left["cut"] = left.date - pd.to_timedelta(left.hour.isin(late_hours).astype(int), unit="D")
        left = left.sort_values("cut")
        m = pd.merge_asof(left, src, on="cut", by=["o", "hour"], allow_exact_matches=False)
        return m.set_index("index")[name].reindex(g.index)

    g["sun4"] = last4(g.date.dt.weekday == 6, "sun4")
    g["wk4"] = last4(g.date.dt.weekday < 5, "wk4")
    if has_cal:
        offday = (g.weekday_off == 1) | (g.typhoon_off > 0)
        g["base_adj"] = np.where(offday, g.sun4, np.where(g.is_makeup_workday == 1, g.wk4, g.med4))
        g["base_adj"] = g.base_adj.fillna(g.med4)
        g["warn_gust"] = 0.0
    else:
        g["base_adj"] = g.med4
    g = g.drop(columns=["lag35", "lag42", "n_clean"])

    g["dow"], g["month"], g["year"] = g.date.dt.weekday, g.date.dt.month, g.date.dt.year
    g["doy"] = g.date.dt.dayofyear
    # only meaningful for stations that opened inside the data window; older stations count as mature (36),
    # otherwise this becomes a disguised time trend the trees cannot extrapolate
    opened_late = g.o.map(first) > dates[0]
    g["months_open"] = np.where(opened_late, ((g.date - g.o.map(first)).dt.days // 30).clip(upper=36), 36)

    # station profile features from a period that precedes every evaluation window (no leakage):
    # 2023 when available (walk-forward folds start 2024-07), otherwise the original train period
    prof_end = "2023-12-31" if g.date.min() <= pd.Timestamp("2023-01-31") else TRAIN_END
    if prof_end == TRAIN_END:
        print("WARNING: no 2023 data -> station profiles use data up to TRAIN_END; walk-forward folds F1-F3 would leak")
    tr = g[(g.date <= prof_end) & (g.special == 0)]
    daily = tr.groupby(["o", "date"]).n.sum().reset_index()
    daily["we"] = daily.date.dt.weekday >= 5
    prof = daily.groupby(["o", "we"]).n.mean().unstack()
    ratio = (prof[True] / prof[False]).rename("st_weekend_ratio")
    wk = tr[tr.dow < 5]
    am = wk[wk.hour.isin([7, 8, 9])].groupby("o").n.sum()
    pm = wk[wk.hour.isin([17, 18, 19])].groupby("o").n.sum()
    amr = (am / (am + pm)).rename("st_am_share")
    size = daily.groupby("o").n.mean().rename("st_daily_mean")
    g = g.merge(pd.concat([ratio, amr, size], axis=1), left_on="o", right_index=True, how="left")

    # behavioural station clusters (src/v2/station_clusters.py, train period only); new stations -> "new"
    cf = PROC / "station_clusters.csv"
    if cf.exists():
        cl = pd.read_csv(cf).set_index("o").cluster.astype(str)
        g["st_cluster"] = g.o.map(cl).fillna("new")

    # memory (2023 + 2024-26 = 3.5M rows on a 8 GB machine): store floats as float32 BEFORE the weather merge.
    # The table was always saved as float32 (loop at the end); n stays float64 so y = log1p(n) is unchanged.
    for c in g.select_dtypes("float64").columns.drop("n", errors="ignore"):
        g[c] = g[c].astype("float32")
    zones = station_zones(stations)
    g["zone"] = g.o.map(zones)
    w = load_weather(wx_proxy)
    if w is not None:
        for c in w.select_dtypes("float64").columns:
            w[c] = w[c].astype("float32")
        g = g.merge(w, on=["zone", "date", "hour"], how="left")
        if has_cal:   # EDA v2: warning days without a day-off dip only when strong gusts are forecast
            warn = ((g.sea_warning == 1) | (g.land_warning == 1)) & (g.typhoon_off == 0)
            g["warn_gust"] = np.where(warn, g.fc_gust_day_max.fillna(0), 0.0)

    # memory: release intermediates still referenced by this function before the final row filter copies g
    del e, src, left, fb, tr, wk, daily, cs, prev, sday, closed
    import gc
    gc.collect()
    g = g[~g.closed_known].drop(columns=["closed", "closed_known"])   # known closures: neither trained on nor scored
    g["split"] = np.select([g.date <= TRAIN_END, g.date <= VAL_END], ["train", "val"], "test")
    g["y"] = np.log1p(g.n)
    for c in g.select_dtypes("float64").columns:
        g[c] = g[c].astype("float32")
    g.to_pickle(PROC / out_name)
    print(f"rows {len(g):,}  cols {g.shape[1]}  calendar={has_cal}  weather={w is not None}  -> {out_name}")
    print(g.split.value_counts().to_string())
    return g


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ev-rule", default="rare", choices=["rare", "all"])
    ap.add_argument("--out", default="model_table.pkl")
    ap.add_argument("--no-2023", action="store_true")
    ap.add_argument("--cutoff-hour", type=int, default=CUTOFF_HOUR, help="forecast time on D-1 (v2: 20, research: 22)")
    ap.add_argument("--wx-proxy", action="store_true", help="fill pre-2024-01-19 forecast gaps with observations")
    a = ap.parse_args()
    build(a.ev_rule, a.out, not a.no_2023, a.wx_proxy, a.cutoff_hour)
