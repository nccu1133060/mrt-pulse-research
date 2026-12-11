"""Nested leave-one-typhoon-out for the typhoon day-off module (REVIEW_NOTES §5.1).

typhoon_v2.py picks the best of 8 specs by leave-one-typhoon-out error and reports that same error, so the
choice and the score use the same typhoons. Here:
  outer loop: hold out one typhoon as the exam
  inner loop: leave-one-typhoon-out over the remaining typhoons only, pick the spec with the lowest error
  report    : only the outer error of the chosen spec (refit on all remaining typhoons), per typhoon.
Leave-one-typhoon-out treats typhoons as exchangeable events, so a 2024 typhoon can be predicted from 2026 ones.
That is intended here (it measures the spec SELECTION). The strictly time-ordered version used inside the
walk-forward folds is src/research/typhoon_fold.py (only typhoon rows before each fold's cut).
"""
import numpy as np
import pandas as pd

import typhoon_v2 as tv


def make_predict(t, specs):
    """t: station-hour typhoon rows (with base). Returns predict(spec_key, train_names, test_name) that fits
    specs[spec_key] on the listed training typhoons only and predicts the test typhoon's rows."""
    h = tv.hourly_table(t)

    def predict(key, train, test):
        tr, te = h[h.name.isin(train)], h[h.name == test]
        ttr, tte = t[t.typhoon_name.isin(train)], t[t.typhoon_name == test].copy()
        return tv.predict_spec(tr, te, ttr, tte, specs[key])

    return predict


def nested_loto(names, specs, predict, score):
    """names: typhoons; specs: spec keys; predict(spec, train_names, test_name) -> frame with n, p;
    score(frame) -> error (lower is better). Returns one dict per outer typhoon."""
    out = []
    for held in names:
        rest = [n for n in names if n != held]
        inner_calls, inner_scores, inner_frames = [], {}, {}
        for spec in specs:
            frames = []
            for test in rest:
                train = [n for n in rest if n != test]
                inner_calls.append((spec, tuple(train), test))
                frames.append(predict(spec, train, test))
            inner_frames[spec] = pd.concat(frames)
            inner_scores[spec] = score(inner_frames[spec])
        chosen = min(specs, key=lambda s: inner_scores[s])
        outer_call = (chosen, tuple(rest), held)
        out.append({"name": held, "chosen": chosen, "inner_scores": inner_scores, "inner_calls": inner_calls,
                    "outer_call": outer_call, "outer": predict(chosen, rest, held),
                    "inner_pred": inner_frames[chosen]})
    return out



def interval_coverage(inner, outer, level=0.9):
    """split-conformal style interval: quantiles of the inner (out-of-sample, other typhoons) log residuals,
    applied to the outer predictions; share of outer actuals inside, at station-hour and network-day level"""
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    r = np.log((inner.n + 1) / (inner.p + 1))
    ql, qh = np.quantile(r, [lo, hi])
    a, b = (outer.p + 1) * np.exp(ql) - 1, (outer.p + 1) * np.exp(qh) - 1
    di = inner.groupby("date")[["n", "p"]].sum()
    rd = np.log(di.n / di.p)
    dl, dh = (np.quantile(rd, [lo, hi]) if len(rd) > 1 else (rd.min(), rd.max()))
    do = outer.groupby("date")[["n", "p"]].sum()
    inside_day = ((do.n >= do.p * np.exp(dl)) & (do.n <= do.p * np.exp(dh)))
    return {"水準": level, "站×時涵蓋率": float(((outer.n >= a) & (outer.n <= b)).mean()),
            "區間（log 殘差）": [float(ql), float(qh)], "全網×日涵蓋": int(inside_day.sum()),
            "全網×日天數": int(len(do)), "全網×日區間（倍數）": [float(np.exp(dl)), float(np.exp(dh))]}


SCORE_FROM = "2024-01-01"   # same selection window as typhoon_v2.py ("2024–26（9天）"); 卡努 2023 trains only


def score_from(x, start=SCORE_FROM):
    """pooled WAPE (%) over rows on or after start"""
    y = x[x.date >= start]
    return tv.wape(y.n, y.p)


def load_typhoon_rows(table):
    g = pd.read_pickle(tv.ROOT / "data" / "processed" / table)
    t = g.loc[g.typhoon_off > 0, [c for c in tv.COLS if c in g.columns]].copy()
    del g
    t["o"] = t.o.astype(str)
    t["base"] = t.sun4.fillna(t.base_adj).fillna(0)
    return t


def main(table="model_table_allwx.pkl", out_name="typhoon_nested_loto.json", with_cluster=False):
    import json
    t = load_typhoon_rows(table)
    names = sorted(t.typhoon_name.unique(), key=lambda n: t.loc[t.typhoon_name == n, "date"].min())
    days = {n: sorted(t.loc[t.typhoon_name == n, "date"].dt.strftime("%m-%d").unique()) for n in names}
    print("typhoons:", {n: f"{t.loc[t.typhoon_name == n, 'date'].min():%Y} {d}" for n, d in days.items()})
    allspecs = {**tv.SPECS, **(tv.CLUSTER_SPEC if with_cluster else {})}
    specs = list(allspecs)
    predict = make_predict(t, allspecs)

    # (1) the original, optimistic procedure: plain LOTO per spec, pick the best, report the same number
    flat = {k: pd.concat([predict(k, [n for n in names if n != m], m) for m in names]) for k in specs}
    flat_score = {k: score_from(x) for k, x in flat.items()}
    best = min(specs, key=flat_score.get)

    # (2) nested: selection inside, only the outer error is reported
    nest = nested_loto(names, specs, predict, score_from)
    outer = pd.concat([r["outer"] for r in nest])

    rows = []
    for r in nest:
        x = r["outer"]
        if x.date.min() < pd.Timestamp(SCORE_FROM):
            continue
        rows.append({"颱風": r["name"], "年": int(x.date.dt.year.iloc[0]), "天數": x.date.nunique(),
                     "選到的做法": r["chosen"],
                     "巢狀外層 WAPE": round(score_from(x), 2),
                     "固定做法 WAPE": round(score_from(flat[best][flat[best].typhoon_name == r["name"]]), 2),
                     "預測÷實際": round(float(x.p.sum() / x.n.sum()), 2),
                     "站×時列數": int(len(x)),
                     "90% 區間涵蓋": interval_coverage(r["inner_pred"], x)})
    per = pd.DataFrame(rows)
    pooled_cov = sum(r["90% 區間涵蓋"]["站×時涵蓋率"] * r["站×時列數"] for r in rows) / sum(r["站×時列數"] for r in rows)
    day_cov = (sum(r["90% 區間涵蓋"]["全網×日涵蓋"] for r in rows), sum(r["90% 區間涵蓋"]["全網×日天數"] for r in rows))
    y26 = lambda x: x[x.date >= "2026-01-01"]
    summary = {
        "選擇視窗": f"{SCORE_FROM} 起的颱風停班日（卡努 2023 只當訓練資料）",
        "原本做法（挑最好再報告同一個數字）": {"選到": best, "2024–26": round(flat_score[best], 2),
                                         "2026": round(tv.wape(y26(flat[best]).n, y26(flat[best]).p), 2)},
        "巢狀留一（只報告外層）": {"2024–26": round(score_from(outer), 2),
                              "2026": round(tv.wape(y26(outer).n, y26(outer).p), 2)},
        "各做法單層留一 2024–26": {k: round(v, 2) for k, v in flat_score.items()},
        "逐場": per.to_dict(orient="records"),
        "內層分數": {r["name"]: {k: round(v, 2) for k, v in r["inner_scores"].items()} for r in nest},
        "資料表": table,
        "候選做法": specs,
        "90% 區間涵蓋（2024–26 合計）": {"站×時": round(pooled_cov, 3), "全網×日": f"{day_cov[0]}/{day_cov[1]}"},
    }
    pd.set_option("display.width", 250)
    print(per.drop(columns=['90% 區間涵蓋']).to_string(index=False))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("逐場", "內層分數")}, ensure_ascii=False, indent=1))
    (tv.RES / out_name).write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return summary


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default="model_table_allwx.pkl")
    ap.add_argument("--out", default="typhoon_nested_loto.json")
    ap.add_argument("--with-cluster", action="store_true", help="add the cluster-shrinkage station factor as a candidate")
    a = ap.parse_args()
    main(a.table, a.out, a.with_cluster)
