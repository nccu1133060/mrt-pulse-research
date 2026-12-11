"""Typhoon day-off rows inside a walk-forward fold, using only typhoons that happened before the fold's cut.

The v2 `--apply` used one fixed spec that had been chosen after looking at every typhoon (incl. later ones).
Here each fold chooses its own spec by leave-one-typhoon-out over the past typhoons only (when there are at
least MIN_FOR_SELECTION of them; otherwise the constant ratio of the past typhoons), refits it on all past
typhoons, and predicts the fold's typhoon days."""
import pandas as pd

import research  # noqa: F401
import typhoon_v2 as tv
from typhoon_nested import make_predict

DEFAULT = "常數（其他颱風平均）"
MIN_FOR_SELECTION = 3


def _pooled(x):
    return tv.wape(x.n, x.p)


def fold_typhoon_predict(t, cut, test_names, specs=None, min_for_selection=MIN_FOR_SELECTION):
    """t: station-hour typhoon rows (with base) of all typhoons; returns (predictions for the test typhoons'
    rows AFTER the cut, info). Training uses rows dated on or before the cut only (row level, so a typhoon
    spanning the cut contributes only its earlier days). With no past typhoon, returns no rows."""
    specs = specs or tv.SPECS
    cut = pd.Timestamp(cut)
    t = t.assign(typhoon_name=t.typhoon_name.astype(str))     # categorical names would list unseen typhoons
    past = t[t.date <= cut]
    future = t[(t.date > cut) & t.typhoon_name.isin(test_names)].copy()
    future["typhoon_name"] = future.typhoon_name.astype(str) + "@test"      # never mixed with past rows
    first = past.groupby("typhoon_name").date.min().sort_values()
    train = list(first.index)
    if not train or future.empty:
        return future.iloc[:0].assign(p=[]), {"train": train, "chosen": None, "inner_scores": {}}
    predict = make_predict(pd.concat([past, future]), specs)
    inner = {}
    if len(train) >= min_for_selection:
        for k in specs:
            inner[k] = _pooled(pd.concat([predict(k, [n for n in train if n != m], m) for m in train]))
        chosen = min(inner, key=inner.get)
    else:
        chosen = DEFAULT
    x = pd.concat([predict(chosen, train, nm) for nm in sorted(future.typhoon_name.unique())])
    x["typhoon_name"] = x.typhoon_name.str.removesuffix("@test")
    return x, {"train": train, "chosen": chosen, "inner_scores": inner}
