"""Tests that respect day-to-day dependence: Diebold-Mariano with a Newey-West variance and a
weekly block bootstrap. Loss differential d_t = L_baseline(t) - L_model(t), one value per day."""
import numpy as np
from scipy import stats as st


def newey_west_var_of_mean(d, lag):
    d = np.asarray(d, float)
    n = len(d)
    u = d - d.mean()
    s = u @ u / n
    for l in range(1, lag + 1):
        s += 2 * (1 - l / (lag + 1)) * (u[l:] @ u[:-l]) / n
    return s / n


def dm_test(d, lag=7):
    """H1: mean(d) > 0 (the model's daily loss is lower). Returns mean, t, one-sided p (normal approximation)."""
    d = np.asarray(d, float)
    t = d.mean() / np.sqrt(newey_west_var_of_mean(d, lag))
    return {"mean": float(d.mean()), "t": float(t), "p_one_sided": float(st.norm.sf(t)), "days": int(len(d)), "lag": lag}


def week_block_indices(dates, rng, weeks=1):
    """row indices of one bootstrap sample drawn by blocks of `weeks` consecutive calendar weeks (with
    replacement; the sample has as many blocks as the data)"""
    wk = dates.dt.to_period("W")
    first = wk.min()
    blk = ((wk - first).apply(lambda x: x.n) // weeks).values
    uniq = np.unique(blk)
    wk = blk
    rows = {w: np.flatnonzero(wk == w) for w in uniq}
    draw = rng.choice(len(uniq), size=len(uniq), replace=True)
    return np.concatenate([rows[uniq[i]] for i in draw])


def block_bootstrap_improvement(daily, n_boot=2000, seed=0, weeks=1):
    """daily: date, err_base, err_model (sum of |actual - pred| per day). Improvement = 1 - sum err_model /
    sum err_base (= relative WAPE reduction); 95% CI from a weekly block bootstrap."""
    rng = np.random.default_rng(seed)
    point = 1 - daily.err_model.sum() / daily.err_base.sum()
    eb, em = daily.err_base.values, daily.err_model.values
    sims = []
    for _ in range(n_boot):
        i = week_block_indices(daily.date, rng, weeks)
        sims.append(1 - em[i].sum() / eb[i].sum())
    lo, hi = np.percentile(sims, [2.5, 97.5])
    return {"improvement": float(point), "ci95": [float(lo), float(hi)], "n_boot": n_boot, "seed": seed,
            "block_weeks": weeks}
