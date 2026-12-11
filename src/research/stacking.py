"""M6: non-negative stacking of the base models' out-of-sample predictions (weights >= 0, sum to 1).
Fold k's weights are learned only from the predictions of folds before k (time-ordered stacking)."""
import numpy as np


def nnls_weights(P, y):
    """exact least squares P @ w ~ y subject to w >= 0 and sum(w) = 1.
    With few base models (<= 6) every support set is tried: on a support S the equality-constrained optimum is
    w_S = Q_S^-1 (c_S - lam 1), lam = (1'Q_S^-1 c_S - 1) / (1'Q_S^-1 1); the best feasible one is the solution
    (the problem is convex, so the KKT point is among them)."""
    from itertools import combinations
    P, y = np.asarray(P, float), np.asarray(y, float)
    k = P.shape[1]
    Q, c, yy = P.T @ P, P.T @ y, y @ y
    best, best_w = np.inf, None
    for r in range(1, k + 1):
        for S in combinations(range(k), r):
            S = list(S)
            Qs = Q[np.ix_(S, S)]
            try:
                Qi = np.linalg.inv(Qs)
            except np.linalg.LinAlgError:
                continue
            one = np.ones(r)
            lam = (one @ Qi @ c[S] - 1) / (one @ Qi @ one)
            ws = Qi @ (c[S] - lam * one)
            if (ws < -1e-12).any():
                continue
            w = np.zeros(k)
            w[S] = np.clip(ws, 0, None)
            w /= w.sum()
            sse = w @ Q @ w - 2 * c @ w + yy
            if sse < best - 1e-9 * abs(best if np.isfinite(best) else 1):
                best, best_w = sse, w
    return best_w


def stack(preds, order, cols):
    """preds: fold -> frame with n and the base-model columns (out-of-sample). For each fold after the first,
    learn NNLS weights on all earlier folds and combine. Returns fold -> {weights, learned_on, pred}."""
    out = {}
    for i, f in enumerate(order):
        if i == 0:
            continue
        past = order[:i]
        hist = np.vstack([preds[k][cols].values for k in past])
        y = np.concatenate([preds[k].n.values for k in past])
        w = nnls_weights(hist, y)
        out[f] = {"weights": w, "learned_on": list(past), "pred": preds[f][cols].values @ w}
    return out
