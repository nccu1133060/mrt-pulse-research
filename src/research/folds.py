"""Walk-forward folds (expanding window). F1-F3 are the development folds (all decisions), MAIN (2026) is a
reference check that was looked at many times, F0 only produces out-of-sample predictions for stacking."""
FOLDS = {   # name -> (last training day, first scored day, last scored day)
    "F0": ("2023-12-31", "2024-01-19", "2024-06-30"),   # forecasts archived from 2024-01-19 (earlier = observed)
    "F1": ("2024-06-30", "2024-07-01", "2024-12-31"),
    "F2": ("2024-12-31", "2025-01-01", "2025-06-30"),
    "F3": ("2025-06-30", "2025-07-01", "2025-12-31"),
    "MAIN": ("2025-12-31", "2026-01-01", "2026-10-31"),
}
DEV = ("F1", "F2", "F3")
# the clean test on data published after the config was frozen (2026-11): kept apart from FOLDS so the
# development code paths never touch it, and defined now so running it needs no code change after freezing
CLEAN = {"CLEAN": ("2026-10-31", "2026-11-01", "2026-11-30")}


def fold_bounds(fold):
    return FOLDS[fold] if fold in FOLDS else CLEAN[fold]


def split(g, fold, has_hist):
    """fit rows: up to the cut and with some history; score rows: every row of the window"""
    cut, lo, hi = fold_bounds(fold)
    fit = g[(g.date <= cut) & has_hist]
    sc = g[(g.date >= lo) & (g.date <= hi)]
    return fit, sc
