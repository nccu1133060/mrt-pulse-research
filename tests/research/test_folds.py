import pandas as pd

from research.folds import FOLDS, split


def table():
    d = pd.date_range("2023-01-01", "2026-10-31", freq="D")
    g = pd.DataFrame({"date": d, "n": 1.0})
    g["has_hist"] = d.dayofyear % 5 != 0          # some rows without history
    return g


def test_every_fold_trains_strictly_before_it_tests():
    g = table()
    for f in FOLDS:
        fit, sc = split(g, f, g.has_hist)
        assert fit.date.max() < sc.date.min(), f
        assert len(fit) and len(sc)


def test_history_filter_applies_to_fit_only():
    g = table()
    fit, sc = split(g, "F1", g.has_hist)
    assert fit.has_hist.all()
    assert (~sc.has_hist).any()                   # scoring keeps rows without history


def test_f0_trains_on_2023_only_and_main_covers_2026():
    g = table().assign(has_hist=True)             # boundaries only
    fit, sc = split(g, "F0", g.has_hist)
    assert fit.date.min().year == 2023 and fit.date.max() == pd.Timestamp("2023-12-31")
    assert sc.date.min() == pd.Timestamp("2024-01-19") and sc.date.max() == pd.Timestamp("2024-06-30")  # first archived forecast
    fit, sc = split(g, "MAIN", g.has_hist)
    assert sc.date.min() == pd.Timestamp("2026-01-01") and sc.date.max() == pd.Timestamp("2026-10-31")


def test_clean_fold_is_defined_without_joining_the_development_folds():
    from research.folds import CLEAN, fold_bounds
    assert "CLEAN" in CLEAN and "CLEAN" not in FOLDS
    assert fold_bounds("CLEAN") == ("2026-10-31", "2026-11-01", "2026-11-30")
    assert fold_bounds("F1") == FOLDS["F1"]
