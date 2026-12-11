import importlib
import sys


def test_train_tabular_imports_without_catboost(monkeypatch):
    monkeypatch.setitem(sys.modules, "catboost", None)   # simulate catboost not installed
    sys.modules.pop("train_tabular", None)
    mod = importlib.import_module("train_tabular")
    assert hasattr(mod, "fit_predict")
