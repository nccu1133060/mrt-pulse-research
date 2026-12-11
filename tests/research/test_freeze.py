from pathlib import Path

from research import freeze


def test_hash_is_deterministic_and_changes_with_any_file(monkeypatch):
    d = Path(__file__).parent / "_tmp"
    d.mkdir(exist_ok=True)
    a, b = d / "a.py", d / "b.txt"
    a.write_text("x = 1\n", encoding="utf-8"); b.write_text("pandas==3\n", encoding="utf-8")
    h1 = freeze.config_hash([a, b], {"eta": 0.05})
    assert h1 == freeze.config_hash([a, b], {"eta": 0.05})
    a.write_text("x = 2\n", encoding="utf-8")
    assert freeze.config_hash([a, b], {"eta": 0.05}) != h1
    assert freeze.config_hash([a, b], {"eta": 0.08}) != freeze.config_hash([a, b], {"eta": 0.05})
