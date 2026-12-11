"""Freeze the research configuration before the clean test on 2026-11 data: one SHA-256 over the code that
produces the numbers, the pinned requirements and the model/evaluation settings. Rerun the clean test only if
the hash still matches. Usage: python src/research/freeze.py  -> results/research/frozen_config.json"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research import OUT, ROOT  # noqa: E402

CODE = ["src/v2/dataset.py", "src/v2/common.py", "src/v2/train_tabular.py", "src/v2/typhoon_v2.py",
        "src/v2/typhoon_nested.py", "src/research/__init__.py", "src/research/folds.py", "src/research/models.py",
        "src/research/run_walkforward.py", "src/research/typhoon_fold.py", "src/research/network.py",
        "src/research/stacking.py", "src/research/spatial.py", "src/research/stats.py",
        "src/research/analyze.py", "src/research/features.py",
        "src/research/station_types.py", "data/processed/station_clusters.csv", "data/geo/osm_metro_lines.json",
        "requirements.txt"]


def config_hash(files, settings):
    h = hashlib.sha256()
    for f in files:
        h.update(Path(f).name.encode())
        h.update(Path(f).read_bytes().replace(b"\r\n", b"\n"))      # line endings do not change the config
    h.update(json.dumps(settings, sort_keys=True, ensure_ascii=False).encode())
    return h.hexdigest()


def main():
    metrics = json.loads((OUT / "metrics_main22.json").read_text(encoding="utf-8"))
    settings = {"cutoff_hour": 22, "table": "model_table_allwx22.pkl", "xgb": {"eta": 0.05, "rounds": 1500},
                "m3_lgb": (metrics["MAIN"]["config"].get("updated", {}).get("lgb")
                           or metrics["MAIN"]["config"].get("lgb") or "default"),
                "folds": "src/research/folds.py", "spatial_grid": "analyze.SPATIAL_GRID"}
    files = [ROOT / f for f in CODE]
    rec = {"sha256": config_hash(files, settings), "settings": settings, "files": CODE,
           "clean_test_2026_11": [
               "python src/v2/download_months.py 202611   # then append to data/processed/entries.csv",
               "extend calendar (mark 2026-11-28 election), weather (fetch_weather.py END=2026-11-30), events",
               "python src/v2/dataset.py --ev-rule all --wx-proxy --cutoff-hour 22 --out model_table_allwx22_nov.pkl",
               "python src/research/run_walkforward.py --table model_table_allwx22_nov.pkl --tag clean --folds CLEAN --models m0,m1,m2,m4,m3   # fold CLEAN is already defined (folds.CLEAN)",
               "python src/research/freeze.py --check   # must print the same sha256"]}
    if "--check" in sys.argv:
        old = json.loads((OUT / "frozen_config.json").read_text(encoding="utf-8"))["sha256"]
        ok = old == rec["sha256"]
        print("MATCH" if ok else "CHANGED", rec["sha256"])
        sys.exit(0 if ok else 1)
    (OUT / "frozen_config.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(rec["sha256"])


if __name__ == "__main__":
    main()
