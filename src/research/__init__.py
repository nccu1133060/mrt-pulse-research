"""Data-mining study (2026-12): M0-M6, spatial lag, evaluation. Plan: docs/superpowers/plans/2026-12-10-datamining-research.md"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "src" / "v2"
if str(V2) not in sys.path:          # reuse the v2 modules (common, train_tabular, typhoon_v2)
    sys.path.insert(0, str(V2))
OUT = ROOT / "results" / "research"
