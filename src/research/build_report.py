"""Markdown tables (and figures) for docs/research/ generated from the result JSON, so every number in the paper
comes from the run. Usage: python src/research/build_report.py [tag]  -> docs/research/tables.md, fig/*.png"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research import OUT, ROOT  # noqa: E402

NAMES = {"m0": "M0 過去4週中位數", "m1": "M1 依日子類型基準", "m2": "M2 Ridge", "m3": "M3 LightGBM",
         "m4": "M4 XGBoost", "m4_raw": "M4（颱風日不用模組）", "m5": "M5 分層分解", "m4s": "M4＋空間滯後",
         "m6": "M6 NNLS 堆疊"}
MAIN_COLS = ["站×時 WAPE", "站×日 WAPE", "全網×日 WAPE", "全網×日 MAPE"]


def model_table(res, fold, cols):
    m = res["folds"][fold]["指標"]
    lines = ["| 模型 | " + " | ".join(MAIN_COLS) + " |", "|---|" + "---|" * len(MAIN_COLS)]
    for c in cols:
        if c in m:
            lines.append(f"| {NAMES.get(c, c)} | " + " | ".join(str(m[c][k]) for k in MAIN_COLS) + " |")
    return "\n".join(lines)


def breakdown_table(res, fold, cols, key):
    m = res["folds"][fold]["指標"]
    cats = sorted({k for c in cols if c in m for k in m[c][key]})
    lines = ["| 模型 | " + " | ".join(cats) + " |", "|---|" + "---|" * len(cats)]
    for c in cols:
        if c in m:
            lines.append(f"| {NAMES.get(c, c)} | " + " | ".join(str(m[c][key].get(k, "–")) for k in cats) + " |")
    return "\n".join(lines)


def main(tag="main22"):
    res = json.loads((OUT / f"analysis_{tag}.json").read_text(encoding="utf-8"))
    cols = ["m0", "m1", "m2", "m3", "m4", "m5", "m4s", "m6"]
    out = [f"# 結果表（自動產生：`python src/research/build_report.py {tag}`）\n"]
    for f in res["folds"]:
        if "指標" not in res["folds"][f]:
            continue
        out += [f"## {f}\n", model_table(res, f, cols), "", "依日子類型（站×時 WAPE）\n",
                breakdown_table(res, f, cols, "日子類型"), "", "依車站類型（站×時 WAPE）\n",
                breakdown_table(res, f, cols, "車站類型"), ""]
    d = ROOT / "docs" / "research"
    d.mkdir(parents=True, exist_ok=True)
    (d / "tables.md").write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["main22"]))
