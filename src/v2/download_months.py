"""Download + aggregate specific OD months (e.g. historical typhoon windows) into
data/processed/monthly_hist/ — kept apart from the main 2024-2026 monthly files.
Usage: python src/v2/download_months.py 201707 201708 201909 ...
Raw CSVs are deleted after aggregation (each month is ~300 MB)."""
import io
import sys
import time
from pathlib import Path
import urllib.request

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
DST = ROOT / "data" / "processed" / "monthly_hist"
INDEX_URL = ("https://data.taipei/api/dataset/63f31c7e-7fc3-418b-bd82-b95158755b4d/"
             "resource/eb481f58-1238-4cff-8caa-fa7bb20cb4f4/download")


def url_index():
    # requests (certifi CA bundle): Python 3.13+ urllib rejects data.taipei's certificate under
    # VERIFY_X509_STRICT ("Missing Subject Key Identifier"); the certificate is still fully verified here
    import requests
    r = requests.get(INDEX_URL, timeout=60)
    r.raise_for_status()
    idx = pd.read_csv(io.BytesIO(r.content), encoding="utf-8-sig")
    idx.columns = ["seq", "year", "month", "url", "note"][:len(idx.columns)]
    idx["ym"] = idx.year.astype(str) + idx.month.astype(int).map("{:02d}".format)
    return dict(zip(idx.ym, idx.url))


def main(months):
    RAW.mkdir(parents=True, exist_ok=True); DST.mkdir(parents=True, exist_ok=True)
    urls = url_index()
    for ym in months:
        if (DST / f"entries_{ym}.csv").exists():
            print(f"[{ym}] already aggregated", flush=True); continue
        if ym not in urls:
            print(f"[{ym}] not in the open-data index", flush=True); continue
        tmp = RAW / f"mrt_od_{ym}_tmp.csv"
        t0 = time.time()
        for attempt in range(3):
            try:
                urllib.request.urlretrieve(urls[ym], tmp); break
            except Exception as ex:                     # transient network errors
                print(f"[{ym}] retry {attempt + 1}: {ex}", flush=True); time.sleep(10)
        try:
            df = pd.read_csv(tmp, encoding="utf-8-sig")
            df.columns = ["date", "hour", "o", "dst", "n"]
            df["n"] = pd.to_numeric(df.n, errors="coerce").fillna(0).astype(int)
            df.groupby(["date", "hour", "o"], as_index=False).n.sum().to_csv(DST / f"entries_{ym}.csv", index=False)
            print(f"[{ym}] {len(df):,} OD rows -> aggregated in {time.time() - t0:.0f}s", flush=True)
        finally:
            if tmp.exists():
                tmp.unlink()


if __name__ == "__main__":
    main(sys.argv[1:])
