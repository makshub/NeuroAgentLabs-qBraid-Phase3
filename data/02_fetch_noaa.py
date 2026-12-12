#!/usr/bin/env python3
"""
data/02_fetch_noaa.py
---------------------
Track A (weather) | NeuroAgent QRC.

Downloads NOAA GSOD daily mean temperature for three stations using the
KEYLESS bulk-file endpoint (no API token — chosen for reproducibility):

  https://www.ncei.noaa.gov/data/global-summary-of-the-day/access/<YEAR>/<STATION>.csv

Stations : Singapore Changi 48698099999 | London Heathrow 03772099999 |
           Chicago O'Hare    72530094846
Range    : 2000 .. 2023  (TRAIN 2000-2018 | TEST 2019-2023)
Variable : TEMP (deg F in GSOD, missing 9999.9) -> converted to deg C.

NOTE: gap interpolation, seasonal decomposition and z-scoring happen later in
data/05_preprocess_ts.py. This script stages a clean daily series per station
on a common calendar (missing -> NaN), plus train/test masks.

Output : ~/neuroagent_qrc/data/noaa_temp.npz
Runtime: ~2min   |   No API key required.
"""

from __future__ import annotations
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

STATIONS = {
    "singapore": "48698099999",
    "london":    "03772099999",
    "chicago":   "72530094846",
}
YEARS       = range(2000, 2024)          # 2000..2023 inclusive
TRAIN_YEARS = (2000, 2018)
TEST_YEARS  = (2019, 2023)
BASE_URL    = "https://www.ncei.noaa.gov/data/global-summary-of-the-day/access"
MISSING_F   = 9999.9

DATA_DIR = Path(__file__).resolve().parent      # <repo>/data (this script lives here)
RAW_DIR  = DATA_DIR / "raw" / "noaa"
OUT_PATH = DATA_DIR / "noaa_temp.npz"


def _fetch_station_year(station: str, year: int) -> pd.DataFrame | None:
    """Download one station-year CSV (cached). Returns DataFrame or None."""
    cache = RAW_DIR / station / f"{year}.csv"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        text = cache.read_text()
    else:
        url = f"{BASE_URL}/{year}/{station}.csv"
        r = requests.get(url, timeout=60)
        if r.status_code != 200 or not r.text.strip():
            print(f"     [skip] {station} {year} (HTTP {r.status_code})")
            return None
        text = r.text
        cache.write_text(text)
    df = pd.read_csv(io.StringIO(text), usecols=["DATE", "TEMP"])
    return df


def _station_series(station: str) -> pd.Series:
    frames = [f for y in YEARS if (f := _fetch_station_year(station, y)) is not None]
    if not frames:
        raise RuntimeError(f"No data downloaded for station {station}.")
    df = pd.concat(frames, ignore_index=True)
    df["DATE"] = pd.to_datetime(df["DATE"])
    df["TEMP"] = df["TEMP"].where(df["TEMP"] != MISSING_F)        # mask missing
    df["temp_c"] = (df["TEMP"] - 32.0) * 5.0 / 9.0               # F -> C
    s = df.set_index("DATE")["temp_c"].sort_index()
    return s[~s.index.duplicated(keep="first")]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    series = {name: _station_series(sid) for name, sid in STATIONS.items()}

    # common daily calendar spanning all stations
    start = min(s.index.min() for s in series.values())
    end   = max(s.index.max() for s in series.values())
    cal   = pd.date_range(start, end, freq="D")

    aligned = {name: s.reindex(cal).to_numpy(dtype=np.float64)
               for name, s in series.items()}

    years      = cal.year.to_numpy()
    train_mask = (years >= TRAIN_YEARS[0]) & (years <= TRAIN_YEARS[1])
    test_mask  = (years >= TEST_YEARS[0])  & (years <= TEST_YEARS[1])
    dates      = cal.strftime("%Y-%m-%d").to_numpy()

    np.savez(OUT_PATH, dates=dates, train_mask=train_mask, test_mask=test_mask,
             **{name: arr for name, arr in aligned.items()})

    man = DATA_DIR / "manifest.json"
    data = json.loads(man.read_text()) if man.exists() else {}
    data["noaa_temp.npz"] = {
        "sha256_16": _sha256(OUT_PATH), "n_days": int(len(cal)),
        "stations": list(STATIONS), "source": "NOAA GSOD (keyless)",
    }
    man.write_text(json.dumps(data, indent=2))

    print(f"[OK] noaa_temp -> {OUT_PATH}")
    print(f"     days={len(cal)}  range {dates[0]} .. {dates[-1]}")
    for name, arr in aligned.items():
        miss = np.isnan(arr).mean() * 100
        print(f"     {name:<10} missing={miss:4.1f}%  "
              f"mean={np.nanmean(arr):5.1f}C")


if __name__ == "__main__":
    main()
