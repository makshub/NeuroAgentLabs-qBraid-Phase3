#!/usr/bin/env python3
"""
data/01_fetch_sp500.py   (cache-first, repo-relative, no parquet dependency)
----------------------------------------------------------------------------
Track A (finance) | NeuroAgent QRC | replicates Li et al. (2025) data setup.

Computes MONTHLY log realised volatility from S&P 500 daily closes.
  RV_m  = sum_{t in month m} r_t^2 ,  r_t = log(Close_t / Close_{t-1})
  logRV = log(RV_m)

Data source priority:
  1. <repo>/data/raw/spx_daily.csv   (committed cache -- read & return, never rewritten)
  2. Stooq    https://stooq.com/q/d/l/?s=^spx&i=d   (apikey/JS-gated -> may fail)
  3. yfinance ^GSPC                                (Yahoo rate-limits -> may fail)
On a successful live download, the data is cached to spx_daily.csv for next time.

>>> RECOMMENDED: download the CSV once in a browser (Stooq needs a free apikey
    via captcha) and drop it at  <repo>/data/raw/spx_daily.csv.

Range  : 1950-01-01 .. 2017-12-31   |   Split: TRAIN <= 2000-09 | TEST after.
Normalisation (z-score, +/-5 sigma clip) is deferred to 05_preprocess_ts.py.
Output : <repo>/data/sp500_logRV.npz
"""

from __future__ import annotations
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

START      = "1950-01-01"
END        = "2017-12-31"
TRAIN_END  = "2000-09"
DATA_DIR   = Path(__file__).resolve().parent      # <repo>/data (this script lives here)
RAW_DIR    = DATA_DIR / "raw"
OUT_PATH   = DATA_DIR / "sp500_logRV.npz"
CACHE_CSV  = RAW_DIR / "spx_daily.csv"
STOOQ_URL  = ("https://stooq.com/q/d/l/?s=^spx&i=d"
              f"&d1={START.replace('-', '')}&d2={END.replace('-', '')}")
EPS        = 1e-12


def _close_from_frame(df: pd.DataFrame) -> pd.Series:
    """Extract a clean daily Close series from any Stooq/Yahoo-style frame."""
    cols = {c.lower(): c for c in df.columns}
    if "date" not in cols or "close" not in cols:
        raise RuntimeError(f"need Date+Close columns, got {list(df.columns)}")
    s = df[[cols["date"], cols["close"]]].copy()
    s.columns = ["Date", "Close"]
    s["Date"] = pd.to_datetime(s["Date"])
    s = s.dropna().set_index("Date")["Close"].astype(float).sort_index()
    return s[(s.index >= START) & (s.index <= END)]


def _from_csv() -> pd.Series:
    return _close_from_frame(pd.read_csv(CACHE_CSV))


def _from_stooq() -> pd.Series:
    import requests
    r = requests.get(STOOQ_URL, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    if "<html" in r.text[:200].lower() or "Close" not in r.text[:200]:
        raise RuntimeError("Stooq returned a JS/anti-bot page, not CSV.")
    return _close_from_frame(pd.read_csv(io.StringIO(r.text)))


def _from_yfinance() -> pd.Series:
    import yfinance as yf
    df = yf.download("^GSPC", start=START, end=END, interval="1d",
                     auto_adjust=False, progress=False)
    if df.empty:
        raise RuntimeError("yfinance returned no data (rate-limited?).")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close.index = pd.to_datetime(close.index)
    return close.sort_index()


def _download_daily() -> pd.Series:
    # 1. committed CSV cache wins -- just read and return (never overwrite it)
    if CACHE_CSV.exists():
        print(f"[src] cached CSV  ({CACHE_CSV})")
        return _from_csv().dropna()

    # 2. live sources; cache the first success to CSV (no parquet dependency)
    for name, fn in (("Stooq", _from_stooq), ("yfinance", _from_yfinance)):
        try:
            s = fn().dropna()
            RAW_DIR.mkdir(parents=True, exist_ok=True)
            s.rename_axis("Date").to_frame("Close").to_csv(CACHE_CSV)
            print(f"[src] {name}  ({len(s)} daily rows) -> cached {CACHE_CSV.name}")
            return s
        except Exception as e:                       # noqa: BLE001
            print(f"[src] {name} failed: {e}")

    raise RuntimeError(
        f"All sources failed. Stooq/Yahoo are blocking automated requests.\n"
        f"  FIX: open https://stooq.com/q/d/?s=^spx&get_apikey in a browser,\n"
        f"  solve the captcha, download the CSV (the link includes &apikey=...),\n"
        f"  and save it as {CACHE_CSV}")


def _monthly_log_rv(close: pd.Series) -> pd.Series:
    log_ret = np.log(close / close.shift(1)).dropna()
    rv = log_ret.pow(2).groupby(log_ret.index.to_period("M")).sum()
    log_rv = np.log(rv + EPS)
    log_rv.index = log_rv.index.astype(str)
    return log_rv


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    close = _download_daily()
    log_rv = _monthly_log_rv(close)

    months = log_rv.index.to_numpy()
    values = log_rv.to_numpy(dtype=np.float64)
    train_idx = np.where(months <= TRAIN_END)[0]
    test_idx  = np.where(months > TRAIN_END)[0]

    np.savez(OUT_PATH, months=months, logRV=values,
             train_idx=train_idx, test_idx=test_idx)

    man = DATA_DIR / "manifest.json"
    data = json.loads(man.read_text()) if man.exists() else {}
    data["sp500_logRV.npz"] = {
        "sha256_16": _sha256(OUT_PATH), "n_months": int(len(values)),
        "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
        "source": "cache/Stooq/yfinance",
    }
    man.write_text(json.dumps(data, indent=2))

    print(f"[OK] sp500_logRV -> {OUT_PATH}")
    print(f"     months={len(values)}  train={len(train_idx)}  test={len(test_idx)}")
    print(f"     range {months[0]} .. {months[-1]}  "
          f"logRV[min/max]={values.min():.3f}/{values.max():.3f}")
    if len(values) < 700:
        print("     [WARN] fewer months than expected (~816) - verify date range.")


if __name__ == "__main__":
    main()
