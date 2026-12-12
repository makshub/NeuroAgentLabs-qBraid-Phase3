#!/usr/bin/env python3
"""
experiments/harx_probe.py
=========================
DISCOVERY PROBE for the single highest-leverage hypothesis: does adding EXOGENOUS macro/financial
data (FRED + VIX) lift a linear HARX model over plain HAR on OUR data and OUR fixed split, and by
how much? Li et al. (PRR 8, 023028) reach 0.2198 largely BECAUSE of exogenous variables; their
RV-only reservoir only reaches ~8% over HAR. We are currently RV-only at ~4%. This probe answers,
cheaply and BEFORE any reservoir rebuild, whether the macro path is the unlock on our specific
dataset -- purely classically (linear ridge), so the number is a clean floor.

Decision rule:
  - HARX clearly beats HAR (e.g. toward ~0.29 or below) -> macro is the unlock; build the full
    HARX-input reservoir pipeline (Phase A of the plan).
  - HARX barely moves -> macro does not help on our split; do NOT invest the build, rethink.

LEAK-FREE: every macro feature at month t uses only the value known at t-1 (shift by one month),
identical to har_features' strictly-past convention. No look-ahead.

DATA: pulls FRED series via the keyless CSV endpoint (fred.stlouisfed.org/graph/fredgraph.csv?id=).
Needs network -> RUN ON THE REAL MACHINE (the sandbox cannot reach FRED). VIX comes from FRED too
(VIXCLS), so no extra dependency. Offline fallback: --csv-dir with pre-downloaded <ID>.csv files.

CANDIDATE SERIES (chosen for long history covering 1950-2017 where possible):
  INDPRO  Industrial Production (1919+)      -> log month-over-month growth   [Li uses IP growth]
  UNRATE  Unemployment rate (1948+)          -> monthly change
  BAA,AAA Moody's corporate yields (1919+)   -> credit spread BAA-AAA (level)
  GS10,TB3MS 10y & 3m Treasury (1953+/1934+) -> term spread GS10-TB3MS (level)
  VIXCLS  CBOE VIX (1990+; covers full test) -> log monthly mean  [partial history; key on test]

RUN (on the real machine, network needed)
  python experiments/harx_probe.py
  python experiments/harx_probe.py --csv-dir data/fred_csv      # offline, pre-downloaded CSVs

CHANGELOG
  1.1.1  initial: FRED/VIX pull (keyless CSV) + leak-free monthly alignment + per-macro incremental
         HARX lift vs HAR + all-macro HARX, full-test variance-QLIKE via robust_readout._cv_ridge_raw.
         Coverage report per series; train-standardized mean-imputation for partial-history series.
"""
from __future__ import annotations

__version__ = "1.1.1"

import argparse
import io
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "config"))
import qrc_config as qcfg                       # noqa: E402
import scaling_lib as S                         # noqa: E402
import robust_readout as RR                     # noqa: E402

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={id}"
# series_id -> (transform, label). transforms applied to the month-end-aligned raw level.
SERIES = {
    "INDPRO": ("dlog", "IndProd log-growth"),
    "UNRATE": ("diff", "Unemployment change"),
    "BAA":    ("raw",  "Baa yield"),
    "AAA":    ("raw",  "Aaa yield"),
    "GS10":   ("raw",  "10y Treasury"),
    "TB3MS":  ("raw",  "3m T-bill"),
    "VIXCLS": ("log",  "VIX (log)"),
}
# derived features built from the raw aligned levels (after transform): name -> callable on dict
DERIVED = {
    "credit_spread": lambda d: d["BAA"] - d["AAA"],          # Baa - Aaa
    "term_spread":   lambda d: d["GS10"] - d["TB3MS"],       # 10y - 3m
}
# the macro feature columns we actually test (post-derivation)
MACRO_COLS = ["INDPRO", "UNRATE", "credit_spread", "term_spread", "VIXCLS"]
MACRO_LABEL = {"INDPRO": "IndProd growth", "UNRATE": "Unemp change",
               "credit_spread": "Credit spread (Baa-Aaa)", "term_spread": "Term spread (10y-3m)",
               "VIXCLS": "VIX (log)"}


def _ts(): return time.strftime("%H:%M:%S")
def log(m="", i=0): print(f"[{_ts()}] {'  '*i}{m}", flush=True)
def xai(m, i=1): log(f"XAI> {m}", i)


def fetch_fred(series_id, csv_dir=None):
    """Return a pandas Series (DatetimeIndex -> float) for a FRED id. Offline if csv_dir given."""
    if csv_dir:
        p = Path(csv_dir) / f"{series_id}.csv"
        raw = p.read_text()
    else:
        with urllib.request.urlopen(FRED_URL.format(id=series_id), timeout=30) as r:
            raw = r.read().decode("utf-8")
    df = pd.read_csv(io.StringIO(raw))
    date_col = df.columns[0]                                  # observation_date or DATE
    val_col = df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col])
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")   # "." -> NaN
    return df.dropna(subset=[val_col]).set_index(date_col)[val_col]


def align_monthly(s, index, transform):
    """Resample to month-end, apply transform, align to `index` (month-end). Returns float array."""
    m = s.resample("ME").last() if hasattr(s.resample("ME"), "last") else s.resample("M").last()
    if transform == "dlog":
        m = np.log(m).diff()
    elif transform == "log":
        m = np.log(m)
    elif transform == "diff":
        m = m.diff()
    # else "raw"
    m = m.reindex(index)
    return m.to_numpy(dtype=float)


def main():
    ap = argparse.ArgumentParser(description="HARX discovery probe (does macro data lift HARX over HAR?).")
    ap.add_argument("--csv-dir", dest="csv_dir", default=None,
                    help="offline: directory with pre-downloaded <FRED_ID>.csv files")
    ap.add_argument("--start", default="1950-01-31", help="first month (RV series start)")
    ap.add_argument("--n-months", dest="n_months", type=int, default=816)
    a = ap.parse_args()

    log("=" * 84); log(f"HARX DISCOVERY PROBE  v{__version__}  (does exogenous macro lift HARX over HAR?)")
    log("=" * 84)
    xai("classical ridge only -- no reservoir. If linear HARX clearly beats HAR on our split, macro "
        "is the unlock and we build the HARX-input reservoir. If it barely moves, we learned that "
        "cheaply before any rebuild. Source=" + ("OFFLINE " + a.csv_dir if a.csv_dir else "FRED (network)"), 0)

    task = S.load_task()
    y, norm = task["y"], task["norm"]; nm, ns = norm
    T = len(y); wash = qcfg.WASHOUT
    valid = (np.arange(T) >= wash) & np.isfinite(y)
    trm = task["train"] & valid
    tem = task["test"] & valid
    index = pd.date_range(a.start, periods=a.n_months, freq="ME")
    if len(index) != T:
        log(f"  [WARN] reconstructed index len {len(index)} != task T {T}; alignment assumes "
            f"Jan-1950 monthly. Proceeding on first {min(len(index), T)} months.", 1)
    log(f"  task: T={T} train={int(trm.sum())} test={int(tem.sum())} HAR(locked)={task['har_qlike']:.4f} "
        f"persistence={task['baselines']['persistence']:.4f}", 1)
    log("-" * 84)

    # 1) fetch + align each raw series
    raw_aligned = {}
    for sid, (tf, lab) in SERIES.items():
        try:
            s = fetch_fred(sid, a.csv_dir)
            arr = align_monthly(s, index, tf)
            raw_aligned[sid] = arr
            cov = np.isfinite(arr).mean(); cov_test = np.isfinite(arr[tem[:len(arr)]]).mean() if len(arr) >= T else np.nan
            log(f"  fetched {sid:7s} ({lab}): coverage all={cov*100:4.0f}%  test={cov_test*100:4.0f}%", 1)
        except Exception as e:                                  # noqa: BLE001
            log(f"  [FAIL] {sid}: {type(e).__name__}: {e}", 1)
            log("  -> if this is a network block, re-run on the real machine, or use --csv-dir with "
                "manually downloaded fredgraph CSVs.", 1)
            return 1

    # 2) build derived + the macro feature matrix (T, n_macro), leak-free shift by 1 month
    feats = {}
    for sid in ("INDPRO", "UNRATE", "VIXCLS"):
        feats[sid] = raw_aligned[sid]
    for name, fn in DERIVED.items():
        feats[name] = fn(raw_aligned)
    M_raw = np.column_stack([feats[c] for c in MACRO_COLS])     # (T, n_macro), aligned to month t
    M = np.full_like(M_raw, np.nan)
    M[1:] = M_raw[:-1]                                          # SHIFT: feature at t = value known at t-1

    # 3) standardize on train, impute missing with train mean (=0 after standardize); report imputation
    Mtr = M[trm]
    mu = np.nanmean(Mtr, axis=0); sd = np.nanstd(Mtr, axis=0); sd[~np.isfinite(sd) | (sd < 1e-12)] = 1.0
    Mz = (M - mu) / sd
    imputed = ~np.isfinite(Mz)
    Mz[imputed] = 0.0
    log("-" * 84)
    for i, c in enumerate(MACRO_COLS):
        imp_tr = imputed[trm, i].mean(); imp_te = imputed[tem, i].mean()
        log(f"  macro col {MACRO_LABEL[c]:28s}: imputed train={imp_tr*100:4.0f}%  test={imp_te*100:4.0f}%", 1)

    # 4) readout helper (reuse the four-column CV ridge so numbers match the matrix)
    har = RR.har_features(y, lags=(1, 3, 12))
    alphas = qcfg.RIDGE_ALPHAS
    def Q(pred_te):
        return RR.qlike(np.exp(y[tem] * ns + nm), np.exp(np.clip(pred_te * ns + nm, -30, 30)))
    def fit_qlike(pool):
        _, pte, info = RR._cv_ridge_raw(pool, y, trm, tem, alphas, [None], n_folds=5)
        return Q(pte), info

    log("-" * 84)
    q_har, _ = fit_qlike(har)
    log(f"  HAR-alone (3 horizons)              QLIKE = {q_har:.4f}   (locked HAR={task['har_qlike']:.4f})", 1)
    log("  incremental lift, HAR + one macro at a time (negative delta = macro helps):", 1)
    rows = []
    for i, c in enumerate(MACRO_COLS):
        q, _ = fit_qlike(np.column_stack([har, Mz[:, i]]))
        d = q - q_har
        rows.append((c, q, d))
        log(f"      + {MACRO_LABEL[c]:28s} QLIKE = {q:.4f}   delta = {d:+.4f}"
            + ("  <-- helps" if d < -1e-4 else ""), 1)
    q_all, _ = fit_qlike(np.column_stack([har, Mz]))
    log(f"  HARX-all (HAR + all macros)         QLIKE = {q_all:.4f}   delta = {q_all - q_har:+.4f}", 1)

    # 5) verdict
    log("-" * 84)
    best_single = min(rows, key=lambda r: r[1])
    over_har_all = (task["har_qlike"] - q_all) / task["har_qlike"] * 100
    log("VERDICT:", 0)
    log(f"  HAR-alone={q_har:.4f}  best single macro={best_single[0]} ({best_single[1]:.4f})  "
        f"HARX-all={q_all:.4f}", 1)
    if q_all < q_har - 0.01:
        log(f"  MACRO HELPS: HARX-all is {q_har - q_all:.4f} below HAR-alone ({over_har_all:+.1f}% vs locked HAR). "
            f"-> the macro path is the unlock; build the HARX-input reservoir pipeline.", 1)
        xai("a purely-classical HARX already moves the floor. Feeding these same macro features through "
            "the qudit reservoir (Phase B) is then the route toward Li's 0.2198 and beyond. Next step: "
            "wire macro inputs into the four-column matrix (Col1 becomes HARX-alone).", 1)
    elif q_all < q_har - 0.002:
        log(f"  MACRO HELPS MILDLY: {q_har - q_all:.4f} below HAR. Worth building, but expect modest gains "
            f"on this split; prioritize the strongest single macro ({best_single[0]}).", 1)
    else:
        log("  MACRO DOES NOT HELP on this split (HARX ~ HAR). Do NOT invest the full rebuild on macro "
            "alone; revisit protocol (rolling window) and feature selection instead.", 1)
        xai("this would be a surprising-but-important negative: on our fixed split, the FRED macros do "
            "not add linear predictive value. Li's gain may then be mostly protocol (rolling) + VIX on "
            "their period. Re-test with rolling window before concluding.", 1)
    log("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
