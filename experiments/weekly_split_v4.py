#!/usr/bin/env python3
"""
experiments/weekly_split_v4.py -- the CANONICAL weekly train/test split (v4 track).

Every weekly model (HAR, ESN, GARCH, LSTM, and the QRC) MUST evaluate on the IDENTICAL set of target
weeks, or QLIKE comparisons are invalid. Empirically a 13-week boundary shift moved persistence by ~6%
and even flipped the ESN-vs-HAR ranking. This module defines ONE set of target weeks, accounting for the
LONGEST warmup any model needs (the reservoir washout dominates the HAR 13-week lag), so the wall is
strictly apples-to-apples.

CONVENTION: every model predicts RV[w] using ONLY information up to week w-1.
A week w is a valid TARGET iff:
  - rv[w] is finite and > 0,
  - the HAR lags at w-1 are finite (rv[w-1], rvq[w-1], rva[w-1]),
  - w-1 >= washout  (the reservoir/ESN state is warmed).

Returns (train_target_weeks, test_target_weeks) as index arrays into the weekly series.

CHANGELOG
  4.1.2  add shared upsert_wall_row() + WALL_COLS schema (one wall-writer for ESN/GARCH/LSTM).
  4.1.1  initial shared canonical split (washout-aware; predict-RV[w]-from-<=w-1 convention).
"""
import csv
from pathlib import Path

import numpy as np

__version__ = "4.1.2"
WASHOUT = 50          # reservoir/ESN warmup; dominates the 13-week HAR lag
HAR_LAG = 13          # longest HAR trailing window (quarter), for documentation

WALL_COLS = ["run_utc", "track", "model", "qlike", "qlike_ci95", "n_seeds", "vs_persistence_pct",
             "beats_persistence", "n_train", "n_test", "target", "citation"]


def canonical_split(npz_path, train_frac=0.735, washout=WASHOUT, target="rv_var"):
    z = np.load(npz_path, allow_pickle=True)
    rv = np.asarray(z[target], float)
    rvq = np.asarray(z["rvq"], float)
    rva = np.asarray(z["rva"], float)
    T = rv.size
    w = np.arange(1, T)                                   # candidate target weeks (need w-1)
    ok = ((w - 1 >= washout)
          & np.isfinite(rv[w]) & (rv[w] > 0)
          & np.isfinite(rv[w - 1]) & np.isfinite(rvq[w - 1]) & np.isfinite(rva[w - 1]))
    valid = w[ok]
    ntr = int(round(valid.size * train_frac))
    return valid[:ntr], valid[ntr:]


def upsert_wall_row(csv_p, row):
    """Append/replace a single model row in weekly_wall_v4.csv, preserving the others, sorted by QLIKE.
    Shared by ESN/GARCH/LSTM so every model writes the wall identically (the deterministic baselines
    script writes the file fresh; these models upsert into it)."""
    csv_p = Path(csv_p)
    existing = []
    if csv_p.exists():
        with open(csv_p, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("model") == row["model"]:
                    continue
                existing.append({c: r.get(c, "") for c in WALL_COLS})
    existing.append({c: row.get(c, "") for c in WALL_COLS})

    def _q(r):
        try:
            return float(r["qlike"])
        except Exception:                                # noqa: BLE001
            return 9.9
    existing.sort(key=_q)
    with open(csv_p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=WALL_COLS); w.writeheader()
        for r in existing:
            w.writerow(r)
