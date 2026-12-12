#!/usr/bin/env python3
"""
experiments/iqm_emerald_pilot_reanalysis.py
==========================================
FREE re-analysis of the already-collected Emerald forecast pilot data (Q34, Q50) -- no new
hardware spend. The first pilot run used a single Ridge alpha borrowed from qrc_config, tuned
for the normal regime (thousands of weeks, ~8 baseline features). At n=10 samples with
595-1275 correlator features, that's a wildly underdetermined regression -- this script checks
whether that (not the hardware) explains the weak result, via:
  1. An alpha SWEEP (LOOCV across a wide range) -- if a stronger alpha recovers performance,
     the features likely carry usable signal the first pass's regularization was hiding.
  2. A feature-set ABLATION: baseline-only (control) vs baseline+Z-only (single-qubit means,
     the part of the correlator diagnostic that showed real signal above shot noise) vs
     baseline+full-correlators (Z + ZZ, what the original pilot used).

Reuses the SAME weekly_qrc_daily_v4.prepare_state (real data, real baseline features, real
canonical split) and the SAME loocv_ridge_qlike logic as the original pilot -- only the alpha
grid and feature-subset choice are new.

version: 1.0.0
CHANGELOG
  1.0.0  (2026-07-13) initial: alpha sweep + feature-set ablation over the already-collected
         Q34/Q50 pilot .npz files, no new hardware calls.

RUN (after both emerald_pilot_Q34_result_*.npz and emerald_pilot_Q50_result_*.npz exist):
  python experiments/iqm_emerald_pilot_reanalysis.py
"""
from __future__ import annotations
import sys
import glob
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in ("config", "reservoir", "experiments"):
    sys.path.insert(0, str(ROOT / p))

import weekly_qrc_daily_v4 as WK        # noqa: E402  reuse prepare_state EXACTLY
from robust_readout import qlike        # noqa: E402  SAME QLIKE loss as every wall

__version__ = "1.0.0"

ALPHA_GRID = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 1e4, 1e5, 1e6, 1e8]


class _A:
    npz = "data/processed/sp500_clean_v4.npz"
    train_frac = 0.735
    washout = 50
    target = "rv_var"
    wall_csv = str(HERE / "weekly_wall_v4.csv")


def loocv_ridge_qlike(X, y, alpha):
    """FIX (found via stress-test before this reached real analysis): the intercept must NOT be
    penalized -- penalizing it too pushes predictions toward 0 as alpha grows, and QLIKE diverges
    to infinity (y/yhat blows up) instead of stabilizing at the intercept-only model. P zeroes the
    first diagonal entry (the intercept's own penalty) so only the real coefficients are shrunk."""
    n = X.shape[0]
    preds = np.zeros(n)
    for i in range(n):
        mask = np.ones(n, bool); mask[i] = False
        Xtr, ytr = X[mask], y[mask]
        Xte = X[i:i+1]
        Xtr1 = np.column_stack([np.ones(mask.sum()), Xtr])
        P = np.eye(Xtr1.shape[1]); P[0, 0] = 0.0
        beta = np.linalg.solve(Xtr1.T @ Xtr1 + alpha * P, Xtr1.T @ ytr)
        Xte1 = np.column_stack([np.ones(1), Xte])
        preds[i] = float(np.clip((Xte1 @ beta).item(), 1e-12, None))
    return qlike(y, preds), preds


def find_latest(pattern):
    matches = sorted(glob.glob(str(HERE / pattern)))
    if not matches:
        raise FileNotFoundError(f"no file matching {pattern} in {HERE} -- run the pilot first")
    return matches[-1]


def main():
    print("=" * 92)
    print(f"IQM EMERALD PILOT RE-ANALYSIS  v{__version__}  (free, no new hardware calls)")
    print("=" * 92)

    args = _A()
    state = WK.prepare_state(args)

    for Qsize in (34, 50):
        path = find_latest(f"emerald_pilot_Q{Qsize}_result_*.npz")
        d = np.load(path, allow_pickle=True)
        weeks = d["weeks"]; F_real = d["F_real"]; y_true = d["y_true"]
        har_q = float(d["har_qlike"]); pers_q = float(d["pers_qlike"])
        n = weeks.shape[0]

        Z_pilot = state["Z"][weeks][:, state["sel"]]
        n_z = Qsize   # single-qubit features are the first Qsize columns of F_real
        Z_only_hw = F_real[:, :n_z]           # single-qubit <Z_i> only (real signal, per diagnostic)
        full_hw = F_real                      # Z + ZZ (what the original pilot used)

        def pca_reduce(M, k):
            """Simple PCA via SVD, no sklearn dependency. Centers columns, keeps top-k components."""
            k = min(k, M.shape[0] - 1, M.shape[1])   # can't exceed n-1 or n_features
            Mc = M - M.mean(axis=0, keepdims=True)
            U, S, Vt = np.linalg.svd(Mc, full_matrices=False)
            return U[:, :k] * S[:k]

        variants = {
            "baseline only (control, no quantum features)": Z_pilot,
            "baseline + single-qubit Z only": np.column_stack([Z_pilot, Z_only_hw]),
            "baseline + full correlators (Z+ZZ, raw)": np.column_stack([Z_pilot, full_hw]),
            "baseline + full correlators (PCA-5)": np.column_stack([Z_pilot, pca_reduce(full_hw, 5)]),
            "baseline + full correlators (PCA-10)": np.column_stack([Z_pilot, pca_reduce(full_hw, 10)]),
        }

        print("-" * 92)
        print(f"Q={Qsize}  (n={n} real weeks)   HAR={har_q:.4f}  persistence={pers_q:.4f}  (same weeks)")
        for label, X in variants.items():
            best_alpha, best_q = None, np.inf
            rows = []
            for alpha in ALPHA_GRID:
                try:
                    q, _ = loocv_ridge_qlike(X, y_true, alpha)
                except np.linalg.LinAlgError:
                    continue
                rows.append((alpha, q))
                if q < best_q:
                    best_q, best_alpha = q, alpha
            print(f"  [{label}]")
            print(f"    best: alpha={best_alpha:g}  QLIKE={best_q:.4f}  "
                  f"{'(beats HAR)' if best_q < har_q else ('(beats persistence)' if best_q < pers_q else '(beats neither)')}")
    print("=" * 92)
    print("Interpretation: compare 'baseline + Z only' vs 'baseline + full correlators' at their own best "
          "alpha. If Z-only clearly beats full-correlators, the pairwise ZZ features (already shown near "
          "the shot-noise floor) are actively hurting, not just uninformative. If NEITHER variant beats "
          "HAR even at its best alpha, that's a more genuine signal-quality finding, not a regularization "
          "artifact -- worth knowing before any further real spend.")


if __name__ == "__main__":
    main()
