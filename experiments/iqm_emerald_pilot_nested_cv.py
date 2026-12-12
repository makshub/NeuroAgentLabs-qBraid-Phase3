#!/usr/bin/env python3
"""
experiments/iqm_emerald_pilot_nested_cv.py
==========================================
RIGOROUS follow-up to iqm_emerald_pilot_reanalysis.py's exploratory grid search. That script
picked the best of 65 (alpha, feature-variant) combinations using the SAME 30 weeks it then
scored on -- hyperparameter-selection leakage. The reported 0.3929 (PCA-5, beats HAR by 19.6%)
could be real signal or could be the one combination that happened to fit this specific sample.

THIS SCRIPT: proper nested leave-one-out. For each held-out week, select (variant, alpha) using
ONLY the other 29 weeks (an inner LOO on the training fold), then score the held-out week with
that selection. PCA is refit on the training fold only each time -- not fit on all 30 at once --
removing leakage through the PCA basis too. If the PCA-5 advantage survives this, it's real; if
it collapses toward baseline-only, the exploratory number was mostly search luck.

Reuses the SAME saved emerald_pilot_Q50_result_*.npz (no new hardware calls) and the SAME
loocv_ridge_qlike logic (intercept-not-penalized fix already applied).

version: 1.1.0
CHANGELOG
  1.1.0  (2026-07-14) FIX: removed a stale hardcoded comparison against "0.3929" (the n=30
         exploratory-leaky number) that printed a misleading "holds up"/"does NOT hold up" line
         regardless of sample size -- found when it printed a confusing message on the n=50 run.
         ADD: 95% bootstrap CI on the nested QLIKE, resampling the n outer-fold per-sample losses
         with replacement (B=2000), mirroring f_bootstrap.py's own established method (Efron &
         Tibshirani 1993) rather than inventing a new uncertainty-quantification approach.
  1.0.0  (2026-07-13) initial: nested LOOCV (inner variant+alpha selection on training-fold-only,
         PCA refit per-fold) to validate the exploratory reanalysis's PCA-5 result without
         hyperparameter-selection leakage.

RUN (after the 30-week Q50 pilot has completed):
  python experiments/iqm_emerald_pilot_nested_cv.py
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

import weekly_qrc_daily_v4 as WK        # noqa: E402
from robust_readout import qlike        # noqa: E402

__version__ = "1.1.0"

ALPHA_GRID = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 1e4, 1e5]
PCA_KS = [3, 5, 8, 10]


class _A:
    npz = "data/processed/sp500_clean_v4.npz"
    train_frac = 0.735
    washout = 50
    target = "rv_var"
    wall_csv = str(HERE / "weekly_wall_v4.csv")


def ridge_fit_predict(Xtr, ytr, Xte, alpha):
    Xtr1 = np.column_stack([np.ones(Xtr.shape[0]), Xtr])
    P = np.eye(Xtr1.shape[1]); P[0, 0] = 0.0
    beta = np.linalg.solve(Xtr1.T @ Xtr1 + alpha * P, Xtr1.T @ ytr)
    Xte1 = np.column_stack([np.ones(Xte.shape[0]), Xte])
    return np.clip(Xte1 @ beta, 1e-12, None)


def inner_loo_qlike(X, y, alpha):
    """Plain LOOCV, used ONLY inside the training fold for hyperparameter selection."""
    n = X.shape[0]
    preds = np.zeros(n)
    for i in range(n):
        mask = np.ones(n, bool); mask[i] = False
        preds[i] = ridge_fit_predict(X[mask], y[mask], X[i:i+1], alpha)[0]
    return qlike(y, preds)


def pca_fit(M, k):
    k = min(k, M.shape[0] - 1, M.shape[1])
    mean = M.mean(axis=0, keepdims=True)
    U, S, Vt = np.linalg.svd(M - mean, full_matrices=False)
    return mean, Vt[:k]


def pca_transform(M, mean, components):
    return (M - mean) @ components.T


def build_variant_trainfold(Z_tr, F_tr, name, k=None):
    if name == "baseline_only":
        return Z_tr
    if name == "Z_only":
        return np.column_stack([Z_tr, F_tr])   # F_tr here is already the Z-only slice, caller passes correctly
    if name == "full_raw":
        return np.column_stack([Z_tr, F_tr])
    if name == "pca":
        mean, comps = pca_fit(F_tr, k)
        return np.column_stack([Z_tr, pca_transform(F_tr, mean, comps)]), mean, comps
    raise ValueError(name)


def main():
    print("=" * 92)
    print(f"IQM EMERALD NESTED CV  v{__version__}  (free, no new hardware calls; fixes selection leakage)")
    print("=" * 92)

    args = _A()
    state = WK.prepare_state(args)

    matches = sorted(glob.glob(str(HERE / "emerald_pilot_Q50_result_*.npz")))
    if not matches:
        raise FileNotFoundError("no emerald_pilot_Q50_result_*.npz found")
    d = np.load(matches[-1], allow_pickle=True)
    weeks = d["weeks"]; F_real = d["F_real"]; y_true = d["y_true"]
    har_q = float(d["har_qlike"]); pers_q = float(d["pers_qlike"])
    n = weeks.shape[0]
    Qsize = 50
    Z_pilot = state["Z"][weeks][:, state["sel"]]
    Z_only_hw = F_real[:, :Qsize]

    print(f"n={n} weeks, HAR={har_q:.4f}, persistence={pers_q:.4f} (same weeks, for reference)")
    print(f"outer loop: {n} held-out weeks; inner loop: LOO on the remaining {n-1} weeks, "
          f"searching {len(ALPHA_GRID)} alphas x 4 variant types (+{len(PCA_KS)} PCA-k choices)")
    print("this will take a little while (thousands of small ridge solves) -- local CPU only, no network.")

    outer_preds = np.zeros(n)
    chosen_log = []

    for i in range(n):
        mask = np.ones(n, bool); mask[i] = False
        Z_tr, Z_te = Z_pilot[mask], Z_pilot[i:i+1]
        F_tr, F_te = F_real[mask], F_real[i:i+1]
        Zo_tr, Zo_te = Z_only_hw[mask], Z_only_hw[i:i+1]
        y_tr = y_true[mask]

        candidates = []   # (label, alpha, Xtr, build_Xte_fn)
        for alpha in ALPHA_GRID:
            candidates.append(("baseline_only", alpha, Z_tr, lambda: Z_te))
            candidates.append(("Z_only", alpha, np.column_stack([Z_tr, Zo_tr]),
                              lambda Zo_te=Zo_te, Z_te=Z_te: np.column_stack([Z_te, Zo_te])))
            candidates.append(("full_raw", alpha, np.column_stack([Z_tr, F_tr]),
                              lambda F_te=F_te, Z_te=Z_te: np.column_stack([Z_te, F_te])))
            for k in PCA_KS:
                mean, comps = pca_fit(F_tr, k)
                Xtr_pca = np.column_stack([Z_tr, pca_transform(F_tr, mean, comps)])
                Xte_pca = np.column_stack([Z_te, pca_transform(F_te, mean, comps)])
                candidates.append((f"pca_{k}", alpha, Xtr_pca, lambda Xte_pca=Xte_pca: Xte_pca))

        # inner selection: LOO over the (n-1) training weeks only, for each candidate's OWN Xtr
        best_label, best_alpha, best_inner_q, best_Xte_fn = None, None, np.inf, None
        for label, alpha, Xtr_cand, Xte_fn in candidates:
            q_inner = inner_loo_qlike(Xtr_cand, y_tr, alpha)
            if q_inner < best_inner_q:
                best_inner_q, best_label, best_alpha, best_Xte_fn = q_inner, label, alpha, Xte_fn
                best_Xtr_cand = Xtr_cand

        Xte_final = best_Xte_fn()
        outer_preds[i] = ridge_fit_predict(best_Xtr_cand, y_tr, Xte_final, best_alpha)[0]
        chosen_log.append((int(weeks[i]), best_label, best_alpha))
        print(f"  [{i+1}/{n}] held-out week {int(weeks[i])}: inner-selected {best_label} alpha={best_alpha:g}")

    nested_qlike = qlike(y_true, outer_preds)
    print("=" * 92)
    print(f"NESTED (leakage-free) RESULT: QLIKE = {nested_qlike:.4f}")
    print(f"  vs HAR {har_q:.4f}: {(nested_qlike/har_q-1)*100:+.1f}%   "
          f"vs persistence {pers_q:.4f}: {(nested_qlike/pers_q-1)*100:+.1f}%")
    from collections import Counter
    label_counts = Counter(c[1] for c in chosen_log)
    print(f"  variant selected most often across the {n} outer folds: {label_counts.most_common(3)}")

    # Bootstrap CI, mirroring f_bootstrap.py's own established method (Efron & Tibshirani 1993):
    # QLIKE is a mean of per-sample losses r - log(r) - 1, so resample those losses with replacement
    # rather than re-running the whole nested procedure B times (which would be very slow here).
    losses = outer_preds_ratio = y_true / outer_preds
    per_sample_loss = losses - np.log(losses) - 1.0
    B = 2000
    rng = np.random.default_rng(42)
    boot = np.array([per_sample_loss[rng.integers(0, n, n)].mean() for _ in range(B)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    print(f"  95% bootstrap CI (B={B}, resampling the {n} outer-fold losses): [{lo:.4f}, {hi:.4f}]")
    print(f"  entire interval beats HAR ({har_q:.4f}): {hi < har_q}   "
          f"entire interval beats persistence ({pers_q:.4f}): {hi < pers_q}")
    print("=" * 92)


if __name__ == "__main__":
    main()
