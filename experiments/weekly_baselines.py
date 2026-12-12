#!/usr/bin/env python3
"""
experiments/weekly_baselines.py -- THE WEEKLY WALL (v4 track, S2).

Establishes the self-contained weekly baseline wall the weekly QRC must beat. Uses the SAME variance-
QLIKE as the locked monthly track (robust_readout.qlike) so the two tracks are measured identically;
only the absolute numbers differ by horizon (weekly RV is noisier -> its own scale, NOT comparable to
monthly 0.176 / Li 0.2198). A new file (the locked monthly baseline scripts live elsewhere and are NOT
touched). Leak-free: every predictor for week t uses only weeks <= t-1.

THIS STAGE (deterministic core): train-mean, persistence, HAR-weekly (the BENCHMARK; Corsi lags at
1 / 4 / 13 weeks = week / month / quarter). ESN (advantage bar), GARCH, LSTM are added next.

RUN:
  python experiments/weekly_baselines.py --npz data/processed/sp500_clean_v4.npz

CHANGELOG
  1.1.1  deterministic weekly wall: train-mean, persistence, HAR-weekly(1/4/13wk); variance-QLIKE
         via robust_readout.qlike; fixed chronological 73.5/26.5 split; XAI companion.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "config"))

from robust_readout import qlike            # SAME variance-QLIKE as the monthly track
try:
    from xai_report import write_xai
except Exception:                            # noqa: BLE001
    write_xai = None

__version__ = "1.1.1"


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}] {'  ' * indent}{msg}", flush=True)


def _ols_fit(X, y):
    """Plain least squares with a tiny ridge for numerical safety (HAR is well-conditioned)."""
    return np.linalg.solve(X.T @ X + 1e-10 * np.eye(X.shape[1]), X.T @ y)


def main():
    ap = argparse.ArgumentParser(description="Weekly baseline wall on the v4 weekly-RV track.")
    ap.add_argument("--npz", default="data/processed/sp500_clean_v4.npz")
    ap.add_argument("--train-frac", dest="train_frac", type=float, default=0.735)
    ap.add_argument("--target", default="rv_var", help="forecast target (variance; QLIKE is on variance)")
    a = ap.parse_args()

    log("=" * 84); log(f"WEEKLY BASELINE WALL  v{__version__}  (v4 track, deterministic core)"); log("=" * 84)
    z = np.load(a.npz, allow_pickle=True)
    rv = np.asarray(z[a.target], float)              # weekly realized VARIANCE (the target)
    rvq = np.asarray(z["rvq"], float)                # trailing 4-week mean (HAR 'month' lag), ENDING at t
    rva = np.asarray(z["rva"], float)                # trailing 13-week mean (HAR 'quarter' lag), ENDING at t
    T = rv.size
    log(f"loaded {a.npz}", 1)
    log(f"target='{a.target}'  weeks={T}  (weekly realized VARIANCE; QLIKE measured on variance)", 1)

    # ---- leak-free lagged predictors: to forecast week t use only info ending at t-1 ----
    # X[t] = [1, RV_{t-1}, RVq_{t-1}, RVa_{t-1}]   (week / month / quarter HAR lags)
    rv_l1 = np.full(T, np.nan); rv_l1[1:] = rv[:-1]
    rvq_l1 = np.full(T, np.nan); rvq_l1[1:] = rvq[:-1]
    rva_l1 = np.full(T, np.nan); rva_l1[1:] = rva[:-1]
    rows_ok = np.isfinite(rv) & np.isfinite(rv_l1) & np.isfinite(rvq_l1) & np.isfinite(rva_l1) & (rv > 0)
    idx = np.where(rows_ok)[0]
    log(f"usable weeks after warmup (13-wk lag): {idx.size}  (dropped {T - idx.size} warmup/NaN rows)", 1)

    # ---- fixed chronological split on the usable rows ----
    n = idx.size; ntr = int(round(n * a.train_frac))
    tr, te = idx[:ntr], idx[ntr:]
    log(f"split (chronological {a.train_frac:.3f}): train={tr.size} weeks / test={te.size} weeks", 1)
    log("XAI> a baseline that cannot beat PERSISTENCE on the test set is broken, not a result.", 1)

    y_tr, y_te = rv[tr], rv[te]
    results = {}

    # ---- 1) train-mean (trivial floor: predict the training-mean variance every week) ----
    h = float(np.mean(y_tr))
    results["train_mean"] = qlike(y_te, np.full(te.size, h))

    # ---- 2) persistence (h_t = last week's RV) -- the sanity bar ----
    results["persistence"] = qlike(y_te, rv_l1[te])

    # ---- 3) HAR-weekly (Corsi lags 1/4/13 wk) -- THE BENCHMARK ----
    Xtr = np.column_stack([np.ones(tr.size), rv_l1[tr], rvq_l1[tr], rva_l1[tr]])
    Xte = np.column_stack([np.ones(te.size), rv_l1[te], rvq_l1[te], rva_l1[te]])
    beta = _ols_fit(Xtr, y_tr)
    h_har = np.clip(Xte @ beta, 1e-12, None)         # forecast variance, floored positive
    results["HAR_weekly"] = qlike(y_te, h_har)
    log(f"HAR-weekly coefficients [const, RV_w, RV_m(4wk), RV_q(13wk)] = "
        f"[{beta[0]:.2e}, {beta[1]:.3f}, {beta[2]:.3f}, {beta[3]:.3f}]", 1)

    # ---- report ----
    log("-" * 84); log("WEEKLY WALL (variance-QLIKE, lower = better):")
    pers = results["persistence"]
    order = sorted(results.items(), key=lambda kv: kv[1])
    for name, q in order:
        vs = "" if name == "persistence" else f"  vs persistence {(q/pers-1)*100:+.1f}%"
        tag = "  <- BENCHMARK" if name == "HAR_weekly" else ("  <- sanity bar" if name == "persistence" else "")
        log(f"  {name:14s} QLIKE {q:.4f}{vs}{tag}", 1)
    har_ok = results["HAR_weekly"] < pers
    log("-" * 84)
    log(f"SANITY: HAR-weekly beats persistence? {'YES' if har_ok else 'NO -- INVESTIGATE'}  "
        f"(HAR {results['HAR_weekly']:.4f} vs persistence {pers:.4f})", 1)
    log("XAI> HAR-weekly is the weekly BENCHMARK the QRC must beat (the weekly analogue of monthly "
        "HAR 0.3209). The weekly QRC's job: beat this HAR number in ITS OWN units.", 1)
    log("XAI> NEXT: add ESN (the quantum-advantage bar), then GARCH + LSTM for completeness.", 1)

    # ---- XAI companion ----
    if write_xai is not None:
        try:
            tbl = "\n".join(f"  {k:14s} QLIKE {v:.4f}" for k, v in order)
            write_xai(
                __file__, "Weekly baseline wall (v4 track)",
                "Establish the weekly benchmark (HAR-weekly) + trivial baselines the weekly QRC must beat.",
                inputs=f"{a.npz}: weekly rv_var, rvq(4wk), rva(13wk); {idx.size} usable weeks.",
                method="Leak-free lagged HAR lags (1/4/13 wk); fixed chronological 73.5/26.5 split; "
                       "variance-QLIKE (robust_readout.qlike), identical loss to the monthly track.",
                outputs="QLIKE for train-mean, persistence, HAR-weekly.",
                results_table=tbl,
                interpretation=f"HAR-weekly QLIKE {results['HAR_weekly']:.4f} is the weekly BENCHMARK "
                               f"(beats persistence {pers:.4f} by {(1-results['HAR_weekly']/pers)*100:.1f}%). "
                               "Weekly QLIKE has its OWN scale -- NOT comparable to monthly 0.176 / Li 0.2198; "
                               "the transferable claim is QRC vs HAR-weekly, in weekly units.",
                caveats="Weekly RV uses ~5 daily terms (noisier than monthly's ~22). ESN/GARCH/LSTM still "
                        "to be added. A baseline below persistence would be a bug.",
            )
            log(f"wrote {Path(__file__).stem}_xai.txt", 1)
        except Exception as e:                       # noqa: BLE001
            log(f"[xai skipped] {type(e).__name__}: {e}", 1)
    log("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
