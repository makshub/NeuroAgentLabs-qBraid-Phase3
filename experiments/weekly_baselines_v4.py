#!/usr/bin/env python3
"""
experiments/weekly_baselines_v4.py -- THE WEEKLY WALL (v4 weekly-RV track, S2).

Establishes the self-contained weekly baseline wall the weekly QRC must beat, using the SAME variance-
QLIKE as the locked monthly track (robust_readout.qlike) so the two tracks are measured identically;
only the absolute numbers differ by horizon (weekly RV is noisier -> its own scale, NOT comparable to
monthly 0.176 / Li 0.2198). A new file (the locked monthly baseline scripts are NOT touched).
Leak-free: every predictor for week t uses only weeks <= t-1.

THIS STAGE (deterministic core): train-mean, persistence, HAR-weekly (the BENCHMARK). ESN (advantage
bar), GARCH, LSTM are added next.

OUTPUTS (paths printed at the end):
  experiments/weekly_wall_v4.csv   machine-readable wall (one row per model, with citation)
  experiments/weekly_wall_v4.txt   human-readable wall + methodology summary
  experiments/weekly_baselines_v4_xai.txt   the blood-test-style XAI companion

RUN:
  python experiments/weekly_baselines_v4.py --npz data/processed/sp500_clean_v4.npz

CHANGELOG
  4.1.3  use the shared weekly_split_v4.canonical_split so HAR/persistence/train-mean evaluate
         on the SAME test weeks as ESN/GARCH/LSTM/QRC (washout-aware) -- fixes an invalid cross-window
         comparison (persistence differed ~6% between scripts).
  4.1.2  extend weekly_wall_v4.csv schema with qlike_ci95 + n_seeds columns (so the 8-seed
         ESN/LSTM rows fit the same wall file; deterministic rows get ci95='' n_seeds=1).
  4.1.1  rename to _v4 + adopt v4 versioning (4.x.x); add weekly_wall_v4.csv/.txt results output and
         an embedded BASELINE METHODOLOGY + CITATIONS block (Corsi 2009 HAR; Patton 2011 QLIKE).
         (logic identical to weekly_baselines.py v1.1.1.)
"""
import argparse
import csv
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "config"))

from robust_readout import qlike            # SAME variance-QLIKE as the monthly track
try:
    from xai_report import write_xai
except Exception:                            # noqa: BLE001
    write_xai = None

__version__ = "4.1.3"

# --- single source of truth: how each baseline is established + its citation -------------------------
METHOD = {
    "train_mean": ("Unconditional training-set mean variance, predicted every week (a constant). The "
                   "trivial floor.", "no specific reference (naive constant forecast)"),
    "persistence": ("Random-walk forecast h_t = RV_{t-1} (last week's realized variance). The minimum "
                    "bar any real forecaster must beat.",
                    "naive random-walk benchmark (cf. Andersen, Bollerslev, Diebold & Labys 2003)"),
    "HAR_weekly": ("Heterogeneous AutoRegressive model of realized volatility (Corsi 2009): RV regressed "
                   "on a cascade of trailing-average RV at short/medium/long horizons. Corsi's original "
                   "uses a DAILY base with daily/weekly/monthly (1/5/22-day) averages; we shift the same "
                   "cascade up one frequency to a WEEKLY base with week/month/quarter (1/4/13-week) "
                   "trailing averages. Fit by OLS on the training weeks; forecast variance floored "
                   "positive. THE standard RV-forecasting benchmark and the benchmark in Li et al. (2026).",
                   "Corsi, F. (2009), A Simple Approximate Long-Memory Model of Realized Volatility, "
                   "Journal of Financial Econometrics 7(2), 174-196"),
}
QLIKE_CITE = ("Patton, A. J. (2011), Volatility forecast comparison using imperfect volatility proxies, "
              "Journal of Econometrics 160(1), 246-256  [QLIKE is robust to RV being a noisy proxy for "
              "the latent variance]")


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}] {'  ' * indent}{msg}", flush=True)


def _ols_fit(X, y):
    return np.linalg.solve(X.T @ X + 1e-10 * np.eye(X.shape[1]), X.T @ y)


def main():
    ap = argparse.ArgumentParser(description="Weekly baseline wall on the v4 weekly-RV track.")
    ap.add_argument("--npz", default="data/processed/sp500_clean_v4.npz")
    ap.add_argument("--train-frac", dest="train_frac", type=float, default=0.735)
    ap.add_argument("--target", default="rv_var")
    ap.add_argument("--out-dir", dest="out_dir", default=str(Path(__file__).resolve().parent),
                    help="where weekly_wall_v4.csv/.txt are written")
    a = ap.parse_args()

    log("=" * 84); log(f"WEEKLY BASELINE WALL  v{__version__}  (v4 track, deterministic core)"); log("=" * 84)
    z = np.load(a.npz, allow_pickle=True)
    rv = np.asarray(z[a.target], float); rvq = np.asarray(z["rvq"], float); rva = np.asarray(z["rva"], float)
    T = rv.size
    log(f"loaded {a.npz}", 1)
    log(f"target='{a.target}'  weeks={T}  (weekly realized VARIANCE; QLIKE measured on variance)", 1)

    from weekly_split_v4 import canonical_split, WASHOUT
    tr, te = canonical_split(a.npz, a.train_frac, target=a.target)
    log(f"CANONICAL split (shared by ALL weekly models; washout={WASHOUT}): "
        f"train={tr.size} / test={te.size} target weeks", 1)
    log("XAI> every model predicts RV[w] from info up to week w-1, on the SAME test weeks -- so QLIKE "
        "is strictly comparable across HAR/ESN/GARCH/LSTM/QRC.", 1)
    log("XAI> a baseline that cannot beat PERSISTENCE on the test set is broken, not a result.", 1)

    y_tr, y_te = rv[tr], rv[te]
    res = {}
    res["train_mean"] = qlike(y_te, np.full(te.size, float(np.mean(y_tr))))
    res["persistence"] = qlike(y_te, rv[te - 1])
    def _Xrows(ws):
        return np.column_stack([np.ones(ws.size), rv[ws - 1], rvq[ws - 1], rva[ws - 1]])
    Xtr, Xte = _Xrows(tr), _Xrows(te)
    beta = _ols_fit(Xtr, y_tr)
    res["HAR_weekly"] = qlike(y_te, np.clip(Xte @ beta, 1e-12, None))
    log(f"HAR-weekly OLS coefficients [const, RV_w, RV_m(4wk), RV_q(13wk)] = "
        f"[{beta[0]:.2e}, {beta[1]:.3f}, {beta[2]:.3f}, {beta[3]:.3f}]", 1)

    pers = res["persistence"]; order = sorted(res.items(), key=lambda kv: kv[1])
    log("-" * 84); log("WEEKLY WALL (variance-QLIKE, lower = better):")
    for name, q in order:
        vs = "" if name == "persistence" else f"  vs persistence {(q/pers-1)*100:+.1f}%"
        tag = "  <- BENCHMARK" if name == "HAR_weekly" else ("  <- sanity bar" if name == "persistence" else "")
        log(f"  {name:14s} QLIKE {q:.4f}{vs}{tag}", 1)
    log("-" * 84)
    log(f"SANITY: HAR-weekly beats persistence? {'YES' if res['HAR_weekly'] < pers else 'NO -- INVESTIGATE'}", 1)

    # ---- methodology + citations to console (so the run is self-documenting) ----
    log("-" * 84); log("BASELINE METHODOLOGY + CITATIONS:")
    for name, _ in order:
        desc, cite = METHOD[name]
        log(f"  [{name}] {desc}", 1)
        log(f"      CITE: {cite}", 1)
    log(f"  [loss] variance-QLIKE = mean(RV/h - log(RV/h) - 1).  CITE: {QLIKE_CITE}", 1)

    # ---- results files (CSV + TXT) ----
    outd = Path(a.out_dir); outd.mkdir(parents=True, exist_ok=True)
    run_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    csv_p, txt_p = outd / "weekly_wall_v4.csv", outd / "weekly_wall_v4.txt"
    with open(csv_p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_utc", "track", "model", "qlike", "qlike_ci95", "n_seeds", "vs_persistence_pct",
                    "beats_persistence", "n_train", "n_test", "target", "citation"])
        for name, q in order:
            w.writerow([run_utc, "weekly_v4", name, f"{q:.6f}", "", "1",
                        "" if name == "persistence" else f"{(q/pers-1)*100:.2f}",
                        "" if name == "persistence" else ("yes" if q < pers else "no"),
                        tr.size, te.size, a.target, METHOD[name][1]])
    with open(txt_p, "w") as f:
        f.write(f"WEEKLY BASELINE WALL (v4 track)  --  {run_utc}\n")
        f.write(f"data={a.npz}  target={a.target}  split={a.train_frac:.3f}  "
                f"train={tr.size} test={te.size} weeks\n")
        f.write("variance-QLIKE (lower=better); weekly QLIKE has its OWN scale -- NOT comparable to "
                "monthly 0.176 / Li 0.2198.\n\n")
        for name, q in order:
            vs = "" if name == "persistence" else f"  (vs persistence {(q/pers-1)*100:+.1f}%)"
            f.write(f"  {name:14s} QLIKE {q:.4f}{vs}\n")
        f.write("\nMETHODOLOGY + CITATIONS:\n")
        for name, _ in order:
            desc, cite = METHOD[name]
            f.write(f"  [{name}] {desc}\n      CITE: {cite}\n")
        f.write(f"  [loss] variance-QLIKE.  CITE: {QLIKE_CITE}\n")
    log("-" * 84)
    log(f"wrote results CSV : {csv_p}", 1)
    log(f"wrote results TXT : {txt_p}", 1)

    if write_xai is not None:
        try:
            tbl = "\n".join(f"  {k:14s} QLIKE {v:.4f}" for k, v in order)
            write_xai(__file__, "Weekly baseline wall (v4 track)",
                      "Establish the weekly benchmark (HAR-weekly) + trivial baselines the weekly QRC must beat.",
                      inputs=f"{a.npz}: weekly rv_var, rvq(4wk), rva(13wk); {tr.size + te.size} target weeks.",
                      method="Leak-free HAR lags (1/4/13 wk, Corsi 2009 cascade at weekly base); fixed "
                             "chronological 73.5/26.5 split; variance-QLIKE (Patton 2011), identical loss "
                             "to the monthly track.",
                      outputs=f"weekly_wall_v4.csv, weekly_wall_v4.txt; QLIKE for the 3 baselines.",
                      results_table=tbl,
                      interpretation=f"HAR-weekly QLIKE {res['HAR_weekly']:.4f} is the weekly BENCHMARK "
                                     f"(beats persistence {pers:.4f} by {(1-res['HAR_weekly']/pers)*100:.1f}%). "
                                     "Transferable claim: QRC vs HAR-weekly in weekly units.",
                      caveats="Weekly RV uses ~5 daily terms (noisier than monthly's ~22). ESN/GARCH/LSTM "
                              "still to be added. A baseline below persistence would be a bug.")
            log(f"wrote weekly_baselines_v4_xai.txt", 1)
        except Exception as e:                       # noqa: BLE001
            log(f"[xai skipped] {type(e).__name__}: {e}", 1)
    log("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
