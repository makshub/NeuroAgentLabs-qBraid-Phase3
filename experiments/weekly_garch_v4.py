#!/usr/bin/env python3
"""
experiments/weekly_garch_v4.py -- GARCH(1,1) baseline for the weekly-RV track (v4, S2 completeness).

A returns-based conditional-variance model (Bollerslev 1986): forecasts the 1-step-ahead conditional
VARIANCE of the weekly return, evaluated against realized variance with the project's variance-QLIKE.
On the monthly track GARCH (0.6323) sat between train-mean and persistence -- a weak completeness
baseline, as expected for a returns model judged on realized variance; weekly is likely similar.

CRITICAL units guard (the monthly bug): QLIKE is on realized VARIANCE, so GARCH must output the
conditional VARIANCE h, NOT the volatility sqrt(h). Returns are fit in percent (x100) for the optimiser
then converted back (/1e4); a scale-check prints mean(h)/mean(RV) and flags a likely units bug if the
ratio is wild.

Leak-free: GARCH parameters fit on TRAIN-era returns only; the 1-step variance forecast h[w] uses the
realized return at w-1. Same canonical test weeks as every other weekly model.

CITATION: Bollerslev, T. (1986), Generalized Autoregressive Conditional Heteroskedasticity, Journal of
Econometrics 31(3), 307-327.

RUN:
  python experiments/weekly_garch_v4.py --npz data/processed/sp500_clean_v4.npz

CHANGELOG
  4.1.1  initial weekly GARCH(1,1): train-fit params, manual 1-step variance recursion on realized
         returns, variance-QLIKE, scale guard; canonical split; upsert into weekly_wall_v4.csv.
"""
import argparse
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "config"))

from robust_readout import qlike
from weekly_split_v4 import canonical_split, upsert_wall_row
try:
    from xai_report import write_xai
except Exception:                            # noqa: BLE001
    write_xai = None

__version__ = "4.1.1"
GARCH_CITE = ("Bollerslev, T. (1986), Generalized Autoregressive Conditional Heteroskedasticity, "
              "Journal of Econometrics 31(3), 307-327")


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}] {'  ' * indent}{msg}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Weekly GARCH(1,1) baseline on the v4 track.")
    ap.add_argument("--npz", default="data/processed/sp500_clean_v4.npz")
    ap.add_argument("--train-frac", dest="train_frac", type=float, default=0.735)
    ap.add_argument("--target", default="rv_var")
    ap.add_argument("--out-dir", dest="out_dir", default=str(Path(__file__).resolve().parent))
    a = ap.parse_args()

    log("=" * 84); log(f"WEEKLY GARCH(1,1)  v{__version__}  (v4 track, completeness baseline)"); log("=" * 84)
    try:
        from arch import arch_model
    except Exception as e:                   # noqa: BLE001
        log(f"[ERROR] the 'arch' package is required (pip install arch). {type(e).__name__}: {e}", 1)
        return 1

    z = np.load(a.npz, allow_pickle=True)
    rv = np.asarray(z[a.target], float); ret = np.asarray(z["ret"], float)
    T = rv.size
    tr_w, te_w = canonical_split(a.npz, a.train_frac, target=a.target)
    log(f"loaded {a.npz}: {T} weeks; CANONICAL split train={tr_w.size}/test={te_w.size} (same test weeks "
        "as HAR/ESN)", 1)
    split_time = int(te_w[0])

    # ---- fit GARCH(1,1) on TRAIN-era returns (in percent for the optimiser) ----
    r = np.where(np.isfinite(ret), ret, 0.0)
    r_pct = r * 100.0
    train_r = r_pct[1:split_time]            # train-era returns (skip the leading NaN-return week)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        am = arch_model(train_r, mean="Constant", vol="GARCH", p=1, q=1, dist="normal", rescale=False)
        res = am.fit(disp="off")
    mu = float(res.params["mu"]); omega = float(res.params["omega"])
    alpha = float(res.params["alpha[1]"]); beta = float(res.params["beta[1]"])
    persist = alpha + beta
    log(f"GARCH params (percent units): mu={mu:.3f} omega={omega:.4f} alpha={alpha:.3f} beta={beta:.3f} "
        f"alpha+beta={persist:.3f}", 1)
    if persist >= 1.0:
        log("XAI> alpha+beta >= 1: non-stationary fit; forecasts may drift -- treat with caution.", 1)

    # ---- 1-step-ahead conditional variance recursion on realized returns (leak-free) ----
    h_pct = np.zeros(T)
    h0 = omega / max(1e-6, 1.0 - persist)    # unconditional variance seed
    h_pct[0] = h0
    e = r_pct - mu
    for t in range(1, T):
        h_pct[t] = omega + alpha * e[t - 1] ** 2 + beta * h_pct[t - 1]
    h = h_pct / 1e4                          # back to raw-variance units (matches rv_var)

    # ---- SCALE GUARD ----
    ratio = float(np.mean(h[te_w]) / max(1e-18, np.mean(rv[te_w])))
    log(f"SCALE GUARD: mean(GARCH h)/mean(RV) on test = {ratio:.3f}  "
        f"({'OK' if 0.2 <= ratio <= 5 else 'WILD -- LIKELY UNITS BUG, INVESTIGATE'})", 1)
    log("XAI> the guard catches the classic GARCH bug (forecasting sqrt(h) instead of h, or a x100 "
        "scale slip). Ratio near 1 means GARCH variance and realized variance are on the same scale.", 1)

    q = qlike(rv[te_w], np.clip(h[te_w], 1e-12, None))
    pers = qlike(rv[te_w], rv[te_w - 1])
    log("-" * 84)
    log(f"GARCH-weekly: QLIKE {q:.4f}   vs persistence {pers:.4f}: {(q/pers-1)*100:+.1f}%   "
        f"beats persistence? {'YES' if q < pers else 'NO'}", 1)
    log("XAI> GARCH is a returns model judged on realized variance; it is a completeness baseline, "
        "typically weaker than the RV-based HAR/ESN. Reported honestly either way.", 1)

    run_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    row = {"run_utc": run_utc, "track": "weekly_v4", "model": "GARCH_weekly", "qlike": f"{q:.6f}",
           "qlike_ci95": "", "n_seeds": "1", "vs_persistence_pct": f"{(q/pers-1)*100:.2f}",
           "beats_persistence": ("yes" if q < pers else "no"), "n_train": tr_w.size, "n_test": te_w.size,
           "target": a.target, "citation": GARCH_CITE}
    csv_p = Path(a.out_dir) / "weekly_wall_v4.csv"
    upsert_wall_row(csv_p, row)
    log(f"upserted GARCH_weekly into {csv_p}", 1)

    if write_xai is not None:
        try:
            write_xai(__file__, "Weekly GARCH(1,1) baseline (v4 track)",
                      "Returns-based conditional-variance completeness baseline for the weekly wall.",
                      inputs=f"{a.npz}: weekly returns + rv_var; canonical split train={tr_w.size}/test={te_w.size}.",
                      method="GARCH(1,1) fit on train-era returns (percent units); 1-step variance recursion "
                             "on realized returns; variance-QLIKE; scale guard mean(h)/mean(RV).",
                      outputs="GARCH_weekly row in weekly_wall_v4.csv.",
                      results_table=f"  GARCH_weekly  QLIKE {q:.4f}  (scale ratio {ratio:.2f})",
                      interpretation=f"GARCH-weekly {q:.4f} vs persistence {pers:.4f} ({(q/pers-1)*100:+.1f}%). "
                                     "A returns model on realized variance -- expected to trail HAR/ESN.",
                      caveats=f"alpha+beta={persist:.3f} (near 1 => high persistence). Units guard ratio "
                              f"{ratio:.2f} must be ~1. Weekly QLIKE has its own scale (not vs monthly/Li).")
            log("wrote weekly_garch_v4_xai.txt", 1)
        except Exception as e:               # noqa: BLE001
            log(f"[xai skipped] {type(e).__name__}: {e}", 1)
    log("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
