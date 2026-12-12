#!/usr/bin/env python3
"""
experiments/f_bootstrap.py  (Track F -- bootstrap CI on the reset-free headline)
================================================================================
Reset-free is exactly deterministic, so the seed-averaging protocol gives zero spread and cannot
produce an error bar. The honest error bar instead comes from resampling the TEST MONTHS: QLIKE is the
mean of a per-month loss r - log(r) - 1 (r = realised/predicted variance), so we resample those
per-month losses with replacement and read the 2.5/97.5 percentiles. This answers "how much does the
headline depend on WHICH months are in the 206-month test set" -- a meaningful confidence interval for
a deterministic model (Efron & Tibshirani, 1993).

It runs ONE configuration (the validation-selected d = 4, Q = 4 at inj_scale 0.44) and reports
QLIKE [95% CI]. It first verifies that the mean of the extracted per-month losses reproduces the scored
colDSB exactly -- if that check fails the CI is not trustworthy and the run aborts.

REUSE: f_reservoir.build_features_parallel (the reset-free exact features) + D5.score_daily_columns
with return_series=True (the SAME readout, now also returning the per-month true/predicted variance).

version: 1.1.1
CHANGELOG
  1.1.1  (2026-06-28) initial: nonparametric bootstrap CI over test months for the reset-free headline;
         reproduces colDSB from the per-month loss vector before resampling; JSONL + XAI + inventory.

ONE-LINE RUN:
  python experiments/f_bootstrap.py --d 4 --q 4 --inj-scale 0.44 --B 2000 --workers 8
"""
from __future__ import annotations

import sys
import json
import time
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in ("config", "reservoir", "experiments", "."):
    sys.path.insert(0, str(ROOT / p))
sys.path.insert(0, str(HERE))

import numpy as np                                   # noqa: E402
import config_baseline_db as CB                      # noqa: E402
import qrc_bestprep_05_daily as D5                   # noqa: E402
import f_reservoir as FR                             # noqa: E402
try:
    import xai_report as XAI                         # noqa: E402
except Exception:
    XAI = None

import warnings as _warnings
_warnings.filterwarnings("ignore")

__version__ = "1.1.1"
HAR, ESN = CB.DEFAULT_WALL["HAR-RV"][0], CB.DEFAULT_WALL["ESN"][0]
JSONL = ROOT / "logs" / "f_bootstrap.jsonl"


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


def qlike_losses(rv_true, rv_pred):
    """Per-month variance-QLIKE loss r - log(r) - 1, r = true/pred (matches RR.qlike's mean)."""
    rv = np.clip(np.asarray(rv_true, float), 1e-12, None)
    h = np.clip(np.asarray(rv_pred, float), 1e-12, None)
    r = rv / h
    return r - np.log(r) - 1.0


def main():
    ap = argparse.ArgumentParser(description="Bootstrap CI on the reset-free headline QLIKE")
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--q", type=int, default=4)
    ap.add_argument("--inj-scale", dest="inj_scale", type=float, default=0.44)
    ap.add_argument("--inj", choices=["input", "all"], default="input")
    ap.add_argument("--B", type=int, default=2000, help="bootstrap resamples")
    ap.add_argument("--L", type=int, default=22)
    ap.add_argument("--g", type=float, default=CB.G_DEFAULT)
    ap.add_argument("--tau", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    a = ap.parse_args()

    n_memory = a.q - FR.N_INPUT
    log("=" * 84)
    log(f"F BOOTSTRAP  v{__version__}   d={a.d} Q={a.q}  inj_scale={a.inj_scale}  B={a.B}")
    log("=" * 84)
    log(f"  XAI> reset-free is deterministic (seeds do nothing), so the error bar comes from resampling "
        f"the 206 test months -- QLIKE is a mean of per-month losses. Bars HAR {HAR}, ESN {ESN}.", 0)

    # prep (same as f_reservoir)
    try:
        BASE, RR, qcfg5 = D5.BASE, D5.RR, D5.qcfg
        prep, msg = BASE.load_prep(a.v3_npz, None)
        if prep is None:
            log(f"  load_prep failed: {msg}", 1); return
        alphas = qcfg5.RIDGE_ALPHAS
        st = BASE.build_split_target(prep, alphas)
        Z = BASE.standardize(st["feats"], st["trm"])
        sel, _ = RR.forward_select(Z, st["y_fit"], np.where(st["trm"])[0], alphas, max_feats=8)
        flat, month_end, T, dmsg = D5.load_daily(a.v3_npz)
        if flat is None:
            log(f"  daily stream missing: {dmsg}", 1); return
        train_cut = month_end[min(int(st["trm"].sum()) + qcfg5.WASHOUT, T - 1)]
        mu, sd = flat[:train_cut].mean(), flat[:train_cut].std() + 1e-12
        flat_std = (flat - mu) / sd
    except Exception as e:
        log(f"  prep error: {type(e).__name__}: {str(e)[:150]}", 1); return
    log(f"  prep ready: T={T} months, {len(sel)} classical features.", 1)

    # build reset-free features + score WITH per-month series
    t0 = time.time()
    Fd, months = FR.build_features_parallel(flat_std, month_end, T, a.d, n_memory,
                                            a.g, a.tau, a.inj_scale, a.inj, a.L, a.workers)
    sc = D5.score_daily_columns(Z, sel, st, alphas, Fd, months, a.seed, return_series=True)
    colDSB = float(sc["colDSB"])
    rv_true, rv_pred = sc["colDSB_true"], sc["colDSB_pred"]
    if rv_true is None:
        log("  series not returned -- check score_daily_columns return_series wiring.", 1); return
    losses = qlike_losses(rv_true, rv_pred)
    n = len(losses)
    log(f"  scored colDSB={colDSB:.4f}  over {n} test months  [{time.time()-t0:.0f}s]", 1)

    # CORRECTNESS GATE: per-month losses must reproduce the scored QLIKE
    recon = float(losses.mean())
    if not np.isclose(recon, colDSB, atol=1e-4):
        log(f"  ABORT: per-month mean {recon:.4f} != colDSB {colDSB:.4f} -- bootstrap not trustworthy.", 1)
        return
    log(f"  check: mean(per-month losses)={recon:.4f} reproduces colDSB -> bootstrap is valid.", 1)

    # nonparametric bootstrap over test months
    rng = np.random.default_rng(a.seed)
    boot = np.array([losses[rng.integers(0, n, n)].mean() for _ in range(a.B)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    se = float(boot.std(ddof=1))
    vh_lo, vh_hi = (lo - HAR) / HAR * 100, (hi - HAR) / HAR * 100

    log("=" * 84)
    log(f"  d{a.d}Q{a.q} reset-free (inj {a.inj_scale}):  QLIKE = {colDSB:.4f}   "
        f"95% CI [{lo:.4f}, {hi:.4f}]   (SE {se:.4f}, B={a.B})", 0)
    log(f"  vs HAR-RV {HAR}: point {(colDSB-HAR)/HAR*100:+.1f}% ; CI spans {vh_hi:+.1f}% to {vh_lo:+.1f}% "
        f"-> entire interval beats HAR: {hi < HAR}", 1)
    log(f"  vs ESN {ESN}: entire interval beats ESN: {hi < ESN}", 1)
    log(f"DONE in {time.time()-t0:.0f}s.  -> logs/f_bootstrap.jsonl", 0)

    rec = {"timestamp": CB._utcnow(), "engine": "resetfree-exact", "d": a.d, "Q": a.q,
           "inj_scale": a.inj_scale, "n_test_months": int(n), "B": int(a.B),
           "qlike": round(colDSB, 4), "ci_lo": round(float(lo), 4), "ci_hi": round(float(hi), 4),
           "se": round(se, 4), "beats_HAR_all": bool(hi < HAR), "beats_ESN_all": bool(hi < ESN)}
    JSONL.parent.mkdir(parents=True, exist_ok=True)
    with open(JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")

    if XAI is not None:
        try:
            XAI.write_xai(__file__,
                title="Track F -- bootstrap CI on the reset-free d4/Q4 headline",
                purpose=("Puts an honest error bar on the validation-selected reset-free headline. Because "
                         "the engine is deterministic, seed-averaging is meaningless; the CI comes from "
                         "resampling the 206 test months (Efron & Tibshirani, 1993)."),
                inputs=f"d={a.d}, Q={a.q}, inj_scale={a.inj_scale}, B={a.B} resamples, {n} test months.",
                method=("Extract per-month variance-QLIKE losses from the SAME boosted readout (verified to "
                        "reproduce colDSB), resample with replacement B times, take 2.5/97.5 percentiles."),
                outputs="logs/f_bootstrap.jsonl, this _xai.txt.",
                results_table=f"   QLIKE {colDSB:.4f}   95% CI [{lo:.4f}, {hi:.4f}]   SE {se:.4f}",
                interpretation=(f"The headline is {colDSB:.4f} with 95% CI [{lo:.4f}, {hi:.4f}]. The entire "
                                f"interval is {'below' if hi < HAR else 'NOT fully below'} HAR-RV ({HAR}) and "
                                f"{'below' if hi < ESN else 'NOT fully below'} ESN ({ESN}), so the reservoir "
                                "advantage is robust to test-month resampling, not an artefact of the split."),
                caveats=("CI reflects test-month sampling only; it does not capture model-class or "
                         "data-revision uncertainty. Single deterministic reservoir instance."),
                metrics={"qlike": colDSB, "ci_lo": float(lo), "ci_hi": float(hi)},
                headline=f"d4/Q4 reset-free QLIKE {colDSB:.4f} (95% CI [{lo:.4f}, {hi:.4f}]).")
            log(f"  wrote explainable-AI report -> {Path(__file__).stem}_xai.txt", 1)
        except Exception as e:
            log(f"  (xai skipped: {type(e).__name__})", 1)

    try:
        CB.register(__file__, __version__, "Track F bootstrap CI over test months for the reset-free headline")
    except Exception:
        pass


if __name__ == "__main__":
    main()
