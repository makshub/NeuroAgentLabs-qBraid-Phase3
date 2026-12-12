#!/usr/bin/env python3
"""
experiments/weekly_qrc_probe_v4.py -- S3 DISCOVERY PROBE (wall-time only, no long run).

Purpose: measure the LOCAL per-week cost of the daily-stream reservoir at WEEKLY cadence on your
machine, then PROJECT the full weekly run -- so we gate the real S3 run on a measured number, never a
guess. Builds NOTHING permanent and scores no QLIKE; it only times the expensive part (the per-week
reservoir feature build) for a few weeks and extrapolates.

WHAT IT REUSES (no hand-rolling):
  - qrc_bestprep_05_daily.load_daily  -> flattens v4's daily_ret into a flat daily series + WEEK_END
    indices (v4 already carries the daily stream; no separate file needed).
  - weekly_split_v4.canonical_split   -> the SAME 2570/927 target weeks every weekly model uses.
  - the qudit reservoir engine call    -> identical to cloud_qrc._local_features / the monthly
    daily-stream that produced 0.176 (same QuditParams, K trajectories, correlator readout).

The reservoir cell defaults to the LOCKED monthly winner: d=2 Q=6 g=1.5 tau=0.3 L=22.

RUN:
  python experiments/weekly_qrc_probe_v4.py --npz data/processed/sp500_clean_v4.npz --n 10

CHANGELOG
  1.1.1  initial S3 wall-time probe: times --n weekly feature builds (1 warmup discarded), reports
         median s/week + projected serial and 8-core wall for single-seed scout and 8-seed confirm.
"""
import argparse
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "config"))

from qrc_bestprep_05_daily import load_daily          # noqa: E402  (v4 daily_ret -> flat + week_end)
from weekly_split_v4 import canonical_split           # noqa: E402  (the shared 2570/927 weeks)
from qudit_engine import QuditReservoir, QuditParams  # noqa: E402  (the reservoir engine)
import qrc_config as qcfg                              # noqa: E402
try:
    from xai_report import write_xai
except Exception:                                     # noqa: BLE001
    write_xai = None

__version__ = "1.1.1"
N_INPUT = qcfg.N_INPUT
J = qcfg.ISING["J"]
SEED = qcfg.SEED


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}] {'  ' * indent}{msg}", flush=True)


def daily_x01(flat_std, week_end, t, L):
    """Trailing-L-day window ending at week t -> scalars in [0,1] (identical encode to the monthly
    daily-stream: standardized -> clip[-3,3] -> [0,1])."""
    we = week_end[t]
    z = flat_std[we - L:we]
    return (np.clip(z, -3.0, 3.0) + 3.0) / 6.0


def local_features(d, Q, g, tau, K, x01):
    """One week's reservoir feature vector -- mirrors cloud_qrc._local_features EXACTLY (same engine,
    same QuditParams, correlator readout, last step)."""
    eng = QuditReservoir(QuditParams(N_INPUT, Q - N_INPUT, d=d, J=J, h=g, tau=tau,
                                     trotter_steps=2, washout=0, K=K, seed=SEED))
    return eng.run(np.asarray(x01), init="zero", apply_washout=False, correlators=True)[-1]


def _fmt(seconds):
    if seconds < 90:
        return f"{seconds:.0f}s"
    if seconds < 5400:
        return f"{seconds/60:.1f}m"
    return f"{seconds/3600:.1f}h"


def main():
    ap = argparse.ArgumentParser(description="Weekly QRC S3 wall-time probe (v4).")
    ap.add_argument("--npz", default="data/processed/sp500_clean_v4.npz")
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--Q", type=int, default=6, help="total qudits; D=d^Q")
    ap.add_argument("--g", type=float, default=1.5)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--L", type=int, default=22, help="trailing daily-window length (steps)")
    ap.add_argument("--K", type=int, default=4000, help="trajectories (local ~exact, matches monthly)")
    ap.add_argument("--n", type=int, default=10, help="weeks to time (1 discarded as warmup)")
    ap.add_argument("--train-frac", dest="train_frac", type=float, default=0.735)
    ap.add_argument("--washout", type=int, default=50)
    ap.add_argument("--cores", type=int, default=8, help="logical cores, for the parallel projection")
    a = ap.parse_args()

    log("=" * 86)
    log(f"WEEKLY QRC S3 WALL-TIME PROBE  v{__version__}   (measure-then-project; no long run)")
    log("=" * 86)
    log(f"cell d={a.d} Q={a.Q} (D={a.d**a.Q}) g={a.g} tau={a.tau} L={a.L} K={a.K}  (locked monthly winner)", 1)
    log("XAI> times the per-week reservoir feature build (the expensive part) for a few weeks, then "
        "projects the full weekly run so we gate it on a measured number. Lower wall is better.", 1)

    # --- reuse the existing weekly daily-stream loader + canonical split ---
    flat, week_end, T, msg = load_daily(a.npz)
    if flat is None:
        log(f"[ERROR] {msg}  (expected v4 with 'daily_ret'; see the data catalog)", 1)
        return 1
    tr_w, te_w = canonical_split(a.npz, a.train_frac, washout=a.washout)
    n_total = int(tr_w.size + te_w.size)
    log(f"loaded {a.npz}: {T} weeks, {flat.size} daily returns; canonical split "
        f"train={tr_w.size}/test={te_w.size} -> {n_total} target weeks to build for the full run", 1)

    # standardize the daily stream on the train era (leak-free), exactly like the monthly path
    split_week = int(te_w[0])
    train_cut = int(week_end[min(split_week, T - 1)])
    mu = float(flat[:train_cut].mean()); sd = float(flat[:train_cut].std()) or 1.0
    flat_std = (flat - mu) / sd
    log(f"daily returns standardized on train era (mu={mu:.5f}, sd={sd:.5f}); window encode clip[-3,3]->[0,1]", 1)

    # pick the first --n target weeks that have a full L-day history
    cand = [int(t) for t in np.concatenate([tr_w, te_w]) if week_end[t] >= a.L][:a.n]
    if len(cand) < 2:
        log("[ERROR] not enough weeks with L-day history to time; lower --L or check the data.", 1)
        return 1
    log(f"timing {len(cand)} weekly feature builds (first one discarded as warmup)...", 1)

    # --- time the per-week builds ---
    per_week, F = [], None
    t0 = time.time()
    for i, t in enumerate(cand):
        x01 = daily_x01(flat_std, week_end, t, a.L)
        c0 = time.time()
        feat = local_features(a.d, a.Q, a.g, a.tau, a.K, x01)
        dt = time.time() - c0
        if F is None:
            F = int(np.asarray(feat).size)
        if i == 0:
            log(f"  [warmup] week {t}: {dt:.2f}s  (F={F} features; discarded from the median)", 1)
            continue
        per_week.append(dt)
        done = i; eta = (len(cand) - 1 - done) * statistics.median(per_week)
        log(f"  [{done}/{len(cand)-1}] week {t}: {dt:.2f}s   running median {statistics.median(per_week):.2f}s/wk   "
            f"probe eta {_fmt(eta)}", 1)

    med = statistics.median(per_week)
    finite = bool(np.all(np.isfinite(feat))) and float(np.ptp(feat)) > 0
    log("-" * 86)
    log(f"MEASURED: median {med:.2f}s/week  (n={len(per_week)} timed, F={F} features, K={a.K}); "
        f"feature sanity {'OK (finite, non-constant)' if finite else 'SUSPECT -- investigate'}", 1)

    # --- project the full run (feature build dominates; readout/boost are cheap) ---
    def proj(label, n_builds):
        serial = n_builds * med
        par = serial / max(1, a.cores)
        log(f"  {label:22s} {n_builds:>6} builds  ->  serial {_fmt(serial):>7}   ~{a.cores}-core {_fmt(par):>7}", 1)

    log("PROJECTED full weekly S3 run (feature build only; scoring adds a little):", 1)
    proj("single-seed scout", n_total)
    proj("8-seed confirm", n_total * 8)
    log("XAI> the monthly track did a single-seed SCOUT first (0.1758), then an 8-seed confirm (0.1763). "
        "Same plan here: scout first to see if weekly QRC beats HAR 0.4540 / ESN 0.4553, then confirm.", 1)
    log("XAI> parallel projection assumes near-linear scaling across cores; real speedup is usually a bit "
        "less (BLAS/thermal). Treat the serial number as the safe upper bound.", 1)

    if write_xai is not None:
        try:
            write_xai(__file__, "Weekly QRC S3 wall-time probe (v4)",
                      "Measure the per-week reservoir cost and project the full weekly S3 run before committing.",
                      inputs=f"{a.npz} via load_daily (flat daily + week_end); canonical split "
                             f"{tr_w.size}/{te_w.size}; cell d={a.d} Q={a.Q} g={a.g} tau={a.tau} L={a.L} K={a.K}.",
                      method=f"Timed {len(per_week)} weekly feature builds (1 warmup discarded) with the exact "
                             "monthly engine; median extrapolated to single-seed and 8-seed runs, serial and "
                             f"{a.cores}-core.",
                      outputs="median s/week + projected wall-times (no artifacts written).",
                      results_table=f"  median {med:.2f}s/week (F={F}); single-seed {n_total} builds, "
                                    f"8-seed {n_total*8} builds.",
                      interpretation=f"At {med:.2f}s/week the single-seed scout is ~{_fmt(n_total*med)} serial / "
                                     f"~{_fmt(n_total*med/a.cores)} on {a.cores} cores; the 8-seed confirm is 8x. "
                                     "Use this to decide scout-then-confirm vs gating a long run.",
                      caveats="Feature build only (readout/boost cheap). Parallel speedup is optimistic. "
                              "Weekly QLIKE has its own scale; the bars are HAR 0.4540 / ESN 0.4553.")
            log(f"wrote weekly_qrc_probe_v4_xai.txt", 1)
        except Exception as e:                            # noqa: BLE001
            log(f"[xai skipped] {type(e).__name__}: {e}", 1)
    log("=" * 86)
    log(f"DONE in {time.time()-t0:.1f}s  (probe only -- no S3 run launched)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
