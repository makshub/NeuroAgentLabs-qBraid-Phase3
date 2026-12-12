#!/usr/bin/env python3
"""
experiments/timing_probe_daily_stream.py
========================================
DISCOVERY-FIRST probe for the DAILY-STREAM reservoir (plan #1). The daily input is far longer than
the 3 monthly lags (L daily steps vs 3), so per-forecast wall-time rises ~linearly with the window
length L. This measures, on YOUR machine, one reservoir member's per-forecast wall at the D=64 cells
for a couple of trailing-window lengths L, then PROJECTS the d in {2,4} x L x R-member sweep. We lock
the daily-stream sweep only once this confirms it is minutes-range. It builds NO readout and reports
NO QLIKE -- it times only the reservoir feature extraction (the dominant cost), exactly like the
ensemble timing probe.

What it does, plain language: for each forecast month it takes the last L trading days' SIGNED returns
(v3 daily_ret), standardizes + angle-encodes them, and injects them step-by-step into one reservoir
(per-step reset = fading memory over DAYS), reading a month-end feature vector. It clocks that, then
multiplies by the number of forecasts and ensemble members to project the sweep.

NEEDS sp500_clean_v3.npz (daily_ret). Build it first:
    python experiments/prep_data.py --daily-csv data\\raw\\spx_daily.csv --write --v3

RUN
  python experiments/timing_probe_daily_stream.py                 # d in {2,4}, L in {22,44}, sample
  python experiments/timing_probe_daily_stream.py --windows 22,44,66
  python experiments/timing_probe_daily_stream.py --d 2 --sample 200

CHANGELOG
  1.1.1  initial: trailing-L-day daily-stream injection timing at the D=64 cells + d x L x R projection.
"""
from __future__ import annotations

__version__ = "1.1.1"

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "config"))
sys.path.insert(0, str(_HERE.parent / "reservoir"))
import qrc_config as qcfg                       # noqa: E402
import qr2_rolling as Q2                         # noqa: E402  (encode_angles)
from qudit_engine import QuditReservoir, QuditParams   # noqa: E402

CELL = {2: 6, 4: 3}                              # Q for D=64 (d=2 Q6, d=4 Q3)
N_INPUT = qcfg.N_INPUT                            # input/reset qubits (redundant scalar encode)
TRAIN_MONTHS = 569                               # locked split: standardize daily returns on train only
R_GRID = (3, 5, 8)


def _ts(): return time.strftime("%H:%M:%S")
def log(m="", i=0): print(f"[{_ts()}] {'  '*i}{m}", flush=True)
def xai(m, i=1): log(f"XAI> {m}", i)


def load_daily_stream(npz_path):
    """v3 npz -> flat signed daily returns + per-month end indices (leak-free month boundaries)."""
    z = np.load(npz_path, allow_pickle=True)
    if "daily_ret" not in z.files:
        return None, None, None, "npz has no daily_ret -- rebuild with prep_data.py --v3"
    dr = z["daily_ret"]; nd = z["n_days"].astype(int)
    T = dr.shape[0]
    flat = []
    month_end = np.zeros(T, dtype=int)
    for t in range(T):
        row = dr[t][np.isfinite(dr[t])]
        flat.extend(row.tolist())
        month_end[t] = len(flat)
    return np.asarray(flat, float), month_end, T, f"loaded {T} months, {len(flat)} daily returns"


def time_daily_member(flat_std, month_end, scored, L, d, Q, K):
    """Time ONE daily-stream reservoir over `scored` months at window length L.
    Each daily return is one step, redundantly encoded across the N_INPUT input qubits (the standard
    scalar-encode scheme); L steps with per-step reset = fading memory over DAYS."""
    n_memory = Q - N_INPUT
    p = QuditParams(n_input=N_INPUT, n_memory=n_memory, d=d, J=qcfg.ISING["J"], h=1.5, tau=0.3,
                    trotter_steps=2, washout=qcfg.WASHOUT, K=K, seed=42)
    eng = QuditReservoir(p); scale = 1.0 / np.pi

    def window(t):
        me = month_end[t]
        a = Q2.encode_angles(flat_std[me - L:me]).reshape(L, 1)      # (L,1) angles in [0,pi]
        return np.repeat(a, N_INPUT, axis=1) * scale                 # (L, n_input) scalar redundant-encode

    t0 = time.time()
    F = eng.run(window(scored[0]), init="zero", apply_washout=False, correlators=True)[-1].shape[0]
    n = len(scored)
    for c, t in enumerate(scored):
        _ = eng.run(window(t), init="zero", apply_washout=False, correlators=True)[-1]
        if c == 19:
            est = (time.time() - t0) / (c + 1) * n
            log(f"      ... {c+1}/{n} months; single-member est ~{est:.0f}s for this (d={d}, L={L})", 3)
    return time.time() - t0, F


def main():
    ap = argparse.ArgumentParser(description="Discovery timing probe for the daily-stream reservoir.")
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    ap.add_argument("--d", type=int, choices=[2, 4], default=None)
    ap.add_argument("--windows", default="22,44", help="trailing daily-window lengths L to time")
    ap.add_argument("--sample", type=int, default=120, help="scored months to time (then projected to full)")
    ap.add_argument("--K", type=int, default=600)
    a = ap.parse_args()
    windows = [int(x) for x in a.windows.split(",") if x.strip()]

    log("=" * 88); log(f"DAILY-STREAM TIMING PROBE  v{__version__}  (one member -> d x L x R projection)")
    log("=" * 88)
    xai("Times one daily-input reservoir at D=64 over trailing-L-day windows, then projects the "
        "d in {2,4} x L x R-member sweep. Build the full daily-stream lever only once this confirms "
        "minutes-range cost on your hardware. L daily steps vs the monthly 3 -> wall scales with L.", 0)

    flat, month_end, T, msg = load_daily_stream(a.v3_npz)
    log(f"  {msg}", 1)
    if flat is None:
        return 1
    # standardize daily returns on the TRAIN portion only (leak-free), apply to all
    train_cut = month_end[min(TRAIN_MONTHS, T - 1)]
    mu = float(flat[:train_cut].mean()); sd = float(flat[:train_cut].std()) or 1.0
    flat_std = (flat - mu) / sd
    log(f"  standardized daily returns on first {TRAIN_MONTHS} months (mu={mu:.4f}, sd={sd:.4f}); "
        f"max window L={max(windows)}", 1)
    log("-" * 88)

    ds = [a.d] if a.d else [2, 4]
    full_scored_n = None
    for L in windows:
        # scored months: enough daily history for an L-window AND past washout
        scored = [t for t in range(T) if t >= qcfg.WASHOUT and month_end[t] >= L]
        full_scored_n = len(scored)
        sample = scored[:a.sample] if a.sample and a.sample < len(scored) else scored
        log(f"L={L} trailing days (~{L/22:.1f} months): timing {len(sample)} of {len(scored)} scored "
            f"months per member", 1)
        for dd in ds:
            Q = CELL[dd]; D = dd ** Q
            secs, F = time_daily_member(flat_std, month_end, sample, L, dd, Q, a.K)
            per_fc = secs / max(1, len(sample))
            full_one = per_fc * len(scored)
            log(f"  d={dd} Q={Q} D={D}: {secs:.0f}s over {len(sample)} months "
                f"({per_fc:.2f}s/forecast, F={F})", 2)
            log(f"    -> ONE member, full {len(scored)} forecasts: ~{full_one:.0f}s (~{full_one/60:.1f} min)", 2)
            for R in R_GRID:
                ens = full_one * R
                log(f"       R={R} ensemble: ~{ens:.0f}s (~{ens/60:.1f} min) single-seed; "
                    f"8-seed ~{ens*8/60:.0f} min", 3)
        log("-" * 88)

    log("READ: pick the largest (L, R) whose single-seed ensemble stays minutes-range; the 8-seed pass "
        "is ~8x. Compare to the monthly reservoir (3 steps): daily is ~L/3x the per-forecast cost. "
        "Report these numbers and we lock the daily-stream sweep grid before building the lever.", 0)
    log("NOTE: cloud (qir-sv ~20s/circuit) is far slower than local here -- keep the daily-stream sweep "
        "LOCAL; cloud is only for a later faithful-hardware inspection pass.", 0)
    log("=" * 88)
    return 0


if __name__ == "__main__":
    sys.exit(main())
