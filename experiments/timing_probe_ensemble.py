#!/usr/bin/env python3
"""
experiments/timing_probe_ensemble.py
====================================
DISCOVERY-FIRST probe for the spatial-multiplexing ensemble (plan step D). It measures, on YOUR
machine, how long ONE disordered reservoir member takes at the matched D=64 cells, then PROJECTS the
wall-time of an R-member ensemble for R in {3,5,8} and d in {2,4}. We commit to the full sweep only
after this confirms the cost stays in the minutes range. It does NOT build the full four-column
matrix or any readout -- it times only the reservoir feature extraction, which is the dominant cost.

What it does, in plain language: it builds one quantum reservoir with RANDOM couplings (one ensemble
member), drives it through every scored month exactly as the real run will, and clocks it. An R-member
ensemble runs R such members, so projected wall ~ R x (single-member wall). Multi-scale (tau, tau/2)
doubles that; we report both single-scale and multi-scale projections.

RUN
  python experiments/timing_probe_ensemble.py                 # d=2 and d=4 at D=64, K=600
  python experiments/timing_probe_ensemble.py --d 2           # just d=2
  python experiments/timing_probe_ensemble.py --K 300         # cheaper probe, then scale the estimate

CHANGELOG
  1.1.1  initial: single disordered-member timing at the D=64 cells + R-member projection table.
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
import robust_readout as RR                     # noqa: E402
import compare_data as CD                       # noqa: E402
import qrc_bestprep_01_matrix as BASE           # noqa: E402
import qr2_rolling as Q2                         # noqa: E402
from qudit_engine import QuditReservoir, QuditParams   # noqa: E402

CELL = {2: (3, 3), 4: (2, 1)}                   # d=2 Q6 D64 ; d=4 Q3 D64
R_GRID = (3, 5, 8)


def _ts(): return time.strftime("%H:%M:%S")
def log(m="", i=0): print(f"[{_ts()}] {'  '*i}{m}", flush=True)
def xai(m, i=1): log(f"XAI> {m}", i)


def time_one_member(ang, d, n_memory, g, tau, K, scored, coupling_seed):
    """Time ONE disordered reservoir member over all scored months (the real per-member work)."""
    k = ang.shape[1]
    p = QuditParams(n_input=k, n_memory=n_memory, d=d, J=qcfg.ISING["J"], h=g, tau=tau,
                    trotter_steps=2, washout=qcfg.WASHOUT, K=K, seed=42,
                    coupling_disorder=True, coupling_seed=coupling_seed)
    eng = QuditReservoir(p); scale = 1.0 / np.pi
    t0 = time.time()
    probe = eng.run((ang[scored[0]] * scale).reshape(1, k), init="zero", apply_washout=False,
                    correlators=True)[-1]
    F = probe.shape[0]
    feats = np.zeros((ang.shape[0], F))
    n = len(scored)
    for c, t in enumerate(scored):
        feats[t] = eng.run((ang[t] * scale).reshape(1, k), init="zero", apply_washout=False,
                           correlators=True)[-1]
        if c == 24:                                          # mid-run ETA after a warm batch
            est = (time.time() - t0) / (c + 1) * n
            log(f"    ... {c+1}/{n} months; single-member est ~{est:.0f}s", 2)
    return time.time() - t0, F


def main():
    ap = argparse.ArgumentParser(description="Discovery timing probe for the ensemble (one member -> R projection).")
    ap.add_argument("--clean-npz", dest="clean_npz", default="data/processed/sp500_clean_v2.npz")
    ap.add_argument("--daily-csv", dest="daily_csv", default=None)
    ap.add_argument("--d", type=int, choices=[2, 4], default=None)
    ap.add_argument("--g", type=float, default=1.5); ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--K", type=int, default=600)
    a = ap.parse_args()

    log("=" * 86); log(f"ENSEMBLE TIMING PROBE  v{__version__}  (one disordered member -> R-member projection)")
    log("=" * 86)
    xai("Times ONE random-coupling reservoir member at D=64, then projects R-member ensemble wall. "
        "We build the full ensemble only once this confirms minutes-range cost on your hardware.", 0)

    d, msg = BASE.load_prep(a.clean_npz, a.daily_csv); log(f"  {msg}", 1)
    if d is None: return 1
    st = BASE.build_split_target(d, qcfg.RIDGE_ALPHAS)
    log(f"  split: train={int(st['trm'].sum())} test={int(st['tem'].sum())}; "
        f"scored months timed per member = {len(st['scored'])}", 1)
    Z = BASE.standardize(st["feats"], st["trm"]); names = st["names"]
    sel, _ = RR.forward_select(Z, st["y_fit"], np.where(st["trm"])[0], qcfg.RIDGE_ALPHAS, max_feats=8)
    log("-" * 86)

    ds = [a.d] if a.d else [2, 4]
    for dd in ds:
        inj_n, mem = CELL[dd]
        ang = Q2.encode_angles(Z[:, list(sel[:inj_n])])
        Q = inj_n + mem; D = dd ** Q
        log(f"d={dd}: Q={Q} D={D} (inject={inj_n}+mem={mem}) g={a.g} tau={a.tau} K={a.K} "
            f"-- timing one disordered member", 1)
        secs, F = time_one_member(ang, dd, mem, a.g, a.tau, a.K, st["scored"], coupling_seed=1000 + dd)
        log(f"  one member: {secs:.0f}s, F={F} features", 1)
        log(f"  PROJECTION (single-scale | multi-scale = 2x):", 1)
        for R in R_GRID:
            ss = R * secs; ms = 2 * R * secs
            log(f"    R={R}: single-scale ~{ss:5.0f}s (~{ss/60:.1f} min) | "
                f"multi-scale ~{ms:5.0f}s (~{ms/60:.1f} min) | ensemble F~{R*F} (x2 multi)", 2)
        log("-" * 86)

    log("READ: pick the largest R whose multi-scale projection stays in the minutes range for the "
        "single-seed scout; the 8-seed pass on the chosen cell is ~8x the single-seed number. "
        "Report these numbers back and we lock the sweep grid before building qrc_bestprep_04_ensemble.py.", 0)
    log("=" * 86)
    return 0


if __name__ == "__main__":
    sys.exit(main())
