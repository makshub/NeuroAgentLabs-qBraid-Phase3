#!/usr/bin/env python3
"""
verify_selectonce.py  --  prove the select-once fix is CORRECT, then show it's faster.

Two checks (small + fast, so we verify before scaling):

  PART 1 (correctness, the important one):
    For seed 42, compute the cell two ways and confirm they are BIT-IDENTICAL:
      * end-to-end  _cell(42)            -> selects (g,tau) on seed 42, measures seed 42
      * select-once _final_cell(42, ...) -> measures seed 42 at that same (g,tau)
    They MUST match exactly (same g,tau,MC,C2). If they do, the fixed-point
    measurement is provably the same computation as the old path -- just done once.

  PART 2 (speed):
    Run a full multi-seed cell both ways (select-once vs --reselect-per-seed) and
    report the wall-time speedup, plus the MC mean+/-std from each so you can see
    the numbers are sane. (The two AGGREGATES differ slightly by design: select-once
    measures all seeds at ONE operating point; end-to-end re-picks per seed. The
    error bars are not expected to be identical -- only Part 1 must be exact.)

RUN:
    python verify_selectonce.py                 # Q=4, 8 seeds, 4 workers (~1-3 min)
    python verify_selectonce.py --q 5 --seeds 8 # heavier check
"""
from __future__ import annotations
import os, sys, time, argparse
# pin BLAS in any spawned workers (match the pipeline) BEFORE numpy import
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["D1_BLAS1"] = "1"
import numpy as np
import d1_qudit as Q1

CFG = dict(grid_g=[2.0, 3.0, 4.0, 6.0], grid_tau=[0.40, 0.60], K=200, K_final=300,
           sel_len=200, esp_len=120, final_len=520, kmax=25)


def hms(s): return f"{s:.1f}s" if s < 90 else f"{s/60:.1f}min"
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def part1_correctness(d, Q):
    log("=" * 64)
    log(f"PART 1  correctness: select-once == end-to-end for seed 42 (Q={Q}, serial)")
    log("  computing end-to-end _cell(42) (selects + measures) ...")
    t = time.time()
    r_e2e = Q1._cell(d, Q, CFG, 42, None, 1)
    log(f"    end-to-end: g={r_e2e['g']} tau={r_e2e['tau']} MC={r_e2e['MC']:.6f} "
        f"C2={r_e2e['C2']:.6f}  ({hms(time.time()-t)})")
    log("  computing select-once: pick (g,tau) on seed 42, then _final_cell(42) ...")
    t = time.time()
    val_ss, grid_ss, _d, _t = np.random.SeedSequence(42).spawn(4)
    sel = Q1.select_point(d, Q, CFG["grid_g"], CFG["grid_tau"], CFG["K"], CFG["sel_len"],
                          CFG["esp_len"], CFG["kmax"], seed=val_ss, traj_seed=grid_ss, pool=None)
    if not sel["feasible"]:
        log("    cell is ESP-infeasible at this Q -- pick a smaller Q for the check"); return None
    r_once = Q1._final_cell(d, Q, CFG, 42, sel["g"], sel["tau"], sel["esp"], None, 1)
    log(f"    select-once: g={r_once['g']} tau={r_once['tau']} MC={r_once['MC']:.6f} "
        f"C2={r_once['C2']:.6f}  ({hms(time.time()-t)})")
    same_pt = (r_e2e["g"] == r_once["g"] and r_e2e["tau"] == r_once["tau"])
    dmc = abs(r_e2e["MC"] - r_once["MC"]); dc2 = abs(r_e2e["C2"] - r_once["C2"])
    ok = same_pt and dmc < 1e-9 and dc2 < 1e-9
    log(f"  operating point matches: {same_pt}   |MC diff|={dmc:.2e}  |C2 diff|={dc2:.2e}")
    log(f"  VERDICT: {'PASS -- bit-identical, fix is correct' if ok else 'FAIL -- numbers differ (do NOT scale)'}")
    return ok


def part2_speed(d, Q, n_seeds, W):
    sd = [(Q1.SEED_BASE if hasattr(Q1, "SEED_BASE") else 42) + i for i in range(n_seeds)]
    log("=" * 64)
    log(f"PART 2  speed: full {len(sd)}-seed cell, select-once vs end-to-end (Q={Q}, W={W})")
    log("  running SELECT-ONCE (default) ...")
    t = time.time()
    a_once = Q1.measure_cell(d, Q, {**CFG, "workers": W, "select_once": True}, seeds=sd)
    t_once = time.time() - t
    log(f"    select-once: MC={a_once['MC']:.3f}+/-{a_once.get('MC_std',0):.3f} "
        f"C2={a_once['C2']:.3f}+/-{a_once.get('C2_std',0):.3f}  wall={hms(t_once)}")
    log("  running END-TO-END (--reselect-per-seed) ...")
    t = time.time()
    a_e2e = Q1.measure_cell(d, Q, {**CFG, "workers": W, "select_once": False}, seeds=sd)
    t_e2e = time.time() - t
    log(f"    end-to-end : MC={a_e2e['MC']:.3f}+/-{a_e2e.get('MC_std',0):.3f} "
        f"C2={a_e2e['C2']:.3f}+/-{a_e2e.get('C2_std',0):.3f}  wall={hms(t_e2e)}")
    sp = t_e2e / t_once if t_once else 0
    log(f"  SPEEDUP: {sp:.2f}x  (end-to-end {hms(t_e2e)} -> select-once {hms(t_once)})")
    return t_once, t_e2e, sp, a_once, a_e2e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--q", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--skip-speed", action="store_true", help="run only the correctness check")
    a = ap.parse_args()
    t0 = time.time()
    log(f"VERIFY select-once fix   d={a.d} Q={a.q} seeds={a.seeds} workers={a.workers}")
    ok = part1_correctness(a.d, a.q)
    sp = None
    if not a.skip_speed:
        _, _, sp, _, _ = part2_speed(a.d, a.q, a.seeds, a.workers)
    log("=" * 64)
    log(f"SUMMARY: correctness={'PASS' if ok else 'FAIL/NA'}"
        + (f"   speedup={sp:.2f}x" if sp else "") + f"   total {hms(time.time()-t0)}")
    if ok:
        log("  -> fix is correct. Safe to run the real campaign with select-once (default).")
    else:
        log("  -> DO NOT scale; send me this output and I will debug.")


if __name__ == "__main__":
    main()
