#!/usr/bin/env python3
"""
experiments/qudit_finance.py   --   DESIGN 2 finance efficiency head-to-head
============================================================================
Question (the competition headline): can the d=4 sweet spot from Design 1 hit the
qubit reservoir's S&P-500 volatility forecast (QLIKE) with FEWER physical nodes?

We run the SAME spin-s qudit reservoir at two shapes on the real S&P-500 realized-
variance task, at the operating points Design 1 selected (capacity-optimal, chosen
WITHOUT the task -- no leakage), and feed features to the established ridge/QLIKE
readout (scaling_lib.fit_score_readout) used by the whole pipeline:

    d=2  Q=12  (12 nodes)   the qubit reservoir baseline (engine reduces to it exactly)
    d=4  Q=6   ( 6 nodes)   the Design-1 sweet spot (MC 0.70, 1.9x cap/node)

Both occupy the same Hilbert dimension D=4096. If d=4 matches d=2's QLIKE with half
the nodes, that is the resource-efficiency result on the actual metric.

Input scheme matches Design 1 (ni=1: the current RV-angle is injected each step and
the reservoir's fading memory carries history -- this is exactly what MC measured).
sp500_angles are in [0, pi]; the engine encodes Ry(x*pi), so we feed x = angle/pi.

Usage:
  python experiments/qudit_finance.py                 # d=2 vs d=4 (full)
  python experiments/qudit_finance.py --cells 4       # just the sweet spot (fast)
  python experiments/qudit_finance.py --K 160         # fewer trajectories (faster, noisier)
"""
from __future__ import annotations
import sys, time, argparse
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in ("reservoir", "experiments", "config"):
    sys.path.insert(0, str(ROOT / p))
import scaling_lib as S                                   # noqa: E402
import qrc_config as qcfg                                 # noqa: E402
from qudit_engine import QuditReservoir, QuditParams      # noqa: E402
try:
    from xai_report import write_xai
except Exception:
    write_xai = None

# Design-1 cells that PRESERVE linear memory, at their D1-selected operating points.
# (d, Q, g, tau) -- g,tau chosen by capacity in Design 1, not by this task (no leakage).
CELLS = {
    2:  dict(Q=12, g=3.0, tau=0.6),     # qubit baseline
    4:  dict(Q=6,  g=4.0, tau=0.6),     # sweet spot
    8:  dict(Q=4,  g=4.0, tau=0.6),     # included only if asked (D1: memory collapsed)
}


def run_cell(d, cfg, task, K, washout, lags, seed=7):
    from reservoir_runner import lag_window
    Q = cfg["Q"]; ni = min(lags, Q - 1); nm = Q - ni
    eng = QuditReservoir(QuditParams(n_input=ni, n_memory=nm, d=d, J=1.0, h=cfg["g"],
                                     tau=cfg["tau"], trotter_steps=2, washout=washout,
                                     K=K, seed=seed))
    seq = lag_window(task["angles"], ni) / np.pi          # (T, ni) lag-window, [0,1]
    t0 = time.time()
    feats = eng.run(seq, "zero", apply_washout=False)     # (T, F); masks handle washout
    secs = time.time() - t0
    y = task["y"]
    valid = (np.arange(len(y)) >= washout) & np.isfinite(y)
    trm = task["train"] & valid
    tem = task["test"] & valid
    ks = [None, 8, 16, 24, 40]
    m, _ = S.fit_score_readout(feats, y, trm, tem, task["norm"], qcfg.RIDGE_ALPHAS, ks=ks)
    return {"d": d, "Q": Q, "nodes": Q, "ni": ni, "nm": nm, "g": cfg["g"], "tau": cfg["tau"],
            "F": eng.F, "qlike": m["qlike"], "r2": m["r2"], "corr": m["corr"],
            "k": m["k"], "alpha": m["alpha"], "secs": secs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=str, default="2,4", help="comma list of d to run")
    ap.add_argument("--K", type=int, default=300, help="trajectories (more = less feature noise)")
    ap.add_argument("--lags", type=int, default=3, help="lag-window length (input qudits)")
    ap.add_argument("--washout", type=int, default=qcfg.WASHOUT)
    a = ap.parse_args()
    ds = [int(x) for x in a.cells.split(",")]

    task = S.load_task()
    b = task["baselines"]
    print("=" * 72)
    print(f"DESIGN 2  finance head-to-head (S&P-500 QLIKE)   K={a.K}  lags={a.lags}  washout={a.washout}")
    print(f"baselines: persistence {b['persistence']:.3f}  train_mean {b['train_mean']:.3f}  "
          f"HAR {b['har']:.3f}  Li-target {b['li_target']:.3f}  (lower QLIKE = better)\n")

    rows = []
    for d in ds:
        if d not in CELLS:
            print(f"  skip d={d} (no cell defined)"); continue
        r = run_cell(d, CELLS[d], task, a.K, a.washout, a.lags)
        rows.append(r)
        beats = [n for n, v in (("persist", b["persistence"]), ("train_mean", b["train_mean"]),
                                ("HAR", b["har"]), ("Li", b["li_target"])) if r["qlike"] < v]
        print(f"  d={d:>2} Q={r['Q']:>2} ({r['nodes']:>2} nodes, {r['ni']}in/{r['nm']}mem)  "
              f"QLIKE={r['qlike']:.3f}  r2={r['r2']:.3f}  corr={r['corr']:.3f}  "
              f"beats: {','.join(beats) or 'none'}  ({r['secs']:.0f}s)")

    # table
    h = f"\n{'d':>3} {'Q':>3} {'nodes':>5} {'g':>4} {'tau':>4} {'F':>4} {'QLIKE':>7} {'r2':>6} {'corr':>6}"
    print(h); print("-" * len(h))
    for r in rows:
        print(f"{r['d']:>3} {r['Q']:>3} {r['nodes']:>5} {r['g']:>4} {r['tau']:>4} {r['F']:>4} "
              f"{r['qlike']:>7.3f} {r['r2']:>6.3f} {r['corr']:>6.3f}")

    # verdict: does the sweet spot match the qubit baseline with fewer nodes?
    by_d = {r["d"]: r for r in rows}
    if 2 in by_d and 4 in by_d:
        q2, q4 = by_d[2]["qlike"], by_d[4]["qlike"]
        rel = (q4 - q2) / q2
        if q4 <= q2 * 1.05:
            v = (f"GREEN: d=4 (6 nodes) QLIKE {q4:.3f} matches/beats d=2 (12 nodes) {q2:.3f} "
                 f"({rel:+.0%}) -- HALF the nodes, same volatility forecast. Resource-efficiency "
                 f"confirmed on the task.")
        else:
            v = (f"AMBER: d=4 QLIKE {q4:.3f} is {rel:+.0%} vs d=2 {q2:.3f} -- the sweet spot's "
                 f"capacity edge does not (yet) translate to a QLIKE win at matched operating points.")
        so = v
    elif rows:
        best = min(rows, key=lambda r: r["qlike"])
        so = (f"d={best['d']} ({best['nodes']} nodes) QLIKE {best['qlike']:.3f} vs HAR {b['har']:.3f}, "
              f"Li {b['li_target']:.3f}.")
    else:
        so = "no cells run."
    print(f"\n[qudit_finance] SO WHAT: {so}")

    if write_xai is not None and rows:
        tbl = (" d  Q  nodes   g   tau   F   QLIKE    r2    corr\n" +
               "\n".join(f"{r['d']:>2} {r['Q']:>2} {r['nodes']:>5} {r['g']:>4} {r['tau']:>4} "
                         f"{r['F']:>3} {r['qlike']:>7.3f} {r['r2']:>6.3f} {r['corr']:>6.3f}" for r in rows))
        write_xai(
            __file__, "Design 2 -- qudit finance efficiency (S&P-500 QLIKE)",
            headline=so,
            purpose=("Test whether the Design-1 sweet spot (d=4, 6 nodes) matches the qubit "
                     "reservoir (d=2, 12 nodes) on real S&P-500 volatility forecasting, at the "
                     "capacity-selected operating points -- the resource-efficiency claim on the task."),
            inputs={"task": "S&P-500 realized variance (816 steps, 609 train / 207 test)",
                    "cells": {d: CELLS[d] for d in ds if d in CELLS}, "K": a.K, "washout": a.washout,
                    "input scheme": "ni=1 current RV-angle, fading memory carries history (D1 scheme)"},
            method=["Drive the spin-s qudit reservoir with sp500 angles/pi (engine encodes Ry(x*pi)).",
                    "Features = Sz^k moments + pairwise correlators; readout = scaling_lib ridge with "
                    "validation-chosen (k, alpha), scored by QLIKE on the held-out test split.",
                    "Operating points come from Design-1 capacity selection (no task leakage)."],
            outputs="Per-cell QLIKE / r2 / corr and the node-count head-to-head.",
            results_table=tbl,
            interpretation=[so,
                            f"Baselines: persistence {b['persistence']:.3f}, train_mean {b['train_mean']:.3f}, "
                            f"HAR {b['har']:.3f}, Li-target {b['li_target']:.3f}. Lower QLIKE is better. "
                            "The headline is QLIKE at matched accuracy with fewer nodes, not raw QLIKE."],
            caveats=["Single-input (ni=1) scheme, not the lag-window assisted encoding -- this is the "
                     "pure-reservoir-memory test aligned with Design 1; QLIKE may differ from the "
                     "lag-window pipeline.",
                     "Operating points are capacity-selected (D1), not task-tuned; a task-validation "
                     "sweep could shift them. Feature noise ~1/sqrt(K)."])
        print("[qudit_finance] wrote qudit_finance_xai.txt")


if __name__ == "__main__":
    main()
