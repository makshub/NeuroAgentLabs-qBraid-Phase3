#!/usr/bin/env python3
"""
d2_qudit.py  --  DESIGN 2 finance efficiency head-to-head (single file)
=======================================================================
Does the Design-1 sweet spot d=4 (6 nodes) match the qubit reservoir d=2 (12
nodes) on real S&P-500 realized-variance (QLIKE)? Both at D=4096, same readout,
lag-window input, operating points from Design-1 (no task leakage).

Backends (same as d1_qudit.py):
  --local        full QLIKE head-to-head, locally (exact engine). The science.
  --qbraidapi    DEFAULT. Drive the finance reservoir on the qBraid QIR device
                 (each qudit = log2(d) qubits, circuits transpiled to u,cx) and
                 check device features match the engine over a window -- the
                 "runs on qBraid" evidence for the finance reservoir.
  --localsim     run that device circuit locally (qiskit) for a free check.

Reuses the d1_qudit reservoir + device machinery (no duplication).

Examples:
  python d2_qudit.py --local                       # d=2 vs d=4 QLIKE (the headline)
  python d2_qudit.py --local --cells 4 --K 160     # sweet spot only, faster
  python d2_qudit.py --local --cells 2,4,8         # include the collapsed cell
  python d2_qudit.py --qbraidapi --d 4 --Q 6       # finance reservoir on qBraid (default)
  python d2_qudit.py --localsim --d 4 --Q 6        # free local sim of that circuit
"""
from __future__ import annotations
import os, sys, time, argparse
import multiprocessing as mp
# Pin BLAS/OpenMP to 1 thread in spawned workers (set before numpy import); the
# parent's serial paths keep full threading. Mirrors d1_qudit's guard because this
# module imports numpy before d1_qudit, so it can't rely on d1's guard alone.
if os.environ.get("D1_BLAS1") == "1":
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_v] = "1"
import builtins as _bi
from pathlib import Path
import numpy as np


def print(*args, **kwargs):                                  # timestamp every echo (standard)
    _bi.print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]", *args, **kwargs)


ROOT = Path(__file__).resolve().parent
for p in (".", "experiments", "config", "reservoir"):
    sys.path.insert(0, str(ROOT / p))
import d1_qudit as Q1                                         # reservoir + device machinery
import scaling_lib as S                                       # finance task + ridge/QLIKE readout
import qrc_config as qcfg                                     # RIDGE_ALPHAS, WASHOUT
from reservoir_runner import lag_window                       # multi-lag encoder
try:
    from xai_report import write_xai
except Exception:
    write_xai = None

# Design-1 cells at their D1-selected (capacity) operating points -- no task leakage.
CELLS = {2: dict(Q=12, g=3.0, tau=0.6),     # qubit baseline
         4: dict(Q=6,  g=4.0, tau=0.6),     # sweet spot
         8: dict(Q=4,  g=4.0, tau=0.6)}     # only if asked (D1: memory collapsed)


# ------------------------------------------------- LOCAL: QLIKE head-to-head --
def qlike_cell(d, cfg, task, K, washout, lags, seed=Q1.SEED_BASE, rich=False):
    Q = cfg["Q"]; ni = min(lags, Q - 1); nm = Q - ni
    eng = Q1.QuditReservoir(Q1.QP(ni, nm, d, h=cfg["g"], tau=cfg["tau"], trotter_steps=2,
                                  washout=washout, K=K, seed=seed, rich=rich))
    seq = lag_window(task["angles"], ni) / np.pi
    t0 = time.time(); feats = eng.run(seq, "zero", apply_washout=False); secs = time.time() - t0
    y = task["y"]; valid = (np.arange(len(y)) >= washout) & np.isfinite(y)
    trm, tem = task["train"] & valid, task["test"] & valid
    m, _ = S.fit_score_readout(feats, y, trm, tem, task["norm"], qcfg.RIDGE_ALPHAS,
                               ks=[None, 8, 16, 24, 40])
    return {"d": d, "Q": Q, "nodes": Q, "ni": ni, "nm": nm, "g": cfg["g"], "tau": cfg["tau"],
            "F": eng.F, "qlike": m["qlike"], "r2": m["r2"], "corr": m["corr"],
            "seed": seed, "secs": secs}


def _qlike_seed_worker(args):
    d, cfg, task, K, washout, lags, seed, rich = args
    return qlike_cell(d, cfg, task, K, washout, lags, seed=seed, rich=rich)


def _agg_qlike(d, rows, n_seeds):
    """Aggregate per-seed finance rows into one cell row with mean/std/SEM/95%-CI.
    D2 has a single random stream (reservoir trajectories); the train/test split is
    fixed, so the only variability across seeds is the stochastic measurement."""
    r0 = rows[0]
    agg = {"d": d, "Q": r0["Q"], "nodes": r0["nodes"], "ni": r0["ni"], "nm": r0["nm"],
           "g": r0["g"], "tau": r0["tau"], "F": r0["F"], "n_seeds": n_seeds,
           "secs": sum(r["secs"] for r in rows)}
    for k in ("qlike", "r2", "corr"):
        mean, std, sem, ci = Q1._seed_stats([r[k] for r in rows])
        agg[k] = mean; agg[k + "_std"] = std; agg[k + "_sem"] = sem; agg[k + "_ci95"] = ci
    return agg


def run_local(a):
    task = S.load_task(); b = task["baselines"]; har = b["har"]
    ds = [int(x) for x in a.cells.split(",") if x.strip()]
    n_seeds = max(1, a.seeds); seeds = [Q1.SEED_BASE + i for i in range(n_seeds)]
    W = a.workers; rich = a.rich
    print("=" * 72)
    sd = (f"  seeds={seeds[0]}-{seeds[-1]} (N={n_seeds})" if n_seeds > 1 else f"  seed={seeds[0]}")
    print(f"DESIGN 2 LOCAL  S&P-500 QLIKE  K={a.K} lags={a.lags} washout={a.washout}{sd}"
          f"{'  rich-readout' if rich else ''}")
    print(f"baselines: persistence {b['persistence']:.3f}  train_mean {b['train_mean']:.3f}  "
          f"HAR {har:.3f}  Li-target {b['li_target']:.3f}  (lower QLIKE = better; * = 95% CI below)")
    cells = [d for d in ds if d in CELLS]
    for d in ds:
        if d not in CELLS: print(f"  skip d={d} (no cell defined)")
    jobs = [(d, CELLS[d], task, a.K, a.washout, a.lags, s, rich) for d in cells for s in seeds]
    if W > 1 and len(jobs) > 1:
        os.environ["D1_BLAS1"] = "1"
        with mp.get_context("spawn").Pool(min(W, len(jobs))) as pool:
            allrows = pool.map(_qlike_seed_worker, jobs)
    else:
        allrows = [_qlike_seed_worker(j) for j in jobs]
    rows = []
    for d in cells:
        agg = _agg_qlike(d, [r for r in allrows if r["d"] == d], n_seeds); rows.append(agg)
        upper = agg["qlike"] + agg["qlike_ci95"]   # upper 95% CI bound (QLIKE: lower=better)
        sigok = n_seeds > 1

        def status(base):
            if sigok and upper < base: return "sig"
            return "mean" if agg["qlike"] < base else "no"
        beats = [f"{n}{'*' if status(v) == 'sig' else ''}"
                 for n, v in (("persist", b["persistence"]), ("train_mean", b["train_mean"]),
                              ("HAR", har), ("Li", b["li_target"])) if status(v) != "no"]
        ql = f"{agg['qlike']:.3f}+/-{agg['qlike_std']:.3f}" if n_seeds > 1 else f"{agg['qlike']:.3f}"
        co = f"{agg['corr']:.3f}+/-{agg['corr_std']:.3f}" if n_seeds > 1 else f"{agg['corr']:.3f}"
        print(f"  d={d:>2} Q={agg['Q']:>2} ({agg['nodes']:>2} nodes, {agg['ni']}in/{agg['nm']}mem)  "
              f"QLIKE={ql}  corr={co}  beats: {','.join(beats) or 'none'}  ({agg['secs']:.0f}s)")
    # table
    if n_seeds > 1:
        head = (f"{'d':>3} {'Q':>3} {'nodes':>5} {'g':>4} {'tau':>4} {'F':>4} "
                f"{'QLIKE (mean+/-std)':>22} {'95%CI+/-':>9} {'corr':>16}")
        tbl = head + "\n" + "\n".join(
            f"{r['d']:>3} {r['Q']:>3} {r['nodes']:>5} {r['g']:>4} {r['tau']:>4} {r['F']:>4} "
            + f"{r['qlike']:.3f}+/-{r['qlike_std']:.3f}".rjust(22)
            + f"{r['qlike_ci95']:>9.3f} "
            + f"{r['corr']:.3f}+/-{r['corr_std']:.3f}".rjust(16) for r in rows)
    else:
        head = (f"{'d':>3} {'Q':>3} {'nodes':>5} {'g':>4} {'tau':>4} {'F':>4} {'QLIKE':>7} {'corr':>6}")
        tbl = head + "\n" + "\n".join(
            f"{r['d']:>3} {r['Q']:>3} {r['nodes']:>5} {r['g']:>4} {r['tau']:>4} {r['F']:>4} "
            f"{r['qlike']:>7.3f} {r['corr']:>6.3f}" for r in rows)
    print("\n" + tbl)
    # verdict with significance
    by = {r["d"]: r for r in rows}
    if rows:
        best = min(rows, key=lambda r: r["qlike"]); up = best["qlike"] + best["qlike_ci95"]
        vs = ("significantly BEATS HAR-RV (95% CI below HAR)" if (n_seeds > 1 and up < har) else
              "beats HAR-RV on the mean but CI overlaps it" if (n_seeds > 1 and best["qlike"] < har) else
              "beats HAR-RV on the mean (single seed -- no CI)" if best["qlike"] < har else
              "does NOT beat HAR-RV")
        cis = f" (95% CI +/-{best['qlike_ci95']:.3f})" if n_seeds > 1 else ""
        so = (f"best: d={best['d']} ({best['nodes']} nodes) QLIKE={best['qlike']:.3f}{cis} "
              f"vs HAR {har:.3f} -- {vs}.")
        if 2 in by and 4 in by:
            q2, q4 = by[2], by[4]
            sep = (q4["qlike"] + q4["qlike_ci95"] < q2["qlike"] - q2["qlike_ci95"] or
                   q2["qlike"] + q2["qlike_ci95"] < q4["qlike"] - q4["qlike_ci95"])
            cmp = "beats" if q4["qlike"] < q2["qlike"] else "is beaten by"
            so += (f" d=4 (6 nodes) {cmp} d=2 (12 nodes) on QLIKE "
                   f"({q4['qlike']:.3f} vs {q2['qlike']:.3f}; "
                   f"{'significant' if sep else 'within error bars'}).")
    else:
        so = "no cells run."
    print(f"\n[d2_qudit] SO WHAT: {so}")
    if write_xai is not None and rows:
        write_xai(str(Path(__file__)), "Design 2 -- qudit finance efficiency (S&P-500 QLIKE)",
                  headline=so, purpose="Does the d=4 sweet spot match/beat d=2 and HAR-RV on QLIKE?",
                  inputs={"cells": {d: CELLS[d] for d in cells}, "K": a.K, "lags": a.lags,
                          "seeds": f"{seeds[0]}-{seeds[-1]}", "rich": rich},
                  method="Drive reservoir with sp500 lag-window; ridge readout; QLIKE on test; "
                         f"{n_seeds} seeds (contiguous from {Q1.SEED_BASE}); mean/std/95%-CI (Student t).",
                  outputs="per-cell QLIKE table + significance verdict vs HAR-RV", results_table=tbl,
                  interpretation=[so, f"baselines: persistence {b['persistence']:.3f}, "
                                  f"train_mean {b['train_mean']:.3f}, HAR {har:.3f}, Li {b['li_target']:.3f}."])
        print("[d2_qudit] wrote d2_qudit_xai.txt")


# ------------------------------------- QBRAIDAPI/LOCALSIM: device on finance --
def run_device(a, on_device):
    if not (a.d and a.Q):
        print("device run needs --d and --Q (e.g. --d 4 --Q 6)"); return
    d, Q = a.d, a.Q; cfg = CELLS.get(d, dict(Q=Q, g=a.g, tau=a.tau))
    g, tau = cfg["g"], cfg["tau"]; S_tr = a.S
    ni = min(a.lags, Q - 1); m = Q1._m(d); N = m * Q
    task = S.load_task()
    print("=" * 72)
    print(f"DESIGN 2 {'QBRAID' if on_device else 'LOCALSIM'}  finance reservoir  d={d} Q={Q} "
          f"-> N={N} qubits  g={g} tau={tau}  lags={ni}  L={a.L} W={a.W}")
    inp = lag_window(task["angles"], ni)[: a.L + a.W] / np.pi      # real finance lag-window
    eng = Q1.QuditReservoir(Q1.QP(ni, Q - ni, d, h=g, tau=tau, trotter_steps=S_tr, washout=0, K=a.Kref))
    f_eng = eng.run(inp, "zero", apply_washout=False)
    read_pos = list(range(a.L, a.L + a.W))
    if on_device and a.shots > 2000:
        print(f"  shots {a.shots}>2000; clamping"); a.shots = 2000
    circuits, group = [], []
    for k, p in enumerate(read_pos):
        qc, _, _ = Q1.build_circuit(inp[:p + 1], d, Q, ni, 1.0, g, tau, S_tr, measure=True, to_basis=True)
        for _ in range(a.reps): circuits.append(qc); group.append(k)
    print(f"  built {a.W}x{a.reps}={len(circuits)} circuits (transpiled to u,cx); shots={a.shots}")
    deepest = max(circuits, key=lambda c: c.depth()); dg = sum(deepest.count_ops().values())
    print(f"  deepest circuit: depth={deepest.depth()} gates={dg} (2q={deepest.count_ops().get('cx',0)})")
    if on_device and dg > 4000:
        print("  NOTE: large circuit -> slow qBraid submit. Reduce with smaller --L/--W or --S 1.")
    if not on_device:
        from qiskit.quantum_info import DensityMatrix
        raw = [DensityMatrix.from_instruction(qc.remove_final_measurements(inplace=False)
                                              ).sample_counts(a.shots, qargs=range(N)) for qc in circuits]
        src = "local qiskit sim"
    else:
        import json
        from qbraid.runtime import QbraidProvider
        import qbraid.runtime as qrt
        dev = QbraidProvider().get_device(Q1.DEVICE)
        ids_file = "d2_qudit_jobids.json"
        if a.resume and Path(ids_file).exists():
            ids = json.loads(Path(ids_file).read_text())["ids"]
            print(f"  resuming {len(ids)} jobs"); jobs = [qrt.load_job(i) for i in ids]
        else:
            t0 = time.time(); jb = dev.run(circuits, shots=a.shots)
            jobs = list(jb) if isinstance(jb, (list, tuple)) else [jb]
            Path(ids_file).write_text(json.dumps({"ids": [getattr(j, "id", None) for j in jobs],
                                                  "d": d, "Q": Q, "read_pos": read_pos}, indent=2))
            print(f"  submitted in {time.time()-t0:.1f}s; ids -> {ids_file}")
        t0 = time.time(); raw = Q1.collect_with_progress(jobs, ids_file)
        print(f"  collected in {time.time()-t0:.1f}s"); src = Q1.DEVICE

    def merge(ds):
        o = {}
        for dd in ds:
            for kk, vv in dd.items(): o[kk] = o.get(kk, 0) + vv
        return o
    counts = [merge([raw[i] for i in range(len(raw)) if group[i] == k]) for k in range(a.W)]
    print(f"\n  step  max|dev-eng|   corr(dev,eng)")
    errs, corrs = [], []
    for k, p in enumerate(read_pos):
        fd = Q1.counts_to_features(counts[k], d, Q, m, big_endian=on_device); fe = f_eng[p]
        e = float(np.abs(fd - fe).max()); c = float(np.corrcoef(fd, fe)[0, 1])
        errs.append(e); corrs.append(c); print(f"  {p:>4}  {e:>11.4f}   {c:>13.4f}")
    me, mc = float(np.mean(errs)), float(np.mean(corrs))
    noise = 1 / np.sqrt(a.shots * a.reps) + 1 / np.sqrt(a.Kref); ok = me < 6 * noise and mc > 0.98
    so = (f"{src}: finance reservoir d={d} Q={Q} ({N} qubits) features "
          f"{'MATCH' if ok else 'DIFFER from'} the engine -- mean max-err {me:.4f} "
          f"(noise ~{noise:.4f}), corr {mc:.4f}. Full QLIKE head-to-head: run --local.")
    print(f"\n[d2_qudit] SO WHAT: {so}")


# ------------------------------------------------------------------- main -----
def main():
    ap = argparse.ArgumentParser(description="Design 2 finance (local QLIKE OR qBraid device)")
    ap.add_argument("--local", action="store_true", help="full QLIKE head-to-head, local")
    ap.add_argument("--qbraidapi", action="store_true", help="finance reservoir on qBraid (DEFAULT)")
    ap.add_argument("--localsim", action="store_true", help="run the device circuit locally (qiskit)")
    ap.add_argument("--cells", type=str, default="2,4", help="local: which d (e.g. 2,4 or 2,4,8)")
    ap.add_argument("--K", type=int, default=300); ap.add_argument("--lags", type=int, default=3)
    ap.add_argument("--washout", type=int, default=qcfg.WASHOUT)
    ap.add_argument("--d", type=int, default=0); ap.add_argument("--Q", type=int, default=0)
    ap.add_argument("--g", type=float, default=4.0); ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--S", type=int, default=2); ap.add_argument("--L", type=int, default=6)
    ap.add_argument("--W", type=int, default=2); ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--reps", type=int, default=1); ap.add_argument("--Kref", type=int, default=4000)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seeds", type=int, default=1, help="N seeds, contiguous from 42 (8 for campaigns); reports QLIKE/corr mean/std/95%-CI")
    ap.add_argument("--workers", type=int, default=1, help="parallel workers (across cell x seed jobs)")
    ap.add_argument("--rich", action="store_true", help="rich cross-moment readout <Sz_i^a Sz_j^b>")
    a = ap.parse_args()
    if a.local:
        run_local(a)
    elif a.localsim:
        run_device(a, on_device=False)
    else:
        run_device(a, on_device=True)               # qBraid is the DEFAULT
    print("done")


if __name__ == "__main__":
    main()
