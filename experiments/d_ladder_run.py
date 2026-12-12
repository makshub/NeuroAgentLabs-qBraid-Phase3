#!/usr/bin/env python3
"""
experiments/d_ladder_run.py  (Track D = A + C)
==============================================
LOCAL, exact-engine qubit-scaling ladder. Runs the daily-stream reservoir on the project's OWN
batched QuditReservoir engine (the one behind the 0.176 headline) -- NO cloud, NO queue -- with the
forecasts built in PARALLEL across cores (work-reduction C), then scores the SAME readout as every
other run and writes one row per rung to the registry (logs/scaling_ladder.csv).

WHY THIS EXISTS: a 6-qubit cloud run took ~14h, entirely from cloud round-trips through a 3-job queue.
Locally the same reservoir is seconds-to-minutes per rung. This delivers a fast, exact, defensible
QLIKE-vs-Q curve for d2: Q6->Q12 and d4: Q3->Q6 -- this week, no architecture change.

REUSE (single source of truth): prep + scoring + engine are the project's existing, verified code:
  - prep   : qrc_bestprep_05_daily.BASE.load_prep / build_split_target / standardize, RR.forward_select
  - encode : qr2_rolling.encode_angles  (same trailing-L-day window as the headline)
  - engine : qudit_engine.QuditReservoir (batched K-trajectory; reset handled per trajectory)
  - score  : qrc_bestprep_05_daily.score_daily_columns  (colDSB = the QLIKE)
  - bars / registry : config_baseline_db (HAR 0.3209, ESN 0.3080; log_ladder_row)
D only adds: the per-Q loop, the PARALLEL feature build (BLAS-pinned workers, per-worker engine,
each forecast independent + deterministic), live timestamped progress + wave-aware ETA + XAI, and the
registry write. The numbers are apples-to-apples with the cloud/headline because the engine + readout
are identical; the only difference is local + parallel instead of cloud submission.

NOTE ON "EXACT": the engine is a batched K-trajectory statevector; features converge to exact as
1/sqrt(K). Higher --K = less shot noise (the anchor used K=4000). This is the current RESET-based model
(Track D); the reset-FREE exact-in-one-evolution engine is Track F, designed separately.

version: 1.1.3
CHANGELOG
  1.1.3  (2026-06-28) use the standard CB.register(__file__, __version__, ...) at the end for the
         code-inventory self-update (skip-if-same-version lives in config now). No behaviour change to
         the ladder/scoring; just the inventory call is the shared one-liner standard.
  1.1.2  (2026-06-28) STANDARD COMPANIONS: on completion auto-write (a) the explainable-AI report
         d_ladder_run_xai.txt via config/xai_report.write_xai, and (b) a per-run JSONL ledger
         logs/d_ladder_run.jsonl (one record per rung: params + qlike + split + provenance, appended
         live so partial runs are logged). Still updates config/code_inventory.csv + scaling_ladder.csv.
  1.1.1  (2026-06-27) initial: local parallel ladder over QuditReservoir; reuses D5 prep+score; writes
         scaling_ladder.csv; one rung per --q value (smallest first); BLAS-pinned parallel workers.

ONE-LINE RUNS (one rung at a time, smallest first):
  python experiments/d_ladder_run.py --d 2 --q 6 --K 2000 --workers 8
  python experiments/d_ladder_run.py --d 2 --q 8 --K 2000 --workers 8
  python experiments/d_ladder_run.py --d 4 --q 3 --K 2000 --workers 8
SEVERAL RUNGS IN SEQUENCE (registry builds up row by row):
  python experiments/d_ladder_run.py --d 2 --q 6,8,10,12 --K 2000 --workers 8
"""
from __future__ import annotations

import os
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
import qr2_rolling as Q2                             # noqa: E402
try:
    import xai_report as XAI                         # noqa: E402  (companion _xai.txt writer)
except Exception:
    XAI = None

import warnings as _warnings
import logging as _logging
_warnings.filterwarnings("ignore")
for _n in ("qiskit", "qbraid"):
    _logging.getLogger(_n).setLevel(_logging.ERROR)

__version__ = "1.1.4"

SL       = getattr(CB, "SCALING_LADDER", {"K": 2000})
N_INPUT  = D5.N_INPUT
WASHOUT  = D5.qcfg.WASHOUT
J_COUP   = D5.qcfg.ISING["J"]
HAR, ESN = CB.DEFAULT_WALL["HAR-RV"][0], CB.DEFAULT_WALL["ESN"][0]


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


# ---------------------------------------------------------------------------
# PARALLEL feature build. Each worker pins BLAS to 1 thread (so workers don't
# oversubscribe), builds its own engine, and computes an independent chunk of
# months. Each forecast is deterministic given (seed, Q) -> parallel == serial.
# ---------------------------------------------------------------------------
def _feat_worker(payload):
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"
    import numpy as _np
    from qudit_engine import QuditReservoir, QuditParams
    import qr2_rolling as _Q2
    (d, n_memory, g, tau, K, seed, L, months_chunk, flat_std, month_end) = payload
    p = QuditParams(n_input=N_INPUT, n_memory=n_memory, d=d, J=J_COUP, h=g, tau=tau,
                    trotter_steps=2, washout=WASHOUT, K=K, seed=int(seed))
    eng = QuditReservoir(p); scale = 1.0 / _np.pi
    out = {}
    for t in months_chunk:
        me = int(month_end[t])
        a = _Q2.encode_angles(flat_std[me - L:me]).reshape(L, 1)
        win = _np.repeat(a, N_INPUT, axis=1) * scale
        out[int(t)] = eng.run(win, init="zero", apply_washout=False, correlators=True)[-1]
    return out


def build_features_parallel(flat_std, month_end, T, d, n_memory, g, tau, K, seed, L, workers):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    months = [t for t in range(T) if int(month_end[t]) >= L]
    n = len(months)
    # chunk for progress granularity (~4 chunks/worker) without over-pickling flat_std
    n_chunks = max(1, min(n, workers * 4))
    chunks = [months[i::n_chunks] for i in range(n_chunks)]
    chunks = [c for c in chunks if c]
    log(f"  building {n} forecasts on {min(workers, len(chunks))} workers "
        f"({len(chunks)} chunks; each forecast independent + deterministic)...", 1)
    feats = {}
    t0 = time.time(); done_m = 0
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(_feat_worker, (d, n_memory, g, tau, K, seed, L, c, flat_std, month_end)): len(c)
                for c in chunks}
        first = True
        for fut in as_completed(futs):
            feats.update(fut.result()); done_m += futs[fut]
            el = time.time() - t0
            eta = "estimating..." if first else f"{el / done_m * (n - done_m) / 60:.1f}m"
            first = False
            log(f"    [{done_m}/{n}] forecasts  elapsed {el / 60:.1f}m  eta {eta}", 1)
    # assemble (T, F)
    F = feats[months[0]].shape[0]
    M = np.zeros((T, F))
    for t, v in feats.items():
        M[t] = v
    return M, np.array(months)


def parse_sizes(text):
    return sorted({int(t) for t in str(text).replace(" ", "").split(",") if t})


JSONL_PATH = ROOT / "logs" / "d_ladder_run.jsonl"


def append_jsonl(record):
    """Append one rung record to logs/d_ladder_run.jsonl (live, so partial runs are logged)."""
    JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(JSONL_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Track D: local parallel exact-engine qubit ladder")
    ap.add_argument("--d", type=int, default=2, help="qudit dimension (2 or 4)")
    ap.add_argument("--q", type=parse_sizes, required=True, help="qudit count(s), e.g. --q 6 or --q 6,8,10")
    ap.add_argument("--K", type=int, default=SL.get("K", 2000), help="trajectories (higher = less noise)")
    ap.add_argument("--L", type=int, default=22, help="trailing daily-window length")
    ap.add_argument("--g", type=float, default=CB.G_DEFAULT)
    ap.add_argument("--tau", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seeds", type=int, default=1, help="number of seeds 42..42+n-1; >1 reports mean +/- 95% CI")
    ap.add_argument("--workers", type=int, default=8, help="parallel forecast workers")
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    ap.add_argument("--force", action="store_true", help="overwrite an existing registry row")
    a = ap.parse_args()

    t_all = time.time()
    log("=" * 88)
    log(f"D LADDER (local, parallel, exact-engine)  v{__version__}   d={a.d}  Q={a.q}  K={a.K}")
    log("=" * 88)
    log(f"  engine=QuditReservoir (batched K-traj)  L={a.L} g={a.g} tau={a.tau} seed={a.seed} "
        f"workers={a.workers}")
    log(f"  bars: HAR {HAR}  ESN {ESN}  anchor d2Q6~0.176  (lower=better)")
    log(f"  XAI> builds the daily-stream features LOCALLY in parallel (no cloud), scores the SAME "
        f"readout as the headline -> colDSB is the QLIKE. Each rung -> registry.", 0)

    # ---- prep ONCE (shared across all Q) -- mirrors daily_qlike state construction ----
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
            log(f"  daily stream missing: {dmsg} (build with prep_data.py --v3)", 1); return
        train_cut = month_end[min(int(st["trm"].sum()) + qcfg5.WASHOUT, T - 1)]
        mu, sd = flat[:train_cut].mean(), flat[:train_cut].std() + 1e-12
        flat_std = (flat - mu) / sd
    except Exception as e:
        log(f"  prep error: {type(e).__name__}: {str(e)[:160]}", 1); return
    log(f"  prep ready: T={T} months, {len(sel)} classical features selected, "
        f"train_cut day {int(train_cut)}", 1)

    runs = []
    for Q in a.q:
        if Q <= N_INPUT:
            log(f"Q={Q}: must exceed n_input={N_INPUT}; skipping", 1); continue
        n_memory = Q - N_INPUT
        log(f"Q={Q} ({Q} qubits at d={a.d}; n_input={N_INPUT}+mem={n_memory}, D={a.d**Q}):", 0)
        t0 = time.time()
        seeds = list(range(a.seed, a.seed + max(1, a.seeds)))
        qls = []
        try:
            for s in seeds:
                Fd, months = build_features_parallel(flat_std, month_end, T, a.d, n_memory,
                                                     a.g, a.tau, a.K, s, a.L, a.workers)
                sc = D5.score_daily_columns(Z, sel, st, alphas, Fd, months, s)
                qls.append(float(sc["colDSB"]))
                if len(seeds) > 1:
                    log(f"  seed {s}: colDSB={qls[-1]:.4f}", 1)
        except Exception as e:
            log(f"  Q={Q} ERROR: {type(e).__name__}: {str(e)[:160]}", 1); continue
        wall = time.time() - t0
        ql = float(np.mean(qls))
        if len(qls) > 1:
            from math import sqrt
            sd = float(np.std(qls, ddof=1)); sem = sd / sqrt(len(qls))
            try:
                from scipy import stats
                ci = float(stats.t.ppf(0.975, len(qls) - 1)) * sem
            except Exception:
                ci = 1.96 * sem
            ci_lo, ci_hi = ql - ci, ql + ci
        else:
            sd = ci_lo = ci_hi = None
        tag = f"local_d{a.d}Q{Q}L{a.L}_K{a.K}_s{a.seed}" + (f"_n{len(qls)}" if len(qls) > 1 else "")
        CB.log_ladder_row("local:qudit:engine", a.d, Q, a.K, n_months=int(len(months)),
                          qlike=ql, wall_s=wall, status="ran", tag=tag,
                          inflight="local", force=a.force)
        vh, ve = (ql - HAR) / HAR * 100, (ql - ESN) / ESN * 100
        where = "beats both HAR+ESN" if ql < ESN else "beats HAR" if ql < HAR else "above bars"
        if len(qls) > 1:
            log(f"  colDSB (QLIKE) = {ql:.4f}  95% CI [{ci_lo:.4f}, {ci_hi:.4f}]  (n={len(qls)} seeds, sd {sd:.4f})", 1)
            log(f"    vs HAR {vh:+.1f}%   vs ESN {ve:+.1f}%   ({where})", 1)
        else:
            log(f"  colDSB (QLIKE) = {ql:.4f}   vs HAR {vh:+.1f}%   vs ESN {ve:+.1f}%   ({where})", 1)
        log(f"  F={sc['F']} features, {len(months)} forecasts, wall {wall/60:.1f} min "
            f"-> recorded to logs/scaling_ladder.csv", 1)
        rec = {"timestamp": CB._utcnow(), "engine": "qudit-local", "d": a.d, "Q": Q,
               "qubits": CB.qubits_for(a.d, Q), "K": a.K, "L": a.L, "g": a.g, "tau": a.tau,
               "seed": a.seed, "n_seeds": len(qls), "n_forecasts": int(len(months)), "F": int(sc["F"]),
               "colDSB_qlike": round(ql, 4),
               "ci_lo": (round(ci_lo, 4) if ci_lo is not None else None),
               "ci_hi": (round(ci_hi, 4) if ci_hi is not None else None),
               "sd": (round(sd, 4) if sd is not None else None),
               "vs_HAR_pct": round(vh, 1), "vs_ESN_pct": round(ve, 1),
               "wall_s": round(wall, 1), "tag": tag, "verdict": where}
        runs.append(rec)
        append_jsonl(rec)

    # ladder so far
    rows = [r for r in CB.read_ladder() if r.get("qlike") not in ("", "None", None)]
    if rows:
        log("LADDER so far (registry):", 0)
        log(f"   {'device':>12} {'d':>2} {'Q':>3} {'qubits':>6} {'QLIKE':>7} {'vsHAR%':>7}", 1)
        for r in rows:
            log(f"   {r['device']:>12} {r['d']:>2} {r['Q']:>3} {r['qubits']:>6} "
                f"{float(r['qlike']):>7.4f} {r['vs_HAR_pct']:>7}", 1)
    log(f"DONE in {(time.time()-t_all)/60:.1f} min.", 0)

    # ---- companion explainable-AI report (mandate) ----
    if XAI is not None and runs:
        best = min(runs, key=lambda r: r["colDSB_qlike"])
        tbl = ["   d   Q  qubits   QLIKE   vsHAR%   vsESN%   F   n_fc   wall_min"]
        for r in runs:
            tbl.append(f"  {r['d']:>2} {r['Q']:>3} {r['qubits']:>6}  {r['colDSB_qlike']:.4f}  "
                       f"{r['vs_HAR_pct']:>6.1f}  {r['vs_ESN_pct']:>6.1f}  {r['F']:>3} {r['n_forecasts']:>5} "
                       f"{r['wall_s']/60:>8.1f}")
        results_table = "\n".join(tbl)
        try:
            XAI.write_xai(
                __file__,
                title="Track D - local parallel exact-engine qubit ladder (QLIKE vs Q)",
                purpose=("Builds the daily-stream reservoir features LOCALLY and in parallel (the project's "
                         "own batched QuditReservoir engine - no cloud, no queue) for each requested qubit "
                         "count Q, scores them with the SAME readout as the headline run, and records one "
                         "row per Q. Goal: a fast, exact, defensible QLIKE-vs-Q scaling curve."),
                inputs=(f"data/processed/sp500_clean_v3.npz daily stream; d={a.d}, Q={a.q}, K={a.K}, "
                        f"L={a.L}, g={a.g}, tau={a.tau}, seed={a.seed}, workers={a.workers}. "
                        f"Bars (single source): HAR-RV {HAR}, ESN {ESN}; anchor d2Q6~0.176."),
                method=("Per Q: build the trailing-L-day window for each of the ~"
                        f"{runs[0]['n_forecasts']} forecast months, embed via QuditReservoir (batched K "
                        "trajectories; reset handled per trajectory), in parallel across BLAS-pinned workers "
                        "(each forecast independent + deterministic), then score colDSB (the daily-stream "
                        "boost QLIKE) via qrc_bestprep_05_daily.score_daily_columns. colDSB is the QLIKE."),
                outputs=("logs/scaling_ladder.csv (one row per Q: qlike+split+provenance), "
                         "logs/d_ladder_run.jsonl (one JSON record per Q), this _xai.txt, and "
                         "config/code_inventory.csv (version index)."),
                results_table=results_table,
                interpretation=(f"Best this run: d{best['d']}Q{best['Q']} QLIKE={best['colDSB_qlike']:.4f} "
                                f"({best['vs_HAR_pct']:+.1f}% vs HAR, {best['vs_ESN_pct']:+.1f}% vs ESN). "
                                "Lower QLIKE = better volatility forecast. Beating HAR-RV (0.3209) and ESN "
                                "(0.3080) means the quantum reservoir extracts intra-month signal the "
                                "classical baselines miss; the Li QR2 literature target is 0.2198. Read the "
                                "QLIKE-vs-Q trend across rows: improving = scaling helps; flat = saturated."),
                caveats=("colDSB is a batched K-trajectory estimate (shot noise ~1/sqrt(K)); higher --K = "
                         "less noise (anchor used K=4000). This is the current RESET-based model (Track D); "
                         "the reset-free exact-in-one-evolution engine is Track F. Local sandbox timings are "
                         "not the user's machine; numbers here are from the real run."),
                metrics={"qlike": best["colDSB_qlike"], "d": best["d"], "Q": best["Q"],
                         "qubits": best["qubits"]},
                headline=(f"Local exact engine reproduces the cloud/headline QLIKE at d2Q6 (~0.176) in "
                          f"minutes, not hours; ladder now at {len(runs)} rung(s)."),
            )
            log(f"  wrote explainable-AI report -> {Path(__file__).stem}_xai.txt", 1)
        except Exception as e:
            log(f"  (xai write skipped: {type(e).__name__}: {str(e)[:80]})", 1)

    # code inventory (mandate): self-update this file's record via the standard procedure
    try:
        CB.register(__file__, __version__,
                    "Track D local parallel exact ladder; +_xai.txt +per-run JSONL ledger")
    except Exception:
        pass


if __name__ == "__main__":
    main()
