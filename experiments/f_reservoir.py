#!/usr/bin/env python3
"""
experiments/f_reservoir.py  (Track F = reset-free reservoir, the deep unlock)
=============================================================================
The current reservoir RESETS the input qudits every day, which makes the state MIXED and forces the
simulator to average over K trajectories (the 2000x cost behind the slow scaling). Track F removes the
reset: the daily scalar is injected as a UNITARY rotation Ry(inj_scale * x_t) on a subset of qudits,
WITHOUT resetting, so the state stays PURE and a SINGLE exact evolution yields the features (no K, no
shot noise). The reservoir features here are diagonal moments (probs @ FV.T), so one pure state gives
them EXACTLY -- this is why reset-free is both faster and exact.

Why F matters: one exact evolution per forecast instead of K=2000 -> Q12 in seconds, Q16 ~minutes,
Q20 ~30 min locally; and the pure state keeps the MPS bond bounded for the later scaling engine.

MAKE-OR-BREAK QUESTION (this file answers it): does the reset-free reservoir still beat HAR-RV (0.3209)
at Q6? F1 introduces a continuous knob -- the injection strength inj_scale (echo-state balance: too
large washes out memory, too small barely registers). We sweep it and score QLIKE vs HAR. If some
inj_scale matches/beats the reset model's QLIKE, F is proven and carries up the ladder; if it cannot
beat HAR at any setting, the reset was load-bearing -- learned cheaply at Q6.

REUSE (faithful physics, single source): the SAME Trotter operators (zz_phase, transverse Tg), the SAME
readout FV, the SAME encode gate, and the SAME prep + scoring + readout as every other run -- only the
step loop changes (inject-without-reset, one pure state, exact readout). prep+score = D5; readout =
scaling_lib (via D5.score_daily_columns); bars + registry + XAI + inventory = config_baseline_db.

version: 1.1.2
CHANGELOG
  1.1.2  (2026-06-28) add --select-inj: pick inj_scale on a held-out causal VALIDATION slice
         (last --val-months train months), then report the TEST QLIKE only at that value -- no
         test-set tuning (Cawley & Talbot 2010). Sweep table shows val vs test side by side.
  1.1.1  (2026-06-28) initial: reset-free EXACT reservoir (single pure state, no K). F1 data-uploading
         Ry(inj_scale * x_t) on a subset, no reset. Sweeps inj_scale, scores QLIKE vs HAR, writes the
         full sweep to logs/f_reservoir.jsonl + the best per (d,Q) to the registry; _xai.txt; inventory.

ONE-LINE RUNS (reset-free is fast -- the inj_scale sweep is cheap):
  make-or-break at Q6, sweep the injection strength:
    python experiments/f_reservoir.py --d 2 --q 6 --inj-scale 0.5,0.75,1.0,1.5,2.0 --workers 8
  single setting:
    python experiments/f_reservoir.py --d 2 --q 6 --inj-scale 1.0 --workers 8
  inject on ALL qudits instead of just the input ones:
    python experiments/f_reservoir.py --d 2 --q 6 --inj-scale 1.0 --inj all --workers 8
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
    import xai_report as XAI                         # noqa: E402
except Exception:
    XAI = None

import warnings as _warnings
import logging as _logging
_warnings.filterwarnings("ignore")
for _n in ("qiskit", "qbraid"):
    _logging.getLogger(_n).setLevel(_logging.ERROR)

__version__ = "1.1.2"

N_INPUT  = D5.N_INPUT
WASHOUT  = D5.qcfg.WASHOUT
J_COUP   = D5.qcfg.ISING["J"]
HAR, ESN = CB.DEFAULT_WALL["HAR-RV"][0], CB.DEFAULT_WALL["ESN"][0]
JSONL_PATH = ROOT / "logs" / "f_reservoir.jsonl"


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


def append_jsonl(record):
    JSONL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(JSONL_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


# ---------------------------------------------------------------------------
# RESET-FREE EXACT FEATURES. One pure state, inject Ry(inj_scale*x_t) on inj_qudits
# each step (NO reset), evolve the SAME Trotter as QuditReservoir, read EXACT
# diagonal-moment features (probs @ FV.T) at the last step. K is irrelevant (=1).
# ---------------------------------------------------------------------------
def resetfree_last_features(eng, x_seq, inj_scale, inj_qudits):
    """eng = a built QuditReservoir (we borrow its operators). x_seq = (L,) windowed scalars."""
    from qudit_engine import _apply_1q_batch
    from qudit_ops import encode_gate
    d, Q, D, steps = eng.d, eng.Q, eng.D, eng.steps
    psi = np.zeros((1, D), dtype=complex); psi[0, 0] = 1.0     # |0...0>, single pure state
    for t in range(len(x_seq)):
        G = encode_gate(d, float(inj_scale * x_seq[t]))        # Ry(inj_scale * x_t * pi) -- NO reset
        for q in inj_qudits:
            psi = _apply_1q_batch(psi, q, G, Q, d)
        for _ in range(steps):                                  # SAME Trotter evolution
            psi = psi * eng.zz_phase[None, :]
            for q in range(Q):
                psi = _apply_1q_batch(psi, q, eng.Tg, Q, d)
    probs = np.abs(psi) ** 2
    return (probs @ eng.FV.T)[0]                                # EXACT features (no K average)


def _feat_worker(payload):
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"
    import numpy as _np
    from qudit_engine import QuditReservoir, QuditParams
    import qr2_rolling as _Q2
    (d, n_memory, g, tau, inj_scale, inj_mode, L, months_chunk, flat_std, month_end) = payload
    p = QuditParams(n_input=N_INPUT, n_memory=n_memory, d=d, J=J_COUP, h=g, tau=tau,
                    trotter_steps=2, washout=WASHOUT, K=1, seed=0)
    eng = QuditReservoir(p)
    inj_qudits = list(range(eng.Q)) if inj_mode == "all" else list(range(N_INPUT))
    sc = 1.0 / _np.pi
    out = {}
    for t in months_chunk:
        me = int(month_end[t])
        x = _np.asarray(_Q2.encode_angles(flat_std[me - L:me]), float) * sc   # (L,) same window as headline
        out[int(t)] = resetfree_last_features(eng, x, inj_scale, inj_qudits)
    return out


def build_features_parallel(flat_std, month_end, T, d, n_memory, g, tau, inj_scale, inj_mode, L, workers):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    months = [t for t in range(T) if int(month_end[t]) >= L]
    n = len(months)
    n_chunks = max(1, min(n, workers * 4))
    chunks = [c for c in (months[i::n_chunks] for i in range(n_chunks)) if c]
    feats = {}; t0 = time.time(); done = 0; first = True
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(_feat_worker, (d, n_memory, g, tau, inj_scale, inj_mode, L, c,
                                         flat_std, month_end)): len(c) for c in chunks}
        for fut in as_completed(futs):
            feats.update(fut.result()); done += futs[fut]
            el = time.time() - t0
            eta = "estimating..." if first else f"{el/done*(n-done):.0f}s"
            first = False
            log(f"    [{done}/{n}] forecasts  elapsed {el:.0f}s  eta {eta}", 1)
    F = feats[months[0]].shape[0]
    M = np.zeros((T, F))
    for t, v in feats.items():
        M[t] = v
    return M, np.array(months)


def parse_floats(text):
    return [float(t) for t in str(text).replace(" ", "").split(",") if t]


def carve_validation_st(st, val_months):
    """Build a validation 'st' by holding out the LAST `val_months` TRAIN months as a causal
    validation set: fit on the earlier train months, score on the held-out tail. The real test set
    is never touched. Returns (st_val, n_val). Used to pick inj_scale without test-set leakage
    (Cawley & Talbot 2010, fixed-split analog)."""
    import numpy as _np
    trm = _np.asarray(st["trm"], bool); 
    train_idx = _np.where(trm)[0]
    V = int(min(val_months, max(1, len(train_idx) // 4)))      # cap val at 1/4 of train
    val_idx = train_idx[-V:]
    trm_prime = trm.copy(); trm_prime[val_idx] = False
    val_mask = _np.zeros_like(trm); val_mask[val_idx] = True
    st_val = dict(st)
    st_val["trm"] = trm_prime
    st_val["tem"] = val_mask
    st_val["valid"] = trm_prime | val_mask                      # exclude the real test months from val context
    return st_val, V


def main():
    ap = argparse.ArgumentParser(description="Track F: reset-free EXACT reservoir; sweep injection strength")
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--q", type=int, default=6, help="qudit count (one rung; Q>n_input)")
    ap.add_argument("--inj-scale", dest="inj_scale", type=parse_floats, default=[0.5, 0.75, 1.0, 1.5, 2.0],
                    help="injection-strength sweep, e.g. 0.5,1.0,1.5")
    ap.add_argument("--inj", choices=["input", "all"], default="input",
                    help="which qudits receive the data rotation (default: the input qudits)")
    ap.add_argument("--L", type=int, default=22)
    ap.add_argument("--g", type=float, default=CB.G_DEFAULT)
    ap.add_argument("--tau", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--select-inj", dest="select_inj", action="store_true",
                    help="pick inj_scale on a held-out VALIDATION slice (no test leakage), then report test")
    ap.add_argument("--val-months", dest="val_months", type=int, default=60,
                    help="number of trailing TRAIN months held out as validation for --select-inj")
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    a = ap.parse_args()

    if a.q <= N_INPUT:
        log(f"Q must exceed n_input={N_INPUT}.", 0); return
    n_memory = a.q - N_INPUT
    t_all = time.time()
    log("=" * 90)
    log(f"F RESERVOIR (reset-free, EXACT)  v{__version__}   d={a.d} Q={a.q} ({a.q} qubits)  inj={a.inj}")
    log("=" * 90)
    log(f"  inj_scale sweep={a.inj_scale}  L={a.L} g={a.g} tau={a.tau} workers={a.workers}")
    log(f"  bars: HAR {HAR}  ESN {ESN}  (reset model d2Q6~0.176)   MAKE-OR-BREAK: beat HAR?")
    log(f"  XAI> injects Ry(inj_scale*x_t) WITHOUT reset -> one pure state -> EXACT features (no K). "
        f"Sweeps the echo-state knob inj_scale and scores QLIKE vs HAR.", 0)

    # prep ONCE (same as d_ladder / daily_qlike)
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
        log(f"  prep error: {type(e).__name__}: {str(e)[:160]}", 1); return
    log(f"  prep ready: T={T} months, {len(sel)} classical features selected.", 1)

    st_val, n_val = (carve_validation_st(st, a.val_months) if a.select_inj else (None, 0))
    if a.select_inj:
        log(f"  SELECT-INJ: inj_scale chosen on {n_val} held-out validation months (no test leakage); "
            f"test QLIKE reported only at the val-selected inj_scale.", 1)

    sweep = []
    for inj_scale in a.inj_scale:
        log(f"inj_scale={inj_scale}:", 0)
        t0 = time.time()
        try:
            Fd, months = build_features_parallel(flat_std, month_end, T, a.d, n_memory,
                                                 a.g, a.tau, inj_scale, a.inj, a.L, a.workers)
            sc = D5.score_daily_columns(Z, sel, st, alphas, Fd, months, a.seed)
            val_ql = (float(D5.score_daily_columns(Z, sel, st_val, alphas, Fd, months, a.seed)["colDSB"])
                      if a.select_inj else None)
        except Exception as e:
            log(f"  inj_scale={inj_scale} ERROR: {type(e).__name__}: {str(e)[:150]}", 1); continue
        wall = time.time() - t0
        ql = float(sc["colDSB"])
        vh, ve = (ql - HAR) / HAR * 100, (ql - ESN) / ESN * 100
        verdict = "beats HAR" if ql < HAR else "ABOVE HAR"
        if ql < ESN:
            verdict = "beats HAR+ESN"
        vmsg = f"  val={val_ql:.4f}" if a.select_inj else ""
        log(f"  test QLIKE={ql:.4f}  vs HAR {vh:+.1f}%  vs ESN {ve:+.1f}%{vmsg}  ({verdict})  [{wall:.0f}s, F={sc['F']}]", 1)
        rec = {"timestamp": CB._utcnow(), "engine": "resetfree-exact", "d": a.d, "Q": a.q,
               "qubits": CB.qubits_for(a.d, a.q), "inj": a.inj, "inj_scale": inj_scale,
               "L": a.L, "g": a.g, "tau": a.tau, "n_forecasts": int(len(months)), "F": int(sc["F"]),
               "colDSB_qlike": round(ql, 4), "val_qlike": (round(val_ql, 4) if val_ql is not None else None),
               "vs_HAR_pct": round(vh, 1), "vs_ESN_pct": round(ve, 1),
               "wall_s": round(wall, 1), "verdict": verdict, "selected_on": ("validation" if a.select_inj else "test")}
        sweep.append(rec); append_jsonl(rec)

    if not sweep:
        log("no results.", 0); return
    # SELECTION: on validation (honest) if --select-inj, else on test (exploration only)
    if a.select_inj:
        best = min(sweep, key=lambda r: r["val_qlike"])
    else:
        best = min(sweep, key=lambda r: r["colDSB_qlike"])
    log("=" * 90)
    log(f"SWEEP (reset-free d{a.d}Q{a.q}, inj={a.inj}):", 0)
    if a.select_inj:
        log(f"   {'inj_scale':>9}  {'val':>7}  {'test':>7}  {'vsHAR%':>7}  {'verdict':>14}", 1)
        for r in sweep:
            mark = "  <- selected" if r["inj_scale"] == best["inj_scale"] else ""
            log(f"   {r['inj_scale']:>9}  {r['val_qlike']:>7.4f}  {r['colDSB_qlike']:>7.4f}  "
                f"{r['vs_HAR_pct']:>7}  {r['verdict']:>14}{mark}", 1)
    else:
        log(f"   {'inj_scale':>9}  {'QLIKE':>7}  {'vsHAR%':>7}  {'verdict':>14}", 1)
        for r in sweep:
            log(f"   {r['inj_scale']:>9}  {r['colDSB_qlike']:>7.4f}  {r['vs_HAR_pct']:>7}  {r['verdict']:>14}", 1)
    gate = "PASS -- reset-free beats HAR" if best["colDSB_qlike"] < HAR else "FAIL -- reset was load-bearing"
    if a.select_inj:
        log(f"  VAL-SELECTED inj_scale={best['inj_scale']} (val QLIKE {best['val_qlike']:.4f}) "
            f"-> honest TEST QLIKE={best['colDSB_qlike']:.4f}  ->  GATE: {gate}", 0)
        log(f"  (selecting on validation, not the test minimum, removes the test-tuning leakage; "
            f"Cawley & Talbot 2010.)", 1)
    else:
        log(f"  BEST inj_scale={best['inj_scale']}: QLIKE={best['colDSB_qlike']:.4f} (TEST-selected -- "
            f"exploration only)  ->  GATE: {gate}", 0)
    # best -> registry (force, since the sweep shares d/Q)
    CB.log_ladder_row("local:resetfree", a.d, a.q, 1, n_months=best["n_forecasts"],
                      qlike=best["colDSB_qlike"], wall_s=best["wall_s"], status="ran",
                      tag=f"resetfree_d{a.d}Q{a.q}_inj{best['inj_scale']}_{a.inj}",
                      inflight="local", force=True)
    log(f"DONE in {(time.time()-t_all)/60:.1f} min.  best -> registry; full sweep -> logs/f_reservoir.jsonl", 0)

    if XAI is not None:
        tbl = ["   inj_scale   QLIKE   vsHAR%   verdict"]
        for r in sweep:
            tbl.append(f"   {r['inj_scale']:>9}  {r['colDSB_qlike']:.4f}  {r['vs_HAR_pct']:>6}  {r['verdict']}")
        try:
            XAI.write_xai(__file__,
                title="Track F - reset-free EXACT reservoir (injection-strength sweep, make-or-break)",
                purpose=("Tests whether removing the per-step reset -- injecting the daily scalar as a "
                         "unitary rotation Ry(inj_scale*x_t) with NO reset, giving one exact pure-state "
                         "evolution (no K) -- still beats HAR-RV. The reset is the 2000x cost behind slow "
                         "scaling; if reset-free holds accuracy it unlocks high-Q."),
                inputs=(f"d={a.d}, Q={a.q} ({CB.qubits_for(a.d,a.q)} qubits), inj on {a.inj} qudits, "
                        f"inj_scale sweep={a.inj_scale}, L={a.L}, g={a.g}, tau={a.tau}. Bars HAR {HAR}, ESN {ESN}."),
                method=("Per month: one pure state |0>, each day apply Ry(inj_scale*x_t) to the injection "
                        "qudits (no reset), evolve the SAME Trotter as the reset model, read EXACT diagonal "
                        "correlators at the last step. Score colDSB (QLIKE) with the SAME readout."),
                outputs="logs/scaling_ladder.csv (best), logs/f_reservoir.jsonl (full sweep), this _xai.txt.",
                results_table="\n".join(tbl),
                interpretation=(f"BEST inj_scale={best['inj_scale']} -> QLIKE {best['colDSB_qlike']:.4f} "
                                f"({best['vs_HAR_pct']:+.1f}% vs HAR). GATE: {gate}. inj_scale is the "
                                "echo-state knob: too large washes out memory, too small barely registers; "
                                "the sweep finds the balance. If best < HAR (0.3209), reset-free is validated "
                                "and carries up the ladder (Q12+ now in seconds, exact)."),
                caveats=("Single-seed scoring; confirm the winning inj_scale under the 8-seed protocol before "
                         "promoting. Reset-free is a DIFFERENT model from the reset reservoir -- this is the "
                         "re-validation that justifies it."),
                metrics={"qlike": best["colDSB_qlike"], "d": a.d, "Q": a.q, "qubits": CB.qubits_for(a.d, a.q)},
                headline=f"Reset-free reservoir {gate.split(' -- ')[0]} at d{a.d}Q{a.q} (best inj_scale {best['inj_scale']}).")
            log(f"  wrote explainable-AI report -> {Path(__file__).stem}_xai.txt", 1)
        except Exception as e:
            log(f"  (xai skipped: {type(e).__name__}: {str(e)[:80]})", 1)

    try:
        CB.register(__file__, __version__,
                    "Track F reset-free reservoir; F1 sweep + --select-inj validation selection (no test leakage)")
    except Exception:
        pass


if __name__ == "__main__":
    main()
