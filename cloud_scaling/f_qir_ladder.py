"""
FULL PATH: C:/Users/milan/code/neuroagent_qrc/cloud_scaling/f_qir_ladder.py

f_qir_ladder.py -- Track C, Experiment 2: QUBIT LADDER (cloud QLIKE vs reservoir size Q).

WHAT: run the reset-free reservoir at increasing Q on the FREE qBraid qir-sv simulator and record
colDSB (the QLIKE) at each rung. Fills the competition's qubit-count demonstration (X1: 5/10/15/20...)
and the cloud port (X3). Staged by design -- run --q 5,10 then --q 15,20 then --q 25,30; every rung
APPENDS to the one authoritative registry (logs/scaling_ladder.csv, skip-if-duplicate on device/d/Q/K),
so "combine the stages" is just a read (see f_ladder_report.py). Resumable: a re-run skips rungs already
recorded and skips per-month cloud jobs already in the ledger.

SCORING: the readout is fit on EXACT train features and the eval-window TEST months are rebuilt from
cloud counts (deployment-inference framing), reusing track_c_common. This is exact while the local
statevector is feasible (d^Q <= --max-exact-dim, default 2^22 -> d=2 covers Q<=22, i.e. 5/10/15/20).
Rungs beyond that (Q25/30) and the 30-qubit encoding cells need the FULL-CLOUD refit
(fit_score_readout on a reduced cloud window) -- a clearly-flagged next increment, not silently faked.

All params come from config_baseline_db.SCALING_LADDER / ENCODING_AT_SCALE (single source of truth).

  run (staged, qir-sv, free):
    python cloud_scaling/f_qir_ladder.py --q 5,10
    python cloud_scaling/f_qir_ladder.py --q 15,20
    python cloud_scaling/f_qir_ladder.py --q 25,30          # -> full-cloud notice (next increment)
  encoding-at-scale (30-qubit cells, cloud-only):
    python cloud_scaling/f_qir_ladder.py --encodings        # -> full-cloud notice (next increment)

  changelog
  1.1.5  (2026-07-01) full-cloud anchor + rungs are resume-safe: a coverage gap surviving the internal
                      retries exits gracefully with a resume hint (no traceback); nothing else recomputes.
  1.1.4  (2026-07-01) FIX: full-cloud anchor now always uses the low --anchor-q (default 6), not
                      min(requested rung) -- the old logic picked Q20 and tried a 1.64 GiB exact 2^Q
                      build (the wall the full-cloud path exists to avoid). Guard added for a large anchor.
  1.1.3  (2026-06-30) step 4: --full-cloud (fit+score on cloud features over the reduced straddle
                      window via cloud_refit_qlike -> reaches Q20/25/30, no exact base), anchor_pin()
                      to pin the bit-order at a low Q, and --calibrate PROBE-WITH-ABORT (one wave at the
                      largest rung -> project total wall -> GREENLIGHT/ABORT vs --budget-h, then STOP).
  1.1.2  (2026-06-29) add CB.log_run_summary per-run row.
  1.1.1  (2026-06-29) initial: staged exact-base + cloud-test ladder via track_c_common; appends to
                      scaling_ladder.csv; high-Q + encoding gated behind the full-cloud increment.
"""
from __future__ import annotations

import sys
import json
import time
import argparse
from pathlib import Path

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))
import track_c_common as TC                       # noqa: E402
import numpy as np                                # noqa: E402
import config_baseline_db as CB                   # noqa: E402
try:
    import xai_report as XAI                       # noqa: E402
except Exception:
    XAI = None

__version__ = "1.1.5"
JSONL = CB.LOGS_DIR / "f_qir_ladder.jsonl"
HAR = CB.DEFAULT_WALL["HAR-RV"][0]
ESN = CB.DEFAULT_WALL["ESN"][0]
log = TC.log

try:                                                  # self-register on IMPORT (never stale, even if a run
    CB.register(__file__, __version__,                # exits early before main()'s end-of-run register)
                "Track C Exp2 qubit ladder + full-cloud refit (--full-cloud/--calibrate)")
except Exception:
    pass


def _sizes(s):
    return [int(x) for x in s.replace(" ", "").split(",") if x]


def run_rung(prep, d, Q, g, tau, L, inj_scale, device, cap, K, eval_window, max_inflight,
             workers, max_exact_dim, run_id, seed):
    """One ladder rung. Returns a result dict, or None if gated to the full-cloud increment."""
    qubits = CB.qubits_for(d, Q)
    dim = d ** Q
    log(f"Q={Q} ({qubits} qubits at d={d}; Hilbert dim {dim:,}):", 0)
    if dim > max_exact_dim:
        log(f"  exact local base needs a {dim:,}-amplitude statevector (> --max-exact-dim "
            f"{max_exact_dim:,}). This rung requires the FULL-CLOUD refit (fit_score_readout on a "
            f"reduced cloud window) -- the next increment; not faking a number here.", 1)
        CB.log_ladder_row(device.id if hasattr(device, "id") else "qbraid:qbraid:sim:qir-sv",
                          d, Q, K, n_months=0, qlike="", wall_s="", status="needs_full_cloud",
                          tag=f"full_cloud_pending_d{d}Q{Q}", inflight=max_inflight)
        return None
    t0 = time.time()
    base_Fd, months = TC.exact_features(prep, d, Q, g, tau, L, inj_scale, workers)
    ql, n_eval, order, submits = TC.cloud_qlike(prep, d, Q, g, tau, L, inj_scale, device, cap, K,
                                                eval_window, max_inflight, base_Fd, months,
                                                str(_HERE), run_id, seed)
    wall = time.time() - t0
    row = CB.log_ladder_row(device.id if hasattr(device, "id") else "qbraid:qbraid:sim:qir-sv",
                            d, Q, K, n_months=n_eval, qlike=ql, wall_s=wall, status="ran",
                            tag=f"cloud_d{d}Q{Q}_K{K}_evw{eval_window}_{TC.NAMES.get(order, '')}",
                            inflight=max_inflight)
    vh, ve = (ql - HAR) / HAR * 100, (ql - ESN) / ESN * 100
    where = "beats both HAR+ESN" if ql < ESN else "beats HAR" if ql < HAR else "above bars"
    log(f"  cloud colDSB (QLIKE) = {ql:.4f}   vs HAR {vh:+.1f}%   vs ESN {ve:+.1f}%   ({where})", 1)
    log(f"  {n_eval} cloud test months, {submits} submits, bit-order {TC.NAMES.get(order)}, "
        f"wall {wall/60:.1f} min -> logs/scaling_ladder.csv", 1)
    return {"d": d, "Q": Q, "qubits": qubits, "K": K, "qlike": round(ql, 4),
            "vs_HAR_pct": round(vh, 1), "vs_ESN_pct": round(ve, 1), "n_eval": n_eval,
            "submits": submits, "bit_order": TC.NAMES.get(order), "wall_s": round(wall, 1)}


def run_rung_full_cloud(prep, d, Q, g, tau, L, inj_scale, device, cap, K, n_train, n_test,
                        max_inflight, run_id, seed, valid_months, pinned_order):
    """FULL-CLOUD rung: fit AND score on cloud features over the reduced straddle-window (no exact base,
    no 2^Q at high Q). Bit-order MUST be pinned (high Q has no exact reference). Returns a result dict."""
    qubits = CB.qubits_for(d, Q)
    log(f"Q={Q} ({qubits} qubits at d={d}) FULL-CLOUD refit (no exact base):", 0)
    dev_id = device.id if hasattr(device, "id") else "qbraid:qbraid:sim:qir-sv"
    t0 = time.time()
    ql, sc, order, submits, window = TC.cloud_refit_qlike(
        prep, d, Q, g, tau, L, inj_scale, device, cap, K, n_train, n_test, max_inflight,
        str(_HERE), run_id, valid_months, fixed_order=pinned_order, seed=seed, decoder="auto",
        partial_tag=f"fullcloud_{CB.device_tag(dev_id)}_d{d}Q{Q}K{K}")
    wall = time.time() - t0
    vh, ve = (ql - HAR) / HAR * 100, (ql - ESN) / ESN * 100
    CB.log_ladder_row(dev_id, d, Q, K, n_months=sc["n_test"], qlike=ql, wall_s=wall, status="ran",
                      tag=f"fullcloud_d{d}Q{Q}_K{K}_w{len(window)}_{TC.NAMES.get(order, '')}",
                      inflight=max_inflight)
    where = "beats both HAR+ESN" if ql < ESN else "beats HAR" if ql < HAR else "above bars"
    log(f"  refit colDSB (QLIKE) = {ql:.4f}   vs HAR {vh:+.1f}%   vs ESN {ve:+.1f}%   ({where})", 1)
    log(f"  window {len(window)} mo (n_test={sc['n_test']}, F={sc['F']}), {submits} submits, order "
        f"{TC.NAMES.get(order)}, wall {wall/60:.1f} min -> logs/scaling_ladder.csv", 1)
    return {"d": d, "Q": Q, "qubits": qubits, "K": K, "qlike": round(ql, 4),
            "vs_HAR_pct": round(vh, 1), "vs_ESN_pct": round(ve, 1), "n_eval": sc["n_test"],
            "F": sc["F"], "submits": submits, "bit_order": TC.NAMES.get(order), "wall_s": round(wall, 1),
            "order_tuple": order}


def anchor_pin(prep, d, anchor_q, g, tau, L, inj_scale, device, cap, K, n_train, n_test,
               max_inflight, run_id, seed, workers):
    """Low-Q anchor (exact is feasible): build exact -> valid forecast months (Q-independent), and let the
    refit SELF-DETECT the bit-order against that exact reference -> PIN it for the high-Q rungs."""
    log(f"  ANCHOR Q={anchor_q} (exact feasible): get valid months + PIN bit-order for high-Q rungs.", 1)
    _base, valid_months = TC.exact_features(prep, d, anchor_q, g, tau, L, inj_scale, workers)
    dev_id = device.id if hasattr(device, "id") else "qbraid:qbraid:sim:qir-sv"
    ql, sc, order, submits, window = TC.cloud_refit_qlike(
        prep, d, anchor_q, g, tau, L, inj_scale, device, cap, K, n_train, n_test, max_inflight,
        str(_HERE), run_id, valid_months, fixed_order=None, seed=seed, decoder="auto",
        partial_tag=f"anchor_{CB.device_tag(dev_id)}_d{d}Q{anchor_q}K{K}")
    log(f"  anchor refit colDSB = {ql:.4f}   bit-order PINNED = {TC.NAMES.get(order)}  "
        f"(reused for every higher rung)", 1)
    return valid_months, order


def calibrate_probe(prep, d, rungs, g, tau, L, inj_scale, device, cap, K, n_train, n_test,
                    max_inflight, run_id, valid_months, pinned_order, budget_h):
    """PROBE-WITH-ABORT: measure ONE wave (max_inflight months) at the LARGEST rung, then project the whole
    ladder (conservative: every rung at the worst-case per-wave wall). GREENLIGHT iff projected <= budget."""
    import math
    bigQ = max(Q for _, Q in rungs)
    window = TC.refit_window_months(prep, n_train, n_test, valid_months)
    n_window = len(window)
    probe_months = window[:max_inflight]                       # exactly one wave
    dev_id = device.id if hasattr(device, "id") else "qbraid:qbraid:sim:qir-sv"
    log(f"  CALIBRATE: timing one {len(probe_months)}-month wave at the largest rung Q={bigQ} "
        f"({CB.qubits_for(d, bigQ)}q)...", 1)
    t0 = time.time()
    TC.build_cloud_rows(prep, d, bigQ, g, tau, L, inj_scale, device, cap, K, probe_months,
                        max_inflight, str(_HERE), run_id, fixed_order=pinned_order, decoder="auto",
                        partial_tag=f"calib_{CB.device_tag(dev_id)}_d{d}Q{bigQ}K{K}")
    wall_wave = time.time() - t0
    waves = math.ceil(n_window / max_inflight)
    per_rung_s = waves * wall_wave
    total_s = per_rung_s * len(rungs)                          # conservative: all rungs at the worst-case wall
    budget_s = budget_h * 3600.0
    within = total_s <= budget_s
    log(f"  one wave ({len(probe_months)} months parallel @ inflight={max_inflight}) = {wall_wave:.1f}s "
        f"-> {waves} waves/rung -> {per_rung_s/60:.1f} min/rung", 1)
    log(f"   {'rung Q':>6} {'qubits':>6} {'window':>6} {'waves':>5} {'est min':>8} {'cum h':>6}", 1)
    cum = 0.0
    for _, Q in rungs:
        cum += per_rung_s
        log(f"   {Q:>6} {CB.qubits_for(d, Q):>6} {n_window:>6} {waves:>5} {per_rung_s/60:>8.1f} "
            f"{cum/3600:>6.2f}", 1)
    verdict = "GREENLIGHT" if within else "ABORT"
    log(f"  projected TOTAL = {total_s/3600:.2f} h  (budget {budget_h} h, worst-case all-rungs-at-Q{bigQ}) "
        f"-> {verdict}", 0)
    if not within:
        log(f"  ABORT: reduce rungs, shrink the window (n_train/n_test), or raise --budget-h. Nothing "
            "heavy was launched.", 0)
    return {"wall_wave_s": round(wall_wave, 1), "waves_per_rung": waves, "n_window": n_window,
            "per_rung_min": round(per_rung_s / 60, 1), "total_h": round(total_s / 3600, 2),
            "budget_h": budget_h, "within": within, "verdict": verdict, "probe_q": bigQ}


def main():
    cfg = CB.SCALING_LADDER
    ap = argparse.ArgumentParser(description="Track C Exp 2: qubit ladder (cloud QLIKE vs Q)")
    ap.add_argument("--q", type=_sizes, default=cfg["sizes"], help="rungs, e.g. 5,10 (staged)")
    ap.add_argument("--d", type=int, default=cfg["d"])
    ap.add_argument("--K", type=int, default=cfg["K"])
    ap.add_argument("--inj-scale", dest="inj_scale", type=float, default=cfg["inj_scale"])
    ap.add_argument("--eval-window", dest="eval_window", type=int, default=cfg["eval_window"])
    ap.add_argument("--max-inflight", dest="max_inflight", type=int, default=None,
                    help="jobs in flight (default: SCALING_LADDER, or REFIT_WINDOW under --full-cloud)")
    ap.add_argument("--device", default=cfg["device_id"])
    ap.add_argument("--g", type=float, default=CB.G_DEFAULT)
    ap.add_argument("--tau", type=float, default=0.30)
    ap.add_argument("--L", type=int, default=22)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-exact-dim", dest="max_exact_dim", type=int, default=2 ** 22,
                    help="largest exact statevector to build locally (rungs above -> full-cloud)")
    ap.add_argument("--encodings", action="store_true",
                    help="run the ENCODING_AT_SCALE 30-qubit cells (cloud-only; full-cloud increment)")
    # ----- step 4: full-cloud refit + calibrate (defaults from config REFIT_WINDOW) -----
    _rw = CB.REFIT_WINDOW
    ap.add_argument("--full-cloud", dest="full_cloud", action="store_true",
                    help="FIT+SCORE on cloud features over the reduced window (reaches Q20/25/30, no exact base)")
    ap.add_argument("--calibrate", action="store_true",
                    help="PROBE one wave at the largest rung, project total wall, GREENLIGHT/ABORT vs budget, then STOP")
    ap.add_argument("--n-train", dest="n_train", type=int, default=_rw["n_train"])
    ap.add_argument("--n-test", dest="n_test", type=int, default=_rw["n_test"])
    ap.add_argument("--budget-h", dest="budget_h", type=float, default=_rw["budget_h"])
    ap.add_argument("--anchor-q", dest="anchor_q", type=int, default=6,
                    help="low Q (exact feasible) used to PIN the bit-order for high-Q rungs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    a = ap.parse_args()
    if a.max_inflight is None:
        a.max_inflight = CB.REFIT_WINDOW["max_inflight"] if a.full_cloud else cfg["max_inflight"]

    run_id = CB.new_run_id(); started = time.time()
    cells = CB.ENCODING_AT_SCALE["cells"] if a.encodings else [(a.d, Q) for Q in a.q]
    log("=" * 92)
    log(f"F QIR LADDER  v{__version__}   {'encoding-at-scale' if a.encodings else 'qubit ladder'}  "
        f"K={a.K}  inj={a.inj_scale}")
    log("=" * 92)
    log(f"  device={CB.device_tag(a.device)}  cells={cells}  eval_window={a.eval_window}  "
        f"max_inflight={a.max_inflight}", 1)
    log("  XAI> reset-free reservoir scaled on the free qir-sv sim; colDSB (QLIKE) vs Q. Each rung "
        "appends to the one registry -> stages combine automatically.", 1)

    try:
        prep = TC.prep_once(a.v3_npz)
    except Exception as e:
        log(f"  prep error: {type(e).__name__}: {str(e)[:160]}", 1); return
    log(f"  prep ready: T={prep['T']} months, {len(prep['sel'])} classical features selected", 1)

    try:
        device, cap = TC.load_device(a.device)
    except Exception as e:
        log(f"  device load failed ({type(e).__name__}: {str(e)[:90]}).", 1); return

    results, gated = [], 0
    if a.full_cloud:
        # PIN the bit-order at a low anchor (exact feasible), then either CALIBRATE (probe+project+stop)
        # or run every rung through cloud_refit_qlike. valid_months is Q-independent (from the anchor).
        # the anchor ONLY pins the bit-order + valid months (both Q-independent), so it must be a genuinely
        # LOW Q -- never the lowest *requested* rung (which may be Q20+, whose exact 2^Q build is the very
        # wall the full-cloud path exists to avoid).
        anchor_q = a.anchor_q
        F_anchor = anchor_q * (a.d - 1) + anchor_q * (anchor_q - 1) // 2
        fv_gib = F_anchor * (a.d ** anchor_q) * 8 / 1024 ** 3
        if fv_gib > 0.5:
            log(f"  anchor Q={anchor_q} would need a {fv_gib:.2f} GiB exact build -- the anchor must be LOW "
                "(it only pins bit-order + valid months). Re-run with --anchor-q 6.", 0)
            return
        log(f"  FULL-CLOUD refit: window {a.n_train}tr+{a.n_test}te, K={a.K}, inflight={a.max_inflight}, "
            f"budget {a.budget_h} h. Anchor Q={anchor_q} pins the bit-order.", 1)
        # anchor: build exact at anchor_q -> valid_months (Q-independent), self-detect + PIN the bit-order
        try:
            valid_months, pinned_order = anchor_pin(prep, a.d, anchor_q, a.g, a.tau, a.L, a.inj_scale,
                                                     device, cap, a.K, a.n_train, a.n_test, a.max_inflight,
                                                     run_id, a.seed, a.workers)
        except RuntimeError as e:
            log(f"  ANCHOR incomplete after retries: {str(e)[:100]}", 0)
            log(f"  partials saved under logs/refit_partials/ ; re-run the SAME command to resubmit only "
                "the missing month(s) -- nothing else recomputes.", 0)
            TC.run_summary(str(_HERE), run_id, a.device, started, d=a.d, K=a.K, status="incomplete",
                           notes=f"anchor coverage gap (resume): {str(e)[:120]}")
            return
        if a.calibrate:
            calib = calibrate_probe(prep, a.d, cells, a.g, a.tau, a.L, a.inj_scale, device, cap, a.K,
                                    a.n_train, a.n_test, a.max_inflight, run_id, valid_months,
                                    pinned_order, a.budget_h)
            TC.run_summary(str(_HERE), run_id, a.device, started, d=a.d, K=a.K,
                           metric_name="calibrate_total_h", metric_value=calib["total_h"],
                           status="ran", verdict=calib["verdict"],
                           notes=f"probe Q{calib['probe_q']} wave {calib['wall_wave_s']}s; {calib}")
            with open(JSONL, "a", encoding="utf-8") as f:
                f.write(json.dumps({"timestamp": CB._utcnow(), "run_id": run_id, "mode": "calibrate",
                                    "cells": cells, "calib": calib}) + "\n")
            log("  --calibrate done (nothing heavy launched). Re-run WITHOUT --calibrate to execute the "
                "rungs once the projection is acceptable.", 0)
            try:
                CB.register(str(_HERE), __version__, "Track C Exp2 ladder + full-cloud refit + calibrate")
            except Exception:
                pass
            return
        # execute each rung with the pinned order
        for (d, Q) in cells:
            try:
                results.append(run_rung_full_cloud(prep, d, Q, a.g, a.tau, a.L, a.inj_scale, device, cap,
                                                   a.K, a.n_train, a.n_test, a.max_inflight, run_id,
                                                   a.seed, valid_months, pinned_order))
            except RuntimeError as e:
                if "coverage gate" in str(e):
                    log(f"  d{d}Q{Q} incomplete after retries ({str(e)[:80]}) -> re-run the same command "
                        "to resume only the missing month(s); other rungs unaffected.", 1)
                else:
                    log(f"  d{d}Q{Q} FULL-CLOUD ERROR: {type(e).__name__}: {str(e)[:120]}", 1)
            except Exception as e:
                log(f"  d{d}Q{Q} FULL-CLOUD ERROR: {type(e).__name__}: {str(e)[:120]}", 1)
    else:
        for (d, Q) in cells:
            try:
                r = run_rung(prep, d, Q, a.g, a.tau, a.L, a.inj_scale, device, cap, a.K, a.eval_window,
                             a.max_inflight, a.workers, a.max_exact_dim, run_id, a.seed)
                if r is None:
                    gated += 1
                else:
                    results.append(r)
            except Exception as e:
                log(f"  d{d}Q{Q} ERROR: {type(e).__name__}: {str(e)[:120]}", 1)

    # combined ladder so far (read straight from the registry -> stages already merged)
    log("=" * 92)
    log("LADDER so far (registry logs/scaling_ladder.csv, cloud rows):", 0)
    log(f"   {'d':>2} {'Q':>3} {'qubits':>6} {'K':>5} {'QLIKE':>8} {'vsHAR%':>7} {'status':>14}", 1)
    for r in CB.read_ladder():
        if "cloud" in (r.get("device", "") or "").lower() or "qir" in (r.get("tag", "") or "").lower() \
           or (r.get("tag", "") or "").startswith("cloud_") or (r.get("tag", "") or "").startswith("full_cloud"):
            log(f"   {r.get('d',''):>2} {r.get('Q',''):>3} {r.get('qubits',''):>6} {r.get('K',''):>5} "
                f"{(r.get('qlike','') or 'pending'):>8} {(r.get('vs_HAR_pct','') or ''):>7} "
                f"{r.get('status',''):>14}", 1)
    if gated:
        log(f"  {gated} rung(s) flagged needs_full_cloud (Q with d^Q > {a.max_exact_dim:,}). Next "
            "increment wires fit_score_readout on a reduced cloud window for those.", 1)

    best = min((r['qlike'] for r in results), default='')
    TC.run_summary(str(_HERE), run_id, a.device, started,
                   d=a.d, K=a.K, n_submitted=sum(r['submits'] for r in results),
                   metric_name='colDSB_best', metric_value=best, status='ran',
                   notes=f"{'full_cloud' if a.full_cloud else ('encodings' if a.encodings else 'ladder')}; "
                         f"{len(results)} rungs, {gated} gated")
    with open(JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps({"timestamp": CB._utcnow(), "run_id": run_id, "device": CB.device_tag(a.device),
                            "mode": "full_cloud" if a.full_cloud else ("encodings" if a.encodings else "ladder"), "K": a.K,
                            "inj_scale": a.inj_scale, "eval_window": a.eval_window,
                            "rungs": results, "n_gated_full_cloud": gated}) + "\n")

    if XAI is not None and results:
        try:
            tbl = "  d  Q  qubits  QLIKE    vsHAR%\n" + "\n".join(
                f"  {r['d']}  {r['Q']:<2} {r['qubits']:<6} {r['qlike']:<8.4f} {r['vs_HAR_pct']:+.1f}"
                for r in results)
            XAI.write_xai(script_file=str(_HERE),
                          title="Reset-free qubit ladder on qBraid qir-sv (Track C, Exp 2)",
                          headline=f"{len(results)} cloud rung(s) recorded; {gated} flagged full-cloud.",
                          purpose="Demonstrate the reservoir scales in qubit count on the free cloud sim.",
                          inputs={"cells": cells, "K": a.K, "eval_window": a.eval_window,
                                  "device": CB.device_tag(a.device)},
                          method=["Per rung: exact train features + cloud-sampled eval-window test "
                                  "features (4-way bit-order auto-detect), score colDSB.",
                                  "Append each rung to logs/scaling_ladder.csv (skip-if-duplicate)."],
                          outputs={"logs/scaling_ladder.csv": "authoritative QLIKE-vs-Q table",
                                   "logs/f_qir_ladder.jsonl": "per-run rungs"},
                          results_table=tbl,
                          interpretation=["Each rung's QLIKE vs HAR/ESN read from DEFAULT_WALL.",
                                           "Stages combine automatically via the registry."])
        except Exception:
            pass
    try:
        CB.register(str(_HERE), __version__, "Track C Exp2 staged qubit ladder (cloud QLIKE vs Q)")
    except Exception:
        pass


if __name__ == "__main__":
    main()
