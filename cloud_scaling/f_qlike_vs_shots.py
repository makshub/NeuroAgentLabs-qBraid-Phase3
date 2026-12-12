"""
f_qlike_vs_shots.py -- Track C, Experiment 1: MINIMUM SHOTS.

QUESTION (we measure, we do not assume): how few shots reproduce the exact reset-free QLIKE on the
cloud? The readout is fit on EXACT train features (the deployed model); only the eval-window TEST
months are re-built from cloud counts at each K, so the cloud-vs-exact QLIKE gap isolates shot noise
at inference. Output: a QLIKE-vs-K curve + a SUGGESTED K_min (you set the final tolerance after seeing
the data). Anchored: the readout is a ridge over O(Q^2) correlators -- a projected quantum kernel
(Schuld & Killoran 2019, PRL 122 040504), so independent per-feature 1/sqrt(K) noise is averaged.

All params come from config_baseline_db.SHOTS_SWEEP (single source of truth); CLI flags override.
Reuses track_c_common (prep, exact features, cloud scoring) -> the proven f_cloud_check cloud path.

  run (qir-sv, free):
    python cloud_scaling/f_qlike_vs_shots.py --K 256,512,1024,2000 --eval-window 40
  offline structure check (no cloud, no creds):
    python cloud_scaling/f_qlike_vs_shots.py --exact-only

  changelog
  1.1.3  (2026-06-30) detect bit-order once at highest K, reuse for all K (fix low-shot misdetect).
  1.1.2  (2026-06-29) add CB.log_run_summary per-run row.
  1.1.1  (2026-06-29) initial: exact reference colDSB + cloud colDSB per K (exact train, cloud test);
                      curve + suggested K_min at --tol; JSONL + _xai + CB.register.
"""
from __future__ import annotations

import sys
import json
import time
import argparse
from pathlib import Path

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))            # cloud_scaling/ (for track_c_common)
import track_c_common as TC                       # noqa: E402
import numpy as np                                # noqa: E402
import config_baseline_db as CB                   # noqa: E402
try:
    import xai_report as XAI                       # noqa: E402
except Exception:
    XAI = None

__version__ = "1.1.3"
JSONL = CB.LOGS_DIR / "f_qlike_vs_shots.jsonl"
HAR = CB.DEFAULT_WALL["HAR-RV"][0]
ESN = CB.DEFAULT_WALL["ESN"][0]
log = TC.log


def main():
    cfg = CB.SHOTS_SWEEP
    ap = argparse.ArgumentParser(description="Track C Exp 1: minimum shots (cloud QLIKE vs exact)")
    ap.add_argument("--d", type=int, default=cfg["d"])
    ap.add_argument("--q", type=int, default=cfg["Q"])
    ap.add_argument("--inj-scale", dest="inj_scale", type=float, default=cfg["inj_scale"])
    ap.add_argument("--K", type=lambda s: [int(x) for x in s.replace(" ", "").split(",") if x],
                    default=cfg["K_list"], help="shot counts, e.g. 256,512,1024,2000")
    ap.add_argument("--eval-window", dest="eval_window", type=int, default=cfg["eval_window"],
                    help="number of trailing TEST months rebuilt from cloud counts")
    ap.add_argument("--device", default=cfg["device_id"])
    ap.add_argument("--g", type=float, default=CB.G_DEFAULT)
    ap.add_argument("--tau", type=float, default=0.30)
    ap.add_argument("--L", type=int, default=22)
    ap.add_argument("--max-inflight", dest="max_inflight", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8, help="local workers for the exact reference")
    ap.add_argument("--tol", type=float, default=0.02, help="SUGGESTED K_min tolerance (rel. QLIKE gap)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    ap.add_argument("--exact-only", dest="exact_only", action="store_true",
                    help="offline: compute the exact reference only (no cloud, no creds)")
    a = ap.parse_args()

    qubits = CB.qubits_for(a.d, a.q)
    run_id = CB.new_run_id(); started = time.time()
    log("=" * 92)
    log(f"F QLIKE-vs-SHOTS  v{__version__}   d={a.d} Q={a.q} ({qubits}q)  inj_scale={a.inj_scale}")
    log("=" * 92)
    log(f"  device={CB.device_tag(a.device)}  K={a.K}  eval_window={a.eval_window}  "
        f"bars: HAR {HAR:.4f} ESN {ESN:.4f}", 1)
    log("  XAI> readout fit on EXACT train features; only the eval-window TEST months use cloud counts. "
        "The cloud-vs-exact QLIKE gap at each K is pure shot-noise -> read off the minimum K.", 1)

    try:
        prep = TC.prep_once(a.v3_npz)
    except Exception as e:
        log(f"  prep error: {type(e).__name__}: {str(e)[:160]}", 1); return
    log(f"  prep ready: T={prep['T']} months, {len(prep['sel'])} classical features selected", 1)

    # exact reference (local)
    log("  building EXACT reference features (local engine)...", 1)
    base_Fd, months = TC.exact_features(prep, a.d, a.q, a.g, a.tau, a.L, a.inj_scale, a.workers)
    exact_ql, _sc = TC.score(prep, base_Fd, months, a.seed)
    log(f"  EXACT colDSB (QLIKE) = {exact_ql:.4f}   vs HAR {(exact_ql-HAR)/HAR*100:+.1f}%   "
        f"vs ESN {(exact_ql-ESN)/ESN*100:+.1f}%", 1)

    if a.exact_only:
        log("  --exact-only: structure verified, exact reference computed. Re-run on a free sim for the "
            "cloud curve.", 1)
        return

    try:
        device, cap = TC.load_device(a.device)
    except Exception as e:
        log(f"  device load failed ({type(e).__name__}: {str(e)[:90]}). Use --exact-only offline.", 1)
        return

    rows = []
    # detect the bit-order ONCE at the highest K (most reliable), then reuse it for every K so a noisy
    # low-shot run can't misdetect (was: K=256 picked the wrong order, 86% gap).
    pinned_order = None
    for K in sorted(a.K, reverse=True):
        t0 = time.time()
        ql, n_eval, order, submits = TC.cloud_qlike(
            prep, a.d, a.q, a.g, a.tau, a.L, a.inj_scale, device, cap, K, a.eval_window,
            a.max_inflight, base_Fd, months, str(_HERE), run_id, a.seed, fixed_order=pinned_order)
        if pinned_order is None:
            pinned_order = order
        gap = ql - exact_ql
        rel = abs(gap) / (abs(exact_ql) + 1e-12) * 100
        rows.append({"K": K, "cloud_qlike": round(ql, 4), "gap": round(gap, 4), "rel_gap_pct": round(rel, 2),
                     "n_eval_months": n_eval, "bit_order": TC.NAMES.get(order), "n_submits": submits,
                     "wall_s": round(time.time() - t0, 1)})
        log(f"  K={K:>5}: cloud colDSB = {ql:.4f}   gap vs exact {gap:+.4f} ({rel:.2f}%)   "
            f"[{n_eval} test months, {submits} submits]", 1)
    rows.sort(key=lambda r: r["K"])   # ascending for the report

    # suggested K_min (you set the final tolerance)
    ok = [r for r in rows if r["rel_gap_pct"] <= a.tol * 100]
    kmin = min((r["K"] for r in ok), default=None)
    log("=" * 92)
    log(f"  QLIKE-vs-K (exact reference {exact_ql:.4f}):", 1)
    for r in rows:
        log(f"    K={r['K']:>5}  cloud {r['cloud_qlike']:.4f}  gap {r['gap']:+.4f} ({r['rel_gap_pct']:.2f}%)", 1)
    if kmin is not None:
        log(f"  SUGGESTED K_min = {kmin} (smallest K within {a.tol*100:.0f}% of exact) -- you set the "
            f"final tolerance after seeing the curve.", 1)
    else:
        log(f"  No K within {a.tol*100:.0f}% of exact in this sweep; widen K or raise --tol.", 1)
    log("  XAI> the gap should shrink ~1/sqrt(K). Pick the smallest K whose QLIKE gap you accept; that K "
        "feeds the qubit ladder (f_qir_ladder).", 1)

    n_sub = sum(r['n_submits'] for r in rows)
    TC.run_summary(str(_HERE), run_id, a.device, started, num_qubits=CB.qubits_for(a.d, a.q),
                   d=a.d, Q=a.q, K=','.join(map(str, a.K)), n_submitted=n_sub,
                   metric_name='exact_colDSB', metric_value=round(exact_ql, 4),
                   shot_floor=(kmin or ''), status='ran', notes=f'min-shots; suggested K_min={kmin}')
    with open(JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps({"timestamp": CB._utcnow(), "run_id": run_id, "device": CB.device_tag(a.device),
                            "d": a.d, "Q": a.q, "inj_scale": a.inj_scale, "exact_qlike": round(exact_ql, 4),
                            "curve": rows, "suggested_kmin": kmin, "tol": a.tol}) + "\n")

    if XAI is not None:
        try:
            tbl = "  K       cloud_QLIKE   gap     rel%\n" + "\n".join(
                f"  {r['K']:<7} {r['cloud_qlike']:<12.4f} {r['gap']:+.4f}  {r['rel_gap_pct']:.2f}" for r in rows)
            XAI.write_xai(script_file=str(_HERE),
                          title="Minimum shots for cloud-faithful QLIKE (Track C, Exp 1)",
                          headline=(f"Exact reference colDSB {exact_ql:.4f}; suggested K_min={kmin} within "
                                    f"{a.tol*100:.0f}%."),
                          purpose="Find the smallest shot budget whose cloud QLIKE matches the exact result.",
                          inputs={"d": a.d, "Q": a.q, "inj_scale": a.inj_scale, "K": a.K,
                                  "eval_window": a.eval_window, "device": CB.device_tag(a.device)},
                          method=["Fit the readout on EXACT train features (deployed model).",
                                  "Rebuild the eval-window TEST months from cloud counts at each K "
                                  "(4-way bit-order auto-detect), score colDSB, compare to exact."],
                          outputs={"logs/f_qlike_vs_shots.jsonl": "curve + suggested K_min"},
                          results_table=tbl,
                          interpretation=["Gap shrinks ~1/sqrt(K); pick the smallest acceptable K.",
                                          "That K is the working point for the qubit ladder."])
        except Exception:
            pass
    try:
        CB.register(str(_HERE), __version__, "Track C Exp1 minimum-shots curve (cloud QLIKE vs exact)")
    except Exception:
        pass


if __name__ == "__main__":
    main()
