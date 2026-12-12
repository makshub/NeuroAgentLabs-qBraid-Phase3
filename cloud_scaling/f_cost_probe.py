"""
FULL PATH: C:/Users/milan/code/neuroagent_qrc/cloud_scaling/f_cost_probe.py

f_cost_probe.py -- Track C cost-gated cloud PRICING PROBE.

PURPOSE: spend the MINIMUM credits to measure real cloud cost + confirm fidelity on a real device,
before any large run. Submits the digital reset-free circuit for a TINY number of forecast months on a
chosen device, at minimum shots. It ALWAYS prints the projected credit cost first and REFUSES to spend
without --confirm (no accidental burns). Cost comes from config_baseline_db.device_cost (single source).

Cost model (credits): device_cost = tasks*per_task + tasks*shots*per_shot. One forecast month = one task.
  IQM Emerald (54q gate): 30/task + 0.16/shot  -> 256 shots = 71 cr/month
  QuEra Aquila (256 analog): 30/task + 1.0/shot -> 256 shots = 286 cr/month  (analog: needs AHS export)
  qir-sv / IonQ sim: FREE.

  dry-run (prints the bill, spends nothing):
    python cloud_scaling/f_cost_probe.py --device aws:iqm:qpu:emerald --n-months 2 --K 256
  actually run it (spends credits):
    python cloud_scaling/f_cost_probe.py --device aws:iqm:qpu:emerald --n-months 2 --K 256 --confirm

  changelog
  1.1.2  (2026-06-29) route run-summary through CB.log_run_summary (per-run + dry-run rows).
  1.1.1  (2026-06-29) initial: projected-cost gate (--confirm) + tiny reset-free fidelity probe on a real
                      device; reuses track_c_common cloud path; reports rel-err vs exact + the bill.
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

__version__ = "1.1.3"
JSONL = CB.LOGS_DIR / "f_cost_probe.jsonl"
log = TC.log
BUDGET_HINT = 19725   # credits remaining (for the on-screen projection only; informational)

try:                                                  # self-register on import (inventory never stale)
    CB.register(__file__, __version__, "Track C cost-gated real-device rel-err probe (rule-out)")
except Exception:
    pass


def main():
    ap = argparse.ArgumentParser(description="Track C cost-gated cloud pricing probe")
    ap.add_argument("--device", default="aws:iqm:qpu:emerald")
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--q", type=int, default=6, help="qubits (d2Q6=6, fits Emerald 54 / Aquila 256)")
    ap.add_argument("--inj-scale", dest="inj_scale", type=float, default=0.44)
    ap.add_argument("--K", type=int, default=256, help="shots per month (minimum-ish: 256)")
    ap.add_argument("--n-months", dest="n_months", type=int, default=2, help="tiny: months = tasks")
    ap.add_argument("--g", type=float, default=CB.G_DEFAULT)
    ap.add_argument("--tau", type=float, default=0.30)
    ap.add_argument("--L", type=int, default=22)
    ap.add_argument("--max-inflight", dest="max_inflight", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget", type=int, default=BUDGET_HINT)
    ap.add_argument("--confirm", action="store_true", help="actually submit (spend credits)")
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    a = ap.parse_args()
    started = time.time(); run_id = CB.new_run_id()

    qubits = CB.qubits_for(a.d, a.q)
    proj = CB.device_cost(a.device, shots=a.K, tasks=a.n_months)   # credits
    per_month = CB.device_cost(a.device, shots=a.K, tasks=1)
    log("=" * 92)
    log(f"F COST PROBE  v{__version__}   device={CB.device_tag(a.device)}  d={a.d} Q={a.q} ({qubits}q)")
    log("=" * 92)
    log(f"  plan: {a.n_months} month(s) x {a.K} shots  (1 month = 1 task)", 1)
    log(f"  PROJECTED COST = {proj:.0f} credits  ({per_month:.0f}/month)   budget ~{a.budget:,} -> "
        f"~{a.budget - proj:,.0f} left after", 1)
    if qubits > 54 and "emerald" in a.device:
        log(f"  WARNING: {qubits} qubits > Emerald's 54.", 1)

    if not a.confirm:
        log("  DRY RUN -- nothing submitted, 0 credits spent. Add --confirm to spend the "
            f"{proj:.0f} credits above.", 1)
        TC.run_summary(str(_HERE), run_id, a.device, started, num_qubits=qubits, d=a.d, Q=a.q,
                       K=a.K, n_submitted=0, n_returned=0, proj_usd=proj, status="dry_run",
                       notes=f"cost probe dry-run {a.n_months}mo x {a.K}sh")
        return

    if proj > a.budget:
        log(f"  ABORT: projected {proj:.0f} cr exceeds budget {a.budget:,}.", 1); return

    log(f"  --confirm given: submitting (will consume ~{proj:.0f} credits)...", 1)
    try:
        prep = TC.prep_once(a.v3_npz)
    except Exception as e:
        log(f"  prep error: {type(e).__name__}: {str(e)[:160]}", 1); return
    base_Fd, months = TC.exact_features(prep, a.d, a.q, a.g, a.tau, a.L, a.inj_scale, a.workers)
    exact_ql, _ = TC.score(prep, base_Fd, months, a.seed)
    log(f"  exact reference colDSB = {exact_ql:.4f}  (for fidelity context)", 1)

    try:
        device, cap = TC.load_device(a.device)
    except Exception as e:
        err = f"{type(e).__name__}: {str(e)[:90]}"
        log(f"  device load failed ({err}) -> recording as an ATTEMPTED-but-FAILED backend.", 1)
        TC.run_summary(str(_HERE), run_id, a.device, started, num_qubits=qubits, d=a.d, Q=a.q, K=a.K,
                       n_submitted=0, n_returned=0, metric_name="rel_err", metric_value="",
                       proj_usd=proj, status="failed", notes=f"device load failed: {err}")
        with open(JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps({"timestamp": CB._utcnow(), "run_id": run_id,
                                "device": CB.device_tag(a.device), "d": a.d, "Q": a.q, "K": a.K,
                                "status": "failed", "error": err, "mean_rel_err": None}) + "\n")
        return

    eval_months = TC.tail_eval_months(months, a.n_months)
    t0 = time.time()
    rows, order, submits = TC.build_cloud_rows(prep, a.d, a.q, a.g, a.tau, a.L, a.inj_scale, device, cap,
                                               a.K, eval_months, a.max_inflight, str(_HERE), run_id)
    wall = time.time() - t0
    # fidelity: rel err of cloud vs exact on the probed months
    rels = []
    for t, fv in rows.items():
        fe = base_Fd[t]; rels.append(float(np.linalg.norm(fv - fe) / (np.linalg.norm(fe) + 1e-12)))
    mean_rel = float(np.mean(rels)) if rels else None
    shot_floor = 3.0 / np.sqrt(a.K)
    if mean_rel is None:
        verdict = "no_counts"          # device returned nothing usable
    elif mean_rel < shot_floor:
        verdict = "clean"              # indistinguishable from shot noise -> as good as a sim
    elif mean_rel > 0.5:
        verdict = "decohered"          # reservoir lost -> unusable for our deep entangling circuit
    else:
        verdict = "degraded"
    log("=" * 92)
    log(f"  DONE: {submits} task(s) submitted, bit-order {TC.NAMES.get(order)}, wall {wall/60:.1f} min", 1)
    log(f"  PROJECTED cost {proj:.0f} cr  (confirm ACTUAL in the qBraid/Braket console; report it back "
        "so we calibrate the estimator)", 1)
    if mean_rel is not None:
        log(f"  fidelity: mean rel err {mean_rel:.4f}  (shot floor 3/sqrt(K)={shot_floor:.4f}) -> {verdict}", 1)
    else:
        log("  fidelity: no counts returned -> recorded as no_counts (attempted, unusable).", 1)
    TC.run_summary(str(_HERE), run_id, a.device, started, num_qubits=qubits, d=a.d, Q=a.q, K=a.K,
                   n_submitted=submits, n_returned=len(rows), metric_name="rel_err",
                   metric_value=(round(mean_rel, 4) if mean_rel is not None else ""),
                   feature_agreement=(round(1 - mean_rel, 4) if mean_rel is not None else ""),
                   proj_usd=proj, status=("ran" if mean_rel is not None else "failed"),
                   verdict=verdict, notes=f"cost probe {a.n_months}mo x {a.K}sh bit-order {TC.NAMES.get(order)}")
    with open(JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps({"timestamp": CB._utcnow(), "run_id": run_id, "device": CB.device_tag(a.device),
                            "d": a.d, "Q": a.q, "K": a.K, "n_months": a.n_months, "submits": submits,
                            "projected_credits": proj, "bit_order": TC.NAMES.get(order),
                            "mean_rel_err": (round(mean_rel, 4) if mean_rel is not None else None),
                            "verdict": verdict, "wall_s": round(wall, 1)}) + "\n")
    try:
        CB.register(str(_HERE), __version__, "Track C cost-gated cloud pricing probe")
    except Exception:
        pass


if __name__ == "__main__":
    main()
