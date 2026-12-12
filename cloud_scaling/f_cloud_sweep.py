"""
f_cloud_sweep.py -- Track C, multi-backend cloud noise/fidelity sweep (free -> cheap -> expensive).

WHAT: run the SHALLOW reset-free circuit (small injection depth L, where mitigation/coherence still
live -- L=22 fully decoheres on any QPU, so it would waste credits) on a LIST of cloud backends, and
report, per device: real feature fidelity (rel err vs the exact noiseless features) and the credit cost.
Devices are automatically ORDERED cheapest-first (free sims, then cheap QPUs, then expensive QPUs) so
you spend in increasing order and learn each device's noise before committing more. Cost-gated: prints
the projected credits and runs paid devices ONLY with --confirm. Free sims run without --confirm.

WHY: the Phase 3 noise study wants device-level characterization; the noiseless sims (qir-sv, IonQ sim,
SV1) give the shot-noise floor, the QPUs (Rigetti, IQM, IonQ) give real hardware noise. All cost numbers
come from config_baseline_db.device_cost (single source). This is the RAW characterization pass; M3/ZNE
mitigation on hardware (extra calibration / folded submissions = extra credits) is a follow-on (--mitigate
reserved).

  free sims only (no credits, run now):
    python cloud_scaling/f_cloud_sweep.py --devices qbraid:qbraid:sim:qir-sv,ionq:ionq:sim:simulator --L 2 --K 256 --n-months 2
  add the cheapest QPU (spends credits -> needs --confirm):
    python cloud_scaling/f_cloud_sweep.py --devices qbraid:qbraid:sim:qir-sv,aws:rigetti:qpu:cepheus-1-108q --L 2 --K 256 --n-months 2 --confirm
  dry-run any list (prints the bill, spends nothing):
    python cloud_scaling/f_cloud_sweep.py --devices aws:iqm:qpu:emerald,aws:ionq:qpu:aria-1 --L 2 --K 256 --n-months 2

  changelog
  1.1.2  (2026-06-29) guard None rel-err print (empty/all-resumed device no longer crashes).
  1.1.1  (2026-06-29) initial: cost-ordered multi-backend shallow-circuit fidelity sweep; per-device rel
                      err vs exact + projected/cumulative credits; cost-gated; routed through config.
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

__version__ = "1.1.2"
JSONL = CB.LOGS_DIR / "f_cloud_sweep.jsonl"
log = TC.log


def main():
    ap = argparse.ArgumentParser(description="Track C multi-backend cloud noise/fidelity sweep")
    ap.add_argument("--devices", required=True,
                    type=lambda s: [x for x in s.replace(" ", "").split(",") if x],
                    help="comma list of qBraid device IDs (run cheapest-first automatically)")
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--q", type=int, default=6)
    ap.add_argument("--L", type=int, default=2, help="injection depth (shallow! L=22 decoheres on QPUs)")
    ap.add_argument("--inj-scale", dest="inj_scale", type=float, default=0.44)
    ap.add_argument("--K", type=int, default=256, help="shots per month (256 = minimum-ish)")
    ap.add_argument("--n-months", dest="n_months", type=int, default=2)
    ap.add_argument("--g", type=float, default=CB.G_DEFAULT)
    ap.add_argument("--tau", type=float, default=0.30)
    ap.add_argument("--max-inflight", dest="max_inflight", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget", type=int, default=19725)
    ap.add_argument("--confirm", action="store_true", help="actually submit to PAID devices")
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    a = ap.parse_args()

    qubits = CB.qubits_for(a.d, a.q)
    # cost-order the devices (cheapest first); flag unknown-cost devices
    def proj(dev):
        return CB.device_cost(dev, shots=a.K, tasks=a.n_months)

    def is_free(dev):
        c = CB.DEVICE_COSTS.get(dev)
        return c is not None and c.get("per_task", 0) == 0 and c.get("per_shot", 0) == 0 \
            and c.get("per_min", 0) == 0

    def cost_label(dev):
        c = proj(dev)
        if is_free(dev):
            return "FREE"
        if c == 0 and CB.DEVICE_COSTS.get(dev, {}).get("per_min", 0) > 0:
            return "~duration"   # SV1/TN1: per-minute, small for shallow circuits but not zero
        if dev not in CB.DEVICE_COSTS:
            return "UNKNOWN"
        return f"{c:.0f} cr"

    known = {dev: (dev in CB.DEVICE_COSTS) for dev in a.devices}
    ordered = sorted(a.devices, key=lambda dev: (0 if is_free(dev) else 1, proj(dev), dev))
    total_paid = sum(proj(d) for d in ordered if not is_free(d))

    log("=" * 92)
    log(f"F CLOUD SWEEP  v{__version__}   d={a.d} Q={a.q} ({qubits}q)  L={a.L} (shallow)  K={a.K}  "
        f"n_months={a.n_months}")
    log("=" * 92)
    log("  plan (cheapest-first):", 1)
    for dev in ordered:
        warn = "" if known[dev] else "  [verify cost on platform]"
        log(f"    {CB.device_tag(dev):>12}  {dev:<34} {cost_label(dev):>10}{warn}", 1)
    log(f"  total PAID if all run: {total_paid:.0f} credits  (budget ~{a.budget:,} -> "
        f"~{a.budget - total_paid:,.0f} left)", 1)
    log("  XAI> shallow L keeps QPU circuits in the coherent regime; rel err vs exact = the device's "
        "real noise. Free sims = shot-noise floor. Lower rel err = more faithful hardware.", 1)
    if total_paid > 0 and not a.confirm:
        log(f"  DRY RUN -- free sims would run, but PAID devices need --confirm (would spend "
            f"{total_paid:.0f} cr). Re-run with --confirm to include them.", 1)

    try:
        prep = TC.prep_once(a.v3_npz)
    except Exception as e:
        log(f"  prep error: {type(e).__name__}: {str(e)[:160]}", 1); return
    base_Fd, months = TC.exact_features(prep, a.d, a.q, a.g, a.tau, a.L, a.inj_scale, a.workers)
    eval_months = TC.tail_eval_months(months, a.n_months)
    log(f"  exact reference built at L={a.L} for {len(eval_months)} eval month(s)", 1)

    results, spent = [], 0.0
    for dev in ordered:
        c = proj(dev); is_paid = not is_free(dev)
        if is_paid and not a.confirm:
            log(f"  SKIP (paid, no --confirm): {CB.device_tag(dev)}  ({cost_label(dev)})", 1)
            results.append({"device": CB.device_tag(dev), "device_id": dev, "cost_cr": c,
                            "status": "skipped_paid", "rel_err": None}); continue
        started = time.time(); run_id = CB.new_run_id()
        log(f"  --- {CB.device_tag(dev)}  ({cost_label(dev)}) ---", 1)
        try:
            device, cap = TC.load_device(dev)
        except Exception as e:
            log(f"    load failed: {type(e).__name__}: {str(e)[:90]}", 1)
            results.append({"device": CB.device_tag(dev), "device_id": dev, "cost_cr": c,
                            "status": "load_failed", "rel_err": None}); continue
        rows, order, submits = TC.build_cloud_rows(prep, a.d, a.q, a.g, a.tau, a.L, a.inj_scale, device,
                                                   cap, a.K, eval_months, a.max_inflight, str(_HERE), run_id)
        rels = [float(np.linalg.norm(rows[t] - base_Fd[t]) / (np.linalg.norm(base_Fd[t]) + 1e-12))
                for t in rows]
        mean_rel = float(np.mean(rels)) if rels else None
        if is_paid:
            spent += c
        floor = 1 / np.sqrt(a.K)
        if mean_rel is None:
            log(f"    no fresh rows returned (all resumed or empty) -- rel err n/a   "
                f"[{submits} task(s)]", 1)
        else:
            verdict = ("shot-noise floor" if mean_rel < 3 * floor
                       else "real device noise" if mean_rel < 0.5 else "heavy noise / decohered")
            log(f"    rel err = {mean_rel:.4f}  (1/sqrt(K)={floor:.4f}) -> {verdict}   "
                f"[{submits} task(s), bit-order {TC.NAMES.get(order)}]", 1)
        TC.run_summary(str(_HERE), run_id, dev, started, num_qubits=qubits, d=a.d, Q=a.q, K=a.K,
                       n_submitted=submits, n_returned=len(rows), metric_name="rel_err",
                       metric_value=(round(mean_rel, 4) if mean_rel is not None else ""),
                       feature_agreement=(round(1 - mean_rel, 4) if mean_rel is not None else ""),
                       proj_usd=c, status="ran", notes=f"cloud sweep L={a.L} {a.n_months}mo x {a.K}sh")
        results.append({"device": CB.device_tag(dev), "device_id": dev, "cost_cr": c,
                        "rel_err": (round(mean_rel, 4) if mean_rel is not None else None),
                        "bit_order": TC.NAMES.get(order), "status": "ran"})

    log("=" * 92)
    log("  CLOUD SWEEP SUMMARY (cheapest-first):", 1)
    log(f"    {'device':>12} {'cost_cr':>8} {'rel_err':>8}  status", 1)
    for r in results:
        re = "-" if r["rel_err"] is None else f"{r['rel_err']:.4f}"
        log(f"    {r['device']:>12} {r['cost_cr']:>8.0f} {re:>8}  {r['status']}", 1)
    log(f"  credits spent this sweep: {spent:.0f}  (confirm actual in the qBraid console + report back)", 1)

    with open(JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps({"timestamp": CB._utcnow(), "d": a.d, "Q": a.q, "L": a.L, "K": a.K,
                            "n_months": a.n_months, "spent_cr": spent, "results": results}) + "\n")
    try:
        CB.register(str(_HERE), __version__, "Track C multi-backend cloud noise/fidelity sweep")
    except Exception:
        pass


if __name__ == "__main__":
    main()
