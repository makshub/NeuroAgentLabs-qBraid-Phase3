#!/usr/bin/env python3
"""
experiments/cloud_device_probe.py
=================================
Characterize ANY qBraid device for the QRC reservoir, with COST PROJECTED FIRST and every spend
gated behind an explicit flag. Reuses the validated cloud_qrc.free_check (apples-to-apples feature
agreement vs the local engine, bit-order, wall-time). Writes a cost-evidence record + ledger to
cloud_runs/, so we have MEASURED evidence -- not a bare projection -- for what a full run would cost.

The principle (Hilmax): we cannot project a full-run cost from listed prices alone. So we run a tiny
MINIMAL discovery (e.g. 3 forecasts x 150 shots), record the REAL invoiced cost, derive measured
$/shot, and extrapolate the full inspect/campaign cost from that measured rate. We deliberately do
NOT run the full job on per-shot hardware -- the ledger documents what it WOULD cost and why we didn't.

COMMANDS
  probe        project cost from the inventory, then (only with --confirm-spend on a paid device)
               submit the minimal discovery and write the evidence record.
  record-cost  after the run, record the REAL invoiced cost; re-extrapolates full-run cost from the
               measured $/shot and updates the ledger.

OUTPUTS (in cloud_runs/):
  cost_evidence_<device_tag>.json   per-device record (projected + actual + extrapolated full costs)
  cloud_cost_ledger.csv             one row per probe (append-only)
  <device_tag>_*.npz                free_check's own feature-agreement checkpoint (via cloud_qrc)

RUN
  project only (no spend):   python experiments/cloud_device_probe.py probe --device-id aws:rigetti:qpu:cepheus-1-108q --n-forecasts 3 --shots 150
  actually submit (paid):    python experiments/cloud_device_probe.py probe --device-id aws:rigetti:qpu:cepheus-1-108q --n-forecasts 3 --shots 150 --confirm-spend
  record the real cost:      python experiments/cloud_device_probe.py record-cost --device-id aws:rigetti:qpu:cepheus-1-108q --actual-usd 41.80

CHANGELOG
  1.1.3  cloud_runs_log.csv: the curated cloud RUN LOG (cloud analogue of experiments_log.csv) --
         science + cost per job (provider, backend, feature_agreement, shot_floor, verdict, proj/
         actual $, marginal $/shot, full-run extrapolations). record-cost auto-derives the verdict
         from agreement/floor (>5x BROKEN, 2-5x NOISY, <2x FAITHFUL). Probe auto-appends every run.
  1.1.4  add 'time' command: per-device reset-reservoir timing + ensemble cost projection across the
         4 chosen devices (qir-sv, ionq-sim, sv1, garnet). Free sims time for real; paid project-only
         unless --confirm-spend. Reset-capability prior gates the workload. cloud_timing_ledger.csv.
  1.1.2  COST FIX (Hilmax evidence run): AWS QPUs bill ONE task PER CIRCUIT -> n_tasks =
         n_forecasts always; the "batched 1 task" figure does NOT apply to AWS QPUs (concurrent
         --batch overlaps network waits but does not cut task fees). Projection + evidence +
         record-cost now use per-circuit task billing. Verified vs real Cepheus invoice
         ($36.38/job x 3 = $109.13, marginal $0.0425/shot).
  1.1.1  initial: inventory-driven cost projection (per-forecast AND batched), spend gate, minimal
         discovery via cloud_qrc.free_check, evidence json + cloud_cost_ledger.csv, record-cost with
         measured-$/shot extrapolation, _xai note, selftest (cost math, no network).
"""
from __future__ import annotations

__version__ = "1.1.4"

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
CLOUD_RUNS = REPO / "cloud_runs"
INVENTORY = CLOUD_RUNS / "inventory" / "qbraid_inventory.csv"
CLOUD_LOG = CLOUD_RUNS / "cloud_runs_log.csv"        # curated cloud run log (science + cost)
LEDGER = CLOUD_LOG                                    # back-compat alias

# full-run sizes (for the "what it WOULD cost" extrapolation)
FULL_INSPECT_FORECASTS = 64          # the --inspect-readout window
FULL_CAMPAIGN_FORECASTS = 816        # one full-series seed
PRODUCTION_SHOTS = 600               # K used in the real local runs

CLOUD_LOG_COLS = ["date", "device_id", "provider", "backend", "num_qubits", "d", "Q", "g", "tau",
                  "n_forecasts", "shots", "n_tasks", "feature_agreement", "shot_floor", "verdict",
                  "proj_usd", "actual_usd", "marginal_per_shot", "full_inspect_usd",
                  "full_campaign_usd", "status", "notes"]
LEDGER_COLS = CLOUD_LOG_COLS                          # back-compat alias


def _ts():
    return time.strftime("%H:%M:%S")

def log(msg="", indent=0):
    print(f"[{_ts()}] {'  ' * indent}{msg}", flush=True)

def xai(msg, indent=1):
    log(f"XAI> {msg}", indent)

def _tag(device_id):
    return device_id.replace(":", "_").replace("/", "_")


# ---------------------------------------------------------------------------
#  INVENTORY LOOKUP + COST MODEL
# ---------------------------------------------------------------------------
def _fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0

def lookup_device(device_id, inventory=INVENTORY):
    if not Path(inventory).exists():
        return None
    with open(inventory, newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if r.get("device_id") == device_id:
                return r
    return None

def project_costs(per_shot, per_task, n_forecasts, shots):
    """Return a dict of projected costs: minimal (per-forecast tasks AND batched) + full-run sizes.
    AWS bills perTask per circuit submission, so submitting N forecasts separately = N task fees;
    a batched submission = 1 task fee. We show both so the task-fee impact is explicit."""
    shots_minimal = n_forecasts * shots
    def cost(n_circuits, shots_each, n_tasks):
        return n_circuits * shots_each * per_shot + n_tasks * per_task
    return {
        "minimal_perforecast": cost(n_forecasts, shots, n_forecasts),
        "minimal_batched": cost(n_forecasts, shots, 1),
        "shots_minimal": shots_minimal,
        "full_inspect": cost(FULL_INSPECT_FORECASTS, PRODUCTION_SHOTS, FULL_INSPECT_FORECASTS),
        "full_inspect_batched": cost(FULL_INSPECT_FORECASTS, PRODUCTION_SHOTS, 1),
        "full_campaign": cost(FULL_CAMPAIGN_FORECASTS, PRODUCTION_SHOTS, FULL_CAMPAIGN_FORECASTS),
    }


def _print_projection(device_id, dev, per_shot, per_task, n_forecasts, shots, proj):
    log("-" * 78)
    log(f"COST PROJECTION  (from inventory listed prices; NOTHING submitted yet)")
    log(f"  device: {device_id}  ({dev.get('num_qubits','?')}q, {dev.get('status','?')}, "
        f"perShot=${per_shot:g}, perTask=${per_task:g})", 1)
    log(f"  MINIMAL discovery: {n_forecasts} forecasts x {shots} shots "
        f"= {proj['shots_minimal']} shots", 1)
    log(f"    cost = {n_forecasts} tasks x ${per_task:g} + {proj['shots_minimal']} shots x "
        f"${per_shot:g} = ${proj['minimal_perforecast']:.2f}", 1)
    log(f"    NOTE: AWS QPUs bill ONE task PER CIRCUIT -- concurrent --batch does NOT cut task fees "
        f"(a true single-task batch would be ${proj['minimal_batched']:.2f}, rarely supported).", 1)
    log(f"  WHAT A FULL RUN WOULD COST (we are NOT running these):", 1)
    log(f"    full --inspect-readout (64 fcst x {PRODUCTION_SHOTS} shots): "
        f"~${proj['full_inspect']:.0f}", 1)
    log(f"    full 8-seed campaign would be ~8x a single 816-forecast pass "
        f"(~${proj['full_campaign']:.0f} each)", 1)
    xai("the per-task fee dominates tiny runs -- batch if the device allows it. The full-run figures "
        "are why we run only the minimal discovery: they document the cost we are AVOIDING, and the "
        "real invoiced cost of the minimal run will let us re-extrapolate these from measured $/shot.", 1)
    log("-" * 78)


# ---------------------------------------------------------------------------
#  LEDGER / EVIDENCE I/O
# ---------------------------------------------------------------------------
def _evidence_path(device_id):
    return CLOUD_RUNS / f"cost_evidence_{_tag(device_id)}.json"

def _write_evidence(rec):
    CLOUD_RUNS.mkdir(parents=True, exist_ok=True)
    p = _evidence_path(rec["device_id"])
    tmp = str(p) + ".tmp"
    Path(tmp).write_text(json.dumps(rec, indent=2), encoding="utf-8")
    import os; os.replace(tmp, p)
    log(f"wrote evidence: {p}", 1)
    return p

def _read_evidence(device_id):
    p = _evidence_path(device_id)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None

def _append_cloud_log(rec):
    CLOUD_RUNS.mkdir(parents=True, exist_ok=True)
    newfile = not LEDGER.exists()
    with open(LEDGER, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=LEDGER_COLS, extrasaction="ignore")
        if newfile:
            w.writeheader()
        w.writerow({c: rec.get(c, "") for c in LEDGER_COLS})
    log(f"appended cloud-log row: {LEDGER}", 1)


# ---------------------------------------------------------------------------
#  PROBE
# ---------------------------------------------------------------------------
def cmd_probe(a):
    log("=" * 78); log(f"CLOUD DEVICE PROBE  v{__version__}   device={a.device_id}"); log("=" * 78)
    dev = lookup_device(a.device_id)
    if dev is None:
        log(f"[ERROR] {a.device_id} not found in {INVENTORY}.", 1)
        log("Run the inventory refresh first: python cloud_runs/inventory/qbraid_inventory.py refresh", 1)
        return 1
    per_shot, per_task = _fnum(dev.get("perShot")), _fnum(dev.get("perTask"))
    free = str(dev.get("free", "")).strip().lower() in ("true", "1", "yes")
    proj = project_costs(per_shot, per_task, a.n_forecasts, a.shots)
    _print_projection(a.device_id, dev, per_shot, per_task, a.n_forecasts, a.shots, proj)

    import math
    provider = a.device_id.split(":")[1] if ":" in a.device_id else dev.get("provider", "")
    backend = dev.get("type", "")
    shot_floor = round(1.0 / math.sqrt(max(a.shots, 1)), 4)

    # evidence row (projected; actual + agreement + verdict filled later by record-cost)
    rec = {"date": time.strftime("%Y-%m-%d"), "device_id": a.device_id, "provider": provider,
           "backend": backend, "num_qubits": dev.get("num_qubits", ""),
           "d": a.d, "Q": a.cells, "g": a.g, "tau": a.tau,
           "n_forecasts": a.n_forecasts, "shots": a.shots,
           "n_tasks": a.n_forecasts,            # AWS QPUs bill ONE task per circuit
           "perShot": per_shot, "perTask": per_task,
           "feature_agreement": "", "shot_floor": shot_floor, "verdict": "",
           "proj_usd": round(proj["minimal_perforecast"], 2),
           "actual_usd": "", "marginal_per_shot": "",
           "full_inspect_usd": round(proj["full_inspect"], 0),
           "full_campaign_usd": round(proj["full_campaign"], 0), "wall_s": "",
           "reason": "minimal evidence run due to per-shot cost; full run NOT executed"}

    # spend gate -------------------------------------------------------------
    if not free and not a.confirm_spend:
        rec["status"] = "projected_only"
        rec["notes"] = "no submission; re-run with --confirm-spend to actually spend"
        _write_evidence(rec); _append_cloud_log(rec)
        log("PAID device + no --confirm-spend -> NOTHING submitted. Projection + ledger written.", 0)
        log(f"To actually run the minimal discovery (~${rec['proj_usd']:.2f}), add "
            f"--confirm-spend.", 1)
        return 0

    # submit the minimal discovery via the validated free_check --------------
    cost_label = "FREE device" if free else f"~${rec['proj_usd']:.2f} confirmed"
    log(f"submitting MINIMAL discovery on {a.device_id} ({cost_label})...", 0)
    t0 = time.perf_counter()
    try:
        sys.path.insert(0, str(HERE))
        import cloud_qrc
        if a.batch and hasattr(cloud_qrc, "batch_check"):
            ret = cloud_qrc.batch_check(a.device_id, d=a.d, Q=a.cells, g=a.g, tau=a.tau,
                                        K=a.shots, n_forecasts=a.n_forecasts)
        else:
            ret = cloud_qrc.free_check(a.device_id, d=a.d, Q=a.cells, g=a.g, tau=a.tau,
                                       K=a.shots, n_forecasts=a.n_forecasts)
    except Exception as e:
        rec["status"] = "submit_failed"; rec["notes"] = f"free_check error: {e}"
        _write_evidence(rec); _append_cloud_log(rec)
        log(f"[ERROR] submission failed: {e}", 1); return 1
    rec["wall_s"] = round(time.perf_counter() - t0, 1)
    rec["status"] = "ran_minimal" if ret == 0 else "ran_with_issues"
    rec["notes"] = ("minimal evidence run complete; feature-agreement + wall-time in console/"
                    "cloud_qrc checkpoint. Provide the invoiced cost via record-cost.")
    _write_evidence(rec); _append_cloud_log(rec)
    log("MINIMAL DISCOVERY DONE. Next: read your AWS invoice, then run:", 0)
    log(f"  python experiments/cloud_device_probe.py record-cost --device-id {a.device_id} "
        f"--actual-usd <amount>", 1)
    return 0


def cmd_record_cost(a):
    log("=" * 78); log(f"RECORD ACTUAL COST  v{__version__}   device={a.device_id}"); log("=" * 78)
    rec = _read_evidence(a.device_id)
    if rec is None:
        log(f"[ERROR] no evidence record for {a.device_id}; run `probe` first.", 1); return 1
    total_shots = int(rec["n_forecasts"]) * int(rec["shots"])
    n_tasks = int(rec["n_forecasts"])            # AWS QPUs bill one task per circuit
    per_task = _fnum(rec.get("perTask"))
    task_fees = n_tasks * per_task
    naive_per_shot = a.actual_usd / max(total_shots, 1)            # incl. amortized task fee
    marginal_per_shot = max(a.actual_usd - task_fees, 0.0) / max(total_shots, 1)  # shot-only rate
    full_inspect = FULL_INSPECT_FORECASTS * PRODUCTION_SHOTS * marginal_per_shot \
        + FULL_INSPECT_FORECASTS * per_task
    full_campaign = FULL_CAMPAIGN_FORECASTS * PRODUCTION_SHOTS * marginal_per_shot \
        + FULL_CAMPAIGN_FORECASTS * per_task
    rec.update({"actual_usd": round(a.actual_usd, 2),
                "marginal_per_shot": round(marginal_per_shot, 6),
                "full_inspect_usd": round(full_inspect, 0),
                "full_campaign_usd": round(full_campaign, 0),
                "status": "cost_recorded",
                "notes": (f"MEASURED ${a.actual_usd:.2f} for {total_shots} shots "
                          f"({n_tasks} task(s) x ${per_task:g} = ${task_fees:.2f} fixed; marginal "
                          f"${marginal_per_shot:.5f}/shot). Full inspect ~${full_inspect:.0f}, full "
                          f"8-seed campaign ~${8*full_campaign:.0f} -- NOT run (cost). " + (a.note or ""))})
    if a.feature_agreement is not None:
        import math
        floor = 1.0 / math.sqrt(max(int(rec["shots"]), 1))
        ratio = a.feature_agreement / floor if floor else float("inf")
        verdict = "BROKEN" if ratio > 5 else ("NOISY" if ratio > 2 else "FAITHFUL")
        rec["feature_agreement"] = a.feature_agreement
        rec["shot_floor"] = round(floor, 4)
        rec["verdict"] = verdict
        log(f"  feature agreement {a.feature_agreement:.4f} vs floor {floor:.4f} "
            f"(ratio {ratio:.1f}x) -> {verdict}", 1)
    _write_evidence(rec); _append_cloud_log(rec)
    log(f"recorded ${a.actual_usd:.2f} for {total_shots} shots: ${task_fees:.2f} fixed task fee(s) "
        f"+ ${marginal_per_shot:.5f}/shot marginal (naive ${naive_per_shot:.5f}/shot incl. fee)", 1)
    log(f"  -> evidence-based full --inspect (64x{PRODUCTION_SHOTS}) ~${full_inspect:.0f}", 1)
    log(f"  -> evidence-based full 8-seed campaign ~${8*full_campaign:.0f}  (NOT run)", 1)
    xai("we separate the fixed per-task fee from the marginal $/shot so the full-run extrapolation is "
        "honest -- this measured rate is the evidence for the cost we deliberately avoided.", 1)
    return 0


DEFAULT_TIME_DEVICES = [
    "qbraid:qbraid:sim:qir-sv",      # free, reset-capable (verified)
    "ionq:ionq:sim:simulator",       # free, honours mid-circuit reset
    "aws:aws:sim:sv1",               # low-cost dense sim; reset = dynamic circuits, not on on-demand sims
    "aws:iqm:qpu:garnet",            # QPU; dynamic-circuit reset documented; fidelity to be measured
]
# known reset capability (our history + vendor docs): (supported?, note)
RESET_PRIOR = {
    "qbraid:qbraid:sim:qir-sv": (True, "sparse sim runs our mid-circuit reset (we verified this)"),
    "ionq:ionq:sim:simulator": (True, "IonQ honours mid-circuit reset (auto-measures at end)"),
    "aws:aws:sim:sv1": (False, "dense statevector; mid-circuit reset = dynamic circuits, not on on-demand sims"),
    "aws:iqm:qpu:garnet": (True, "dynamic-circuit active reset documented on IQM Garnet; reset FIDELITY to be measured"),
}
ENSEMBLE_R = (3, 5, 8)               # the local ensemble sweep
ENSEMBLE_FORECASTS = 206             # one test pass (a full 816-series seed is ~4x)


def _ensemble_cost(per_shot, per_task, R, n_forecasts, shots):
    """Full ensemble pass = R members x n_forecasts circuits, one task per circuit."""
    n_circuits = R * n_forecasts
    return n_circuits, n_circuits * shots * per_shot + n_circuits * per_task


def cmd_time(a):
    devices = [a.device_id] if a.device_id else DEFAULT_TIME_DEVICES
    shots = a.shots
    log("=" * 80)
    log(f"CLOUD TIMING PROBE  v{__version__}   (per-circuit timing + ensemble cost projection)")
    log("=" * 80)
    xai("Times the reset-reservoir circuit on each device and projects the FULL ensemble pass "
        "(R members x forecasts, one task/circuit). Free sims run for real; paid devices are "
        "PROJECT-ONLY unless --confirm-spend. Reset capability is checked first -- a device that "
        "can't run our reset can't run the workload.", 0)
    rows = []
    for did in devices:
        dev = lookup_device(did) or {}
        per_shot, per_task = _fnum(dev.get("perShot")), _fnum(dev.get("perTask"))
        per_min = _fnum(dev.get("perMinute"))
        free = (per_shot == 0 and per_task == 0 and (per_min or 0) == 0)
        reset_known, reset_note = RESET_PRIOR.get(did, (None, "unknown -- will test"))
        log("-" * 80)
        log(f"DEVICE {did}  ({dev.get('num_qubits','?')}q, {dev.get('status','?')}, "
            f"{'FREE' if free else 'PAID'}: perTask=${per_task:g} perShot=${per_shot:g} perMin=${per_min or 0:g})", 0)
        log(f"  reset (prior): {'YES' if reset_known else 'NO' if reset_known is False else '?'} -- {reset_note}", 1)

        spf, reset_ok, measured = None, reset_known, False
        run_it = free or a.confirm_spend
        if reset_known is False and not a.confirm_spend:
            log("  -> reset documented UNSUPPORTED -> not submitting a workload timing "
                "(use --confirm-spend to test anyway).", 1)
        elif run_it:
            if not free:
                log("  PAID device + --confirm-spend -> submitting a tiny timing run (real wall + reset test)...", 1)
            try:
                import cloud_qrc
                r = cloud_qrc.time_device(did, d=a.d, Q=a.cells, g=a.g, tau=a.tau, shots=shots, n_time=a.n_time)
                spf, reset_ok = r["per_circuit_wall"], r["reset_ok"]; measured = spf is not None
                if r["error"] and spf is None:
                    log(f"  timing did not complete: {r['error']}", 1)
            except Exception as e:                           # noqa: BLE001
                log(f"  timing call failed: {e}", 1)
        else:
            log("  PAID device + no --confirm-spend -> PROJECT-ONLY (cost from listed prices; "
                "wall needs a paid run, it is queue-dominated).", 1)

        # ensemble projection (cost is solid from prices; wall only when measured)
        per_min_billed = (per_task == 0 and per_shot == 0 and (per_min or 0) > 0)
        log(f"  ENSEMBLE PROJECTION  ({ENSEMBLE_FORECASTS} forecasts/seed, shots={shots}, one task/circuit):", 1)
        for R in ENSEMBLE_R:
            n_circ, cost = _ensemble_cost(per_shot, per_task, R, ENSEMBLE_FORECASTS, shots)
            if measured and spf:
                wall = f"~{spf * n_circ / 60.0:.0f} min serial (~{spf * n_circ / 60.0 / 8:.0f} min @8x concurrent)"
            elif not free:
                wall = "needs --confirm-spend"
            else:
                wall = "n/a"
            if free:
                cost_s = "FREE"
            elif per_min_billed:
                cost_s = (f"~${per_min * (spf * n_circ / 60.0):,.0f} (${per_min:g}/min x wall)"
                          if measured and spf else f"per-minute (${per_min:g}/min) -- needs timed wall")
            else:
                cost_s = f"${cost:,.0f}"
            log(f"    R={R}: {n_circ} circuits | wall {wall} | cost {cost_s}", 2)
        if not free and not per_min_billed:
            # the realistic paid use = a tiny faithfulness demo, not the full ensemble
            nd_circ, nd_cost = _ensemble_cost(per_shot, per_task, 1, a.demo_forecasts, a.demo_shots)
            log(f"  realistic paid use = tiny faithfulness demo: 1 member x {a.demo_forecasts} forecasts x "
                f"{a.demo_shots} shots = {nd_circ} tasks ~ ${nd_cost:,.0f}", 1)
        elif per_min_billed:
            log(f"  note: {did} bills per-MINUTE (${per_min:g}/min); cost depends on wall-time, so a "
                f"timed run is needed to project it -- but this device cannot run our reset, so it is "
                f"not a workload candidate.", 1)

        rows.append({"device_id": did, "free": free, "reset_ok": reset_ok, "measured": measured,
                     "per_circuit_wall_s": (round(spf, 1) if spf else ""), "per_task": per_task,
                     "per_shot": per_shot, "reset_note": reset_note})

    # consolidated verdict
    log("=" * 80); log("SUMMARY (per-circuit timing + ensemble fit):", 0)
    for r in rows:
        rk = "reset YES" if r["reset_ok"] else "reset NO" if r["reset_ok"] is False else "reset ?"
        wall = f"{r['per_circuit_wall_s']}s/circuit" if r["measured"] else ("FREE-run me" if r["free"] else "project-only")
        log(f"  {r['device_id']:<34} {rk:<10} {'FREE' if r['free'] else 'PAID':<5} {wall}", 1)
    log("READ: run the ENSEMBLE on the free reset-capable sim (qir-sv); reserve the QPU (Garnet) for a "
        "tiny reset-FIDELITY demo only -- the full ensemble on per-task QPU hardware costs orders of "
        "magnitude more than the credit budget (see the per-R cost column). SV1 is fast but cannot run "
        "our reset, so its timing is not the real workload.", 0)
    log("=" * 80)

    # write a timing ledger
    tl = CLOUD_RUNS / "cloud_timing_ledger.csv"
    newfile = not tl.exists()
    with open(tl, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["date", "device_id", "free", "reset_ok", "measured",
                                           "per_circuit_wall_s", "per_task", "per_shot", "reset_note"],
                           extrasaction="ignore")
        if newfile:
            w.writeheader()
        for r in rows:
            w.writerow({"date": datetime.now(timezone.utc).date().isoformat(), **r})
    log(f"  wrote timing ledger: {tl}", 1)
    return 0


def _selftest():
    ok = True
    def ck(c, m):
        nonlocal ok; ok = ok and bool(c); print(f"  [{'PASS' if c else 'FAIL'}] {m}")
    # cost math: Cepheus-like, 3 forecasts x 150 shots, perShot 0.0425, perTask 30
    p = project_costs(0.0425, 30.0, 3, 150)
    ck(abs(p["minimal_perforecast"] - (3*150*0.0425 + 3*30)) < 1e-6, "per-forecast minimal = shots + 3 task fees")
    ck(abs(p["minimal_batched"] - (3*150*0.0425 + 30)) < 1e-6, "batched minimal = shots + 1 task fee")
    ck(p["minimal_batched"] < p["minimal_perforecast"], "batched is cheaper (fewer task fees)")
    ck(p["full_campaign"] > p["full_inspect"] > p["minimal_perforecast"], "full >> inspect >> minimal")
    # measured extrapolation: $48 for 450 shots -> $/shot, full campaign scales with it
    ups = 48.0 / 450
    fc = 816 * 600 * ups + 816 * 30
    ck(fc > 48.0, "measured-rate full-campaign extrapolation exceeds the minimal spend")
    # ensemble cost math: Garnet-like, R=3, 206 forecasts, 1000 shots, perShot 0.145, perTask 30
    n_circ, ec = _ensemble_cost(0.145, 30.0, 3, 206, 1000)
    ck(n_circ == 3 * 206, "ensemble circuits = R x forecasts")
    ck(abs(ec - (n_circ * 1000 * 0.145 + n_circ * 30)) < 1e-6, "ensemble cost = shots*perShot + tasks*perTask")
    ck(ec > 50000, "full ensemble on per-task QPU is >$50k (why we use free sims + a tiny QPU demo)")
    nd, dc = _ensemble_cost(0.145, 30.0, 1, 3, 200)
    ck(dc < 200, "tiny faithfulness demo (1 member, 3 fcst, 200 shots) is affordable (<$200)")
    print("=" * 60); print("  SELFTEST:", "ALL PASS" if ok else "FAILURES")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description="Cost-gated cloud device probe for the QRC reservoir.")
    sub = ap.add_subparsers(dest="cmd")
    pr = sub.add_parser("probe", help="project cost, then (with --confirm-spend) run minimal discovery")
    pr.add_argument("--device-id", required=True)
    pr.add_argument("--d", type=int, default=4)
    pr.add_argument("--cells", type=int, default=6, help="Q (total qudits); D=d^Q")
    pr.add_argument("--g", type=float, default=1.5)
    pr.add_argument("--tau", type=float, default=0.35)
    pr.add_argument("--n-forecasts", dest="n_forecasts", type=int, default=3)
    pr.add_argument("--shots", type=int, default=150)
    pr.add_argument("--batch", action="store_true", help="project as a single batched task (1 task fee)")
    pr.add_argument("--confirm-spend", dest="confirm_spend", action="store_true",
                    help="REQUIRED to actually submit on a paid device (free devices run without it)")
    rc = sub.add_parser("record-cost", help="record the real invoiced cost; re-extrapolate full-run")
    rc.add_argument("--device-id", required=True)
    rc.add_argument("--actual-usd", dest="actual_usd", type=float, required=True)
    rc.add_argument("--feature-agreement", dest="feature_agreement", type=float, default=None,
                    help="optional: the mean|cloud-local| from the console, for the record")
    rc.add_argument("--note", default="")
    tm = sub.add_parser("time", help="time the reset-reservoir per device + project ensemble cost "
                                     "(free sims real; paid project-only unless --confirm-spend)")
    tm.add_argument("--device-id", default=None, help="one device; default times the 4 chosen devices")
    tm.add_argument("--d", type=int, default=2, help="local dimension (cloud QPUs are qubit-native: d=2)")
    tm.add_argument("--cells", type=int, default=6, help="Q (total qubits); D=d^Q")
    tm.add_argument("--g", type=float, default=1.5); tm.add_argument("--tau", type=float, default=0.3)
    tm.add_argument("--shots", type=int, default=1000)
    tm.add_argument("--n-time", dest="n_time", type=int, default=3, help="circuits timed per device (median)")
    tm.add_argument("--demo-forecasts", dest="demo_forecasts", type=int, default=3)
    tm.add_argument("--demo-shots", dest="demo_shots", type=int, default=200)
    tm.add_argument("--confirm-spend", dest="confirm_spend", action="store_true",
                    help="REQUIRED to submit a timing run on a PAID device (SV1, Garnet)")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return _selftest()
    if args.cmd == "probe":
        return cmd_probe(args)
    if args.cmd == "record-cost":
        return cmd_record_cost(args)
    if args.cmd == "time":
        return cmd_time(args)
    ap.print_help(); return 0


if __name__ == "__main__":
    sys.exit(main())
