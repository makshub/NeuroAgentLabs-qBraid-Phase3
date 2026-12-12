#!/usr/bin/env python3
"""
cloud_runs/rigetti_qcs_capacity_full_qrc.py
==========================================
Rigetti QCS (cepheus-1-108q) FULL QRC -- MULTI-JOB modular submission. Reaches a target of N qubits by
submitting ceil(N / module_Q) SEPARATE small module-jobs sequentially and aggregating their reservoir
features, because no single job can hold a large circuit on this device.

THE HARD CONSTRAINT WE MEASURED (why single-job packing cannot work) ------------------------------
quilc's server-side compile budget is ~30 s, and it caps the TOTAL GATE COUNT of ONE job, regardless of
connectivity:
    Q=14 single connected block : 78 CZ + 268 1q = 346 gates -> COMPILED (~46 s wall)
    Q=27 three disjoint 9q blocks: 144 CZ + 506 1q = 650 gates -> FAILED (quilc 30 s timeout, cost 0)
Disjoint packing did NOT help -- it is still one compile, and 650 gates exceeds the budget. So a
100-qubit reservoir CANNOT be one job. The only route to N qubits is N spread across SEPARATE jobs,
each a small module under the gate ceiling, aggregated at the feature level -- exactly the sequential
modular pattern iqm_emerald_modular_submit.py already uses (3 sequential tasks, feature aggregation).

DESIGN ------------------------------------------------------------------------------------------
  - Split target N into modules of module_Q (default 8; last module absorbs any small remainder).
  - Each module is a real build_perforecast_circuit reservoir (reset_free=True; mid-circuit RESET is
    illegal on this path), nn coupling, L default 3 -> ~42 CZ / ~180 gates per 8q module: compiles
    comfortably (well under the ~85 CZ / ~350-gate ceiling).
  - Submit modules SEQUENTIALLY (one device.run each, block-and-wait), different seed per module
    (genuinely different realizations), extract per-module correlator features, concatenate.
  - Because modules are separate jobs, each stays inside coherence AND inside quilc's budget; N scales
    to 107 by adding jobs. Cost = sum of per-job costs (~15-20 credits each at 100 shots).

FOR THE RESEARCH STORY --------------------------------------------------------------------------
Run once per ladder rung (--N 16, 32, 64, 102, or 20/40/60/80/100/107). Each run saves one npz with the
aggregated feature vector + per-module z_rms + total cost, so N vs {aggregate z_rms, feature count,
total cost, per-module spread} is directly plottable, and the features feed the Ridge readout.

version: 1.4.0
CHANGELOG
  1.4.0  (2026-07-21) LOGGING: (a) logs_summary now gets a row for EVERY module (status=ladder_module,
         num_qubits=module size, Q=parent N) written immediately after each module, plus the run-level
         row (status=ladder, Q=N) which is now ALWAYS written -- success, partial, or total-fail (was
         success-only). (b) New per-run log file logs/rigetti_ladder/run_<run_id>_N<N>.csv (every module
         + aggregate, atomic write) and a cumulative logs/rigetti_ladder/rigetti_ladder_modules.csv
         appended one row per module across all runs. Q and L columns now populated on ladder rows.
  1.3.0  (2026-07-21) PIVOT to MULTI-JOB: one small module per job, sequential, feature-aggregated.
  1.2.0  (2026-07-21) disjoint-module single-job packing (FAILED at total-gate ceiling -> superseded).
  1.1.x  (2026-07-21) metadata dump; reset_free; connected-chain single reservoir (timed out).

COMMANDS
  dry run (safe, 0 credits) -- shows module split, per-module CZ, projected total cost:
    python cloud_runs/rigetti_qcs_capacity_full_qrc.py --N 16

  make 16 then 32 work (the two you asked for first):
    python cloud_runs/rigetti_qcs_capacity_full_qrc.py --submit --confirm --N 16
    python cloud_runs/rigetti_qcs_capacity_full_qrc.py --submit --confirm --N 32

  the full ladder for the story (run each in turn):
    python cloud_runs/rigetti_qcs_capacity_full_qrc.py --submit --confirm --N 64
    python cloud_runs/rigetti_qcs_capacity_full_qrc.py --submit --confirm --N 102
    python cloud_runs/rigetti_qcs_capacity_full_qrc.py --submit --confirm --N 107
"""
from __future__ import annotations

import sys
import time
import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in ("config", "reservoir", "experiments"):
    sys.path.insert(0, str(ROOT / p))
import config_baseline_db as CB          # noqa: E402
import qrc_circuit as C                  # noqa: E402

import warnings as _warnings
import logging as _logging
_warnings.filterwarnings("ignore")
for _n in ("qbraid", "qiskit", "qiskit_qasm3_import", "botocore", "boto3", "urllib3", "braket"):
    _logging.getLogger(_n).setLevel(_logging.ERROR)

__version__ = "1.4.0"

D          = 2
G          = CB.G_DEFAULT
TAU        = 0.30
TROTTER    = 1
COUPLING   = "nn"
L          = 3
J          = CB.ISING["J"]
N_INPUT    = CB.N_INPUT
MODULE_Q   = 8
BASE_SEED  = 1000

RD = getattr(CB, "RIGETTI_DISCOVERY", {})
DEVICE     = "rigetti:rigetti:qpu:cepheus-1-108q"
MAX_QUBITS = RD.get("max_qubits", 107)
RIGETTI_BASIS = ["rx", "rz", "cz"]
QUILC_DANGER_CZ = 85           # per-JOB CZ ceiling (single compile); modules stay well under this
CREDITS_PER_MIN = 12000
PER_MIN_CREDITS_DEFAULT = 12000.0


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


def is_terminal(status):
    s = str(status).upper()
    return any(t in s for t in ("COMPLETED", "DONE", "FAILED", "CANCELLED", "ERROR"))


def module_sizes(N, module_Q):
    """Split N into module sizes of module_Q; a small final remainder (>=4) becomes its own module,
    a tiny one (<4) is absorbed into the last full module so every module is a valid reservoir."""
    n_full = N // module_Q
    rem = N % module_Q
    sizes = [module_Q] * n_full
    if rem >= 4:
        sizes.append(rem)
    elif rem > 0 and sizes:
        sizes[-1] += rem
    elif rem > 0:
        sizes = [rem]
    return sizes


def build_single_module(module_Q, seed, L, trotter, coupling):
    rng = np.random.default_rng(seed)
    angles = np.clip(rng.normal(0.5, 0.15, L), 0.0, 1.0)
    return C.build_perforecast_circuit(D, N_INPUT, module_Q - N_INPUT, J, G, TAU, trotter,
                                       angles, coupling=coupling, measure=True, reset_free=True)


def module_features(counts, module_Q):
    """Per-qubit <Z_i> (module_Q) + all pairwise <Z_i Z_j>. Returns (feature vector, z_rms)."""
    tot = 0
    z = np.zeros(module_Q)
    zz = np.zeros((module_Q, module_Q))
    for bitstring, n in counts.items():
        s = bitstring.replace(" ", "")
        if len(s) != module_Q:
            continue
        bits = np.array([1.0 if b == "0" else -1.0 for b in s])
        z += bits * n
        zz += np.outer(bits, bits) * n
        tot += n
    zm = z / max(tot, 1)
    zzm = zz / max(tot, 1)
    pairwise = [zzm[i, j] for i in range(module_Q) for j in range(i + 1, module_Q)]
    return np.concatenate([zm, np.array(pairwise)]), float(np.sqrt(np.mean(zm ** 2)))


def _ladder_log_dir():
    try:
        d = CB.LOGS_SUMMARY_CSV.parent / "rigetti_ladder"
    except Exception:
        d = HERE.parent / "logs" / "rigetti_ladder"
    d.mkdir(parents=True, exist_ok=True)
    return d


def log_module_row(run_id, N, r, shots, L):
    """Log ONE per-module result: a row in logs_summary (so every module-Q is recorded, status=
    'ladder_module') AND a row in the cumulative per-module CSV. Called immediately after each module
    so nothing is lost if a later module fails."""
    try:
        CB.log_run_summary(
            run_id=f"{run_id}_m{r['idx']}", start_time=CB._utcnow(), end_time=CB._utcnow(),
            duration_s=0.0, script=Path(__file__).stem, device_id=DEVICE, provider="rigetti_qcs",
            backend="QPU", num_qubits=r["mq"], Q=N, L=L,
            n_submitted=1, n_returned=int(r["status"] == "OK"), n_failed=int(r["status"] != "OK"),
            metric_name="z_rms", metric_value=(r["z_rms"] if r["z_rms"] is not None else ""),
            feature_agreement="", verdict=r["status"], status="ladder_module",
            proj_usd=0.0, actual_usd=(float(r["cost"]) if r["cost"] is not None else 0.0),
            notes=(f"parent_N={N} module={r['idx']} Q={r['mq']} job={r['job_id']} "
                   f"cost={r['cost']} exec_ms={r['exec']} shots={shots} L={L}"))
    except Exception as e:
        log(f"  (per-module logs_summary write failed: {type(e).__name__}: {str(e)[:80]})", 2)
    import csv
    cum = _ladder_log_dir() / "rigetti_ladder_modules.csv"
    new = not cum.exists()
    try:
        with open(cum, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["run_id", "N", "module_idx", "module_Q", "job_id", "z_rms",
                            "cost_credits", "exec_ms", "status", "shots", "L"])
            w.writerow([run_id, N, r["idx"], r["mq"], r["job_id"], r["z_rms"],
                        r["cost"], r["exec"], r["status"], shots, L])
    except Exception as e:
        log(f"  (cumulative module CSV write failed: {type(e).__name__})", 2)


def write_run_log(run_id, N, sizes, module_rows, z_rms_mean, total_cost, shots, L):
    """Write a dedicated per-run log file (one file per ladder rung): every module + the aggregate.
    Atomic tmp -> replace."""
    import csv, os
    run_file = _ladder_log_dir() / f"run_{run_id}_N{N}.csv"
    tmp = run_file.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "N", "module_idx", "module_Q", "job_id", "z_rms",
                    "cost_credits", "exec_ms", "status"])
        for r in module_rows:
            w.writerow([run_id, N, r["idx"], r["mq"], r["job_id"], r["z_rms"],
                        r["cost"], r["exec"], r["status"]])
        w.writerow([])
        w.writerow(["AGGREGATE", "N", "modules_ok", "z_rms_mean", "total_cost_credits", "shots", "L"])
        w.writerow(["", N, sum(1 for r in module_rows if r["status"] == "OK"),
                    round(z_rms_mean, 4), round(total_cost, 2), shots, L])
    os.replace(tmp, run_file)
    return run_file


def submit_and_wait(device, tqc, shots, module_idx, poll_interval, timeout):
    """Submit ONE module job and block until terminal. Returns (counts|None, job_id, real_cost,
    exec_dur, ok)."""
    try:
        job = device.run(tqc, shots=shots)
    except Exception as e:
        log(f"  module {module_idx}: submit FAILED: {type(e).__name__}: {str(e)[:180]}", 1)
        return None, None, None, None, False
    job_id = getattr(job, "id", None)
    log(f"  module {module_idx}: submitted {job_id}", 1)

    t0 = time.time()
    last = None
    while True:
        try:
            status = job.status()
        except Exception as e:
            log(f"  module {module_idx}: status() failed: {type(e).__name__}: {str(e)[:120]}", 1)
            return None, job_id, None, None, False
        if str(status).upper() != str(last).upper():
            log(f"  module {module_idx}: {status}  (elapsed {time.time()-t0:.0f}s)", 1)
            last = status
        if is_terminal(status):
            break
        if time.time() - t0 > timeout:
            log(f"  module {module_idx}: TIMEOUT after {timeout}s -- retrieve later with {job_id}", 1)
            return None, job_id, None, None, False
        time.sleep(poll_interval)

    meta = None
    try:
        mf = getattr(job, "metadata", None)
        meta = mf() if callable(mf) else mf
    except Exception:
        meta = None
    real_cost = meta.get("cost") if isinstance(meta, dict) else None
    exec_dur = (meta.get("timeStamps") or {}).get("executionDuration") if isinstance(meta, dict) else None

    if "COMPLET" not in str(status).upper() and "DONE" not in str(status).upper():
        # surface the failure reason
        if isinstance(meta, dict):
            for k in ("error", "errorMessage", "statusText", "failureReason", "reason", "message"):
                if meta.get(k):
                    log(f"  module {module_idx}: ERROR ({k}): {meta[k]}", 2)
        log(f"  module {module_idx}: did NOT complete ({status}); cost={real_cost}. If this is a quilc "
            f"timeout, lower --module-Q or --L.", 1)
        return None, job_id, real_cost, exec_dur, False

    try:
        counts = job.result().data.get_counts()
    except Exception as e:
        log(f"  module {module_idx}: result() failed: {type(e).__name__}: {str(e)[:120]}", 1)
        return None, job_id, real_cost, exec_dur, False
    return counts, job_id, real_cost, exec_dur, True


def main():
    ap = argparse.ArgumentParser(description="Rigetti QCS multi-job modular reservoir (safe dry-run by default)")
    ap.add_argument("--N", type=int, default=16, help="target total qubits across modules (ladder rung)")
    ap.add_argument("--module-Q", type=int, default=MODULE_Q, help=f"qubits per module-job (default {MODULE_Q})")
    ap.add_argument("--L", type=int, default=L, help=f"window length (default {L})")
    ap.add_argument("--trotter", type=int, default=TROTTER)
    ap.add_argument("--coupling", type=str, default=COUPLING)
    ap.add_argument("--shots", type=int, default=100)
    ap.add_argument("--submit", action="store_true", help="actually submit -- REAL qBraid credits. Needs --confirm.")
    ap.add_argument("--confirm", action="store_true", help="required alongside --submit")
    ap.add_argument("--poll-interval", type=int, default=15)
    ap.add_argument("--timeout", type=int, default=600)
    a = ap.parse_args()

    if a.N > MAX_QUBITS:
        print(f"ABORTING: N={a.N} exceeds max_qubits={MAX_QUBITS}.")
        return

    sizes = module_sizes(a.N, a.module_Q)
    N_actual = sum(sizes)
    run_id = CB.new_run_id()
    t0 = time.time()
    per_min = float(CB.load_calibration(DEVICE).get("per_minute_credits", PER_MIN_CREDITS_DEFAULT))

    log("=" * 92)
    log(f"RIGETTI QCS MODULAR QRC (multi-job)  v{__version__}   run={run_id}   device={CB.device_tag(DEVICE)}")
    log("=" * 92)
    log(f"  target N={a.N} -> {len(sizes)} module-jobs, sizes={sizes} (total {N_actual})  "
        f"L={a.L}  coupling={a.coupling}", 1)

    # per-module circuit stats + per-job / total cost projection (dry run shows this, no spend)
    from qiskit import transpile
    err, src = CB.device_2q_error(DEVICE)
    proj_total = 0.0
    max_cz = 0
    tqcs = []
    for m, mq in enumerate(sizes):
        qc = build_single_module(mq, BASE_SEED + m, a.L, a.trotter, a.coupling)
        tqc = transpile(qc, basis_gates=RIGETTI_BASIS, optimization_level=3)
        tqcs.append(tqc)
        cz = sum(v for k, v in tqc.count_ops().items() if k in ("cz", "cx", "ecr"))
        g = sum(tqc.count_ops().values())
        max_cz = max(max_cz, cz)
        per_shot = 750e-6 + tqc.depth() * 55e-9 + mq * 1e-6
        proj_total += (per_shot * a.shots + 5e-3) / 60.0 * per_min
        if m == 0 or mq != sizes[0]:
            log(f"  module size {mq}: depth={tqc.depth()}  CZ={cz}  gates={g}  "
                f"survival~{(1-err)**cz:.0%}  {'OK' if cz < QUILC_DANGER_CZ else 'ABOVE CEILING'}", 2)
    log(f"  per-job CZ max = {max_cz} (ceiling {QUILC_DANGER_CZ}); {len(sizes)} jobs x {a.shots} shots", 1)
    log(f"  PROJECTED TOTAL cost ~ {proj_total:.0f} credits ({len(sizes)} jobs, ~{proj_total/len(sizes):.0f} each) "
        f"-- estimate; real cost summed from job.metadata", 1)
    if max_cz >= QUILC_DANGER_CZ:
        log(f"  WARNING: a module has {max_cz} CZ >= {QUILC_DANGER_CZ} -> risks quilc timeout. Lower --module-Q or --L.", 1)

    if not (a.submit and a.confirm):
        log("=" * 92)
        log("DRY RUN ONLY -- no network call, 0 credits spent.  Add --submit --confirm to run the ladder rung.")
        return

    # live cap check (single call)
    try:
        from qbraid.runtime import QbraidProvider
        device = QbraidProvider().get_device(DEVICE)
        live_cap = getattr(device, "num_qubits", None) or getattr(getattr(device, "profile", None), "num_qubits", None)
        log(f"  live device.num_qubits: {live_cap}", 1)
    except Exception as e:
        log(f"  could not init device ({type(e).__name__}: {e}) -- aborting.", 1)
        return

    log("=" * 92)
    log(f"  SUBMITTING {len(sizes)} SEQUENTIAL module-jobs for N={N_actual}, projected ~{proj_total:.0f} credits.")

    all_feats, z_rms_list, costs, exec_durs, job_ids, n_ok = [], [], [], [], [], 0
    module_rows = []
    for m, (mq, tqc) in enumerate(zip(sizes, tqcs)):
        log(f"--- module {m+1}/{len(sizes)}  (Q={mq}) ---")
        counts, job_id, cost, exec_dur, ok = submit_and_wait(
            device, tqc, a.shots, m, a.poll_interval, a.timeout)
        job_ids.append(str(job_id))
        if cost is not None:
            costs.append(float(cost))
        if exec_dur is not None:
            exec_durs.append(exec_dur)
        z_rms = None
        if ok:
            feat, z_rms = module_features(counts, mq)
            all_feats.append(feat)
            z_rms_list.append(z_rms)
            n_ok += 1
            log(f"  module {m}: OK  z_rms={z_rms:.3f}  cost={cost}  exec={exec_dur}ms  ({len(feat)} features)", 1)
        else:
            log(f"  module {m} failed -- continuing with the modules that succeeded.", 1)
        row = {"idx": m, "mq": mq, "job_id": str(job_id),
               "z_rms": (round(z_rms, 4) if z_rms is not None else None),
               "cost": cost, "exec": exec_dur, "status": ("OK" if ok else "FAIL")}
        module_rows.append(row)
        log_module_row(run_id, N_actual, row, a.shots, a.L)   # LOG EVERY module immediately

    total_cost = sum(costs)
    z_rms_mean = float(np.mean(z_rms_list)) if z_rms_list else 0.0
    if all_feats:
        combined = np.concatenate(all_feats)
        out = HERE / f"rigetti_qcs_ladder_N{N_actual}_{n_ok}mods_{run_id}.npz"
        np.savez(out, features=combined, z_rms=np.array(z_rms_list), sizes=np.array(sizes),
                 N=N_actual, n_modules_ok=n_ok, job_ids=np.array(job_ids, dtype=object),
                 costs=np.array(costs), total_cost=total_cost, shots=a.shots, L=a.L)
        log("=" * 92)
        log(f"  N={N_actual}: {n_ok}/{len(sizes)} modules OK | aggregate {combined.shape[0]} features | "
            f"mean z_rms={z_rms_mean:.3f} | per-module z_rms={[round(z,3) for z in z_rms_list]}", 0)
        log(f"  REAL total cost = {total_cost:.1f} credits over {len(costs)} jobs "
            f"(exec {sum(int(e) for e in exec_durs)} ms)", 0)
        log(f"  saved -> {out.name}  (aggregate features -> Ridge readout)", 0)
    else:
        log("=" * 92)
        log(f"  N={N_actual}: 0/{len(sizes)} modules returned. Total spent ~{total_cost:.1f} credits.", 0)

    # ALWAYS: per-run detail log + one run-level logs_summary row (success, partial, or total-fail),
    # with Q populated so the ladder rung is keyable (num_qubits carries it too).
    run_file = write_run_log(run_id, N_actual, sizes, module_rows, z_rms_mean, total_cost, a.shots, a.L)
    log(f"  per-run log -> {run_file}", 1)
    log(f"  cumulative per-module rows -> {(_ladder_log_dir() / 'rigetti_ladder_modules.csv').name}", 1)
    CB.log_run_summary(
        run_id=run_id, start_time=CB._utcnow(), end_time=CB._utcnow(),
        duration_s=round(time.time() - t0, 1), script=Path(__file__).stem, device_id=DEVICE,
        provider="rigetti_qcs", backend="QPU", num_qubits=N_actual, Q=N_actual, L=a.L,
        n_submitted=len(sizes), n_returned=n_ok, n_failed=len(sizes) - n_ok,
        metric_name="z_rms_mean", metric_value=round(z_rms_mean, 4),
        feature_agreement="", verdict=("STRUCTURE" if (n_ok and z_rms_mean > 0.05)
                                       else ("NOISE-FLOOR" if n_ok else "ALL-FAIL")),
        status="ladder", proj_usd=0.0, actual_usd=total_cost,
        notes=(f"N={N_actual} modules={sizes} ok={n_ok}/{len(sizes)} L={a.L} shots={a.shots}; "
               f"z_rms={[round(z,3) for z in z_rms_list]}; total_cost={total_cost}"))
    log("=" * 92)
    log(f"DONE in {time.time()-t0:.1f}s. logs_summary: 1 run row (status=ladder) + "
        f"{len(module_rows)} module rows (status=ladder_module).", 0)


if __name__ == "__main__":
    main()
