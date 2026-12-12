#!/usr/bin/env python3
"""
cloud_runs/iqm_emerald_modular_submit.py
==========================================
3-MODULE Emerald submission -- 3 independent reservoirs (different random realization each),
submitted as 3 SEQUENTIAL tasks (Emerald's ~53-54 usable qubits can't fit more than one module
this size at once, unlike Cepheus's multiplexed single-task packing), aggregated at the FEATURE
level into one combined vector for the existing Ridge-regularized readout.

Module size is a flag, not two scripts -- same architecture either way:
  --module-size 34   (comfortable ~18% margin per module)
  --module-size 50    (comfortable ~8% margin per module)
Cost is IDENTICAL either way: Emerald bills per-shot/per-task, not per-qubit, so 3x34 and 3x50
both cost 3 x $62 = $186 for a 200-shot pass (or 3 x ~$38 smoke with --smoke).

WHY 3 SEPARATE TASKS, NOT 1 (recap from the workshop discussion) -------------------------------
A single reservoir already uses nearly the whole chip at Q=50-53. 3x34=102 or 3x50=150 both
exceed the ~53-54 qubit ceiling, so there is no single-task multiplex option here the way there
was on Cepheus (3x34=102 <= 107). Each module is submitted, waited on, and retrieved in turn.

WHY EACH MODULE USES A DIFFERENT RESERVOIR REALIZATION -----------------------------------------
Per the workshop recommendation: 3 identical circuits would just be extra shots on the same
information. Each module here uses a different angle-sequence seed (1000, 1001, 1002), so they
sample genuinely different points in the reservoir's dynamics -- same spirit as the existing
Q30/6-module design. NOTE: only the input-encoding angles differ between modules here, not the
Ising coupling itself (still ring, same J/g/tau) -- flagging this explicitly in case the actual
Q30 modular design varies coupling too; easy to extend if so.

FEATURE EXTRACTION ------------------------------------------------------------------------------
Computes the standard shot-based correlator set directly from measurement_counts: per-qubit
mean <Z_i> (Q features) + all pairwise correlators <Z_i Z_j> (Q*(Q-1)/2 features) -- the
O(shots x qubits^2) correlator approach referenced throughout this project's discovery probes.
This is self-contained (does not assume any specific qrc_circuit.py decode function this script
hasn't seen) -- feed the saved combined vector into your existing Ridge readout pipeline
separately. Each module's raw result is also saved individually.

SAFETY (same architecture as iqm_emerald_submit.py, all bugs found this session already fixed):
  - dry run by default, no --submit/--confirm = no network call, $0 spent
  - live qubit-count check before every module (config metadata can go stale, as it did: 54 -> 53)
  - is_terminal() uses substring match (JobStatus.COMPLETED bug from the single-module run, fixed
    here from the start, not discovered live again)
  - blocks and waits for EACH module in turn before submitting the next -- fully sequential,
    no fire-and-forget anywhere in this script

version: 1.0.0
CHANGELOG
  1.0.0  (2026-07-13) initial: 3-module sequential submission + feature-level aggregation,
         module size configurable (34 or 50) via --module-size, all fixes from the single-module
         session (live qubit check, is_terminal substring match, mandatory blocking wait) built in
         from the start rather than discovered live.

COMMANDS
  dry run, 3x34 (safe, $0, repeat as needed):
    python cloud_runs/iqm_emerald_modular_submit.py --module-size 34

  dry run, 3x50:
    python cloud_runs/iqm_emerald_modular_submit.py --module-size 50

  first real submission, 3x34, cheap smoke shots (~3 x $38 = $114):
    python cloud_runs/iqm_emerald_modular_submit.py --module-size 34 --submit --confirm --smoke

  full production, 3x34 (~3 x $62 = $186), only after the smoke pass looks sane:
    python cloud_runs/iqm_emerald_modular_submit.py --module-size 34 --submit --confirm

  full production, 3x50 (same cost, ~$186 -- Emerald bills per-shot/task, not per-qubit):
    python cloud_runs/iqm_emerald_modular_submit.py --module-size 50 --submit --confirm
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
import qrc_circuit as C                  # noqa: E402  SAME builder as every other script -- no new circuit code

import warnings as _warnings
import logging as _logging
_warnings.filterwarnings("ignore")
for _n in ("qbraid", "qiskit", "qiskit_qasm3_import", "botocore", "boto3", "urllib3", "braket"):
    _logging.getLogger(_n).setLevel(_logging.ERROR)

__version__ = "1.0.0"

D          = 2
G          = CB.G_DEFAULT
TAU        = 0.30
TROTTER    = 1                 # frontier-sweep winner
COUPLING   = "ring"            # frontier-sweep winner
L          = 5                 # frontier-sweep winner
J          = CB.ISING["J"]
N_INPUT    = CB.N_INPUT
ED         = CB.IQM_EMERALD_DISCOVERY
DEVICE     = ED["device_id"]
IQM_BASIS  = ["rz", "rx", "ry", "cz"]
MODULE_SEEDS = [1000, 1001, 1002, 1003, 1004]   # one per module, up to 5; different from the
                                                  # single-module run's seed=0 and from each other


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


def is_terminal(status):
    """FIX carried over from iqm_emerald_poll.py v1.1.1 / iqm_emerald_submit.py v1.2.1: enum
    str() is 'JobStatus.COMPLETED', not bare 'COMPLETED' -- substring match, not exact match."""
    s = str(status).upper()
    return any(term in s for term in ("COMPLETED", "DONE", "FAILED", "CANCELLED", "ERROR"))


def _build_window_angles(seed, n_steps):
    rng = np.random.default_rng(seed)
    return np.clip(rng.normal(0.5, 0.15, n_steps), 0.0, 1.0)


def build_module_circuit(Q, seed):
    """SAME builder every script in this project uses -- only the angle seed differs per module."""
    angles = _build_window_angles(seed, L)
    return C.build_perforecast_circuit(D, N_INPUT, Q - N_INPUT, J, G, TAU, TROTTER,
                                       angles, coupling=COUPLING, measure=True)


def correlator_features(counts, Q):
    """Standard shot-based correlator set: per-qubit <Z_i> (Q features) + all pairwise <Z_i Z_j>
    (Q*(Q-1)/2 features), computed directly from measurement_counts. Self-contained -- does not
    assume any unseen qrc_circuit.py decode function. bit '0' -> +1, '1' -> -1."""
    total_shots = sum(counts.values())
    z_sum = np.zeros(Q)
    zz_sum = np.zeros((Q, Q))
    for bitstring, n in counts.items():
        bits = np.array([1.0 if b == "0" else -1.0 for b in bitstring])
        if bits.shape[0] != Q:
            continue   # defensive: skip malformed keys rather than crash on a shape mismatch
        z_sum += bits * n
        zz_sum += np.outer(bits, bits) * n
    z_mean = z_sum / total_shots
    zz_mean = zz_sum / total_shots
    pairwise = [zz_mean[i, j] for i in range(Q) for j in range(i + 1, Q)]
    return np.concatenate([z_mean, np.array(pairwise)])


def submit_and_wait(qc, shots, poll_interval, timeout, module_idx):
    """Submit ONE module and block until it completes. Reuses the exact device.run() pattern
    already proven working this session (the $62 Q=53 job completed and returned correctly)."""
    from qbraid.runtime import QbraidProvider
    device = QbraidProvider().get_device(DEVICE)
    job = device.run(qc, shots=shots)
    job_id = getattr(job, "id", None)
    log(f"  module {module_idx}: job submitted: {job_id}", 1)

    t0 = time.time()
    last_status = None
    while True:
        status = job.status()
        if str(status).upper() != str(last_status).upper():
            log(f"  module {module_idx}: status: {status}  (elapsed {time.time()-t0:.0f}s)", 1)
            last_status = status
        if is_terminal(status):
            break
        if time.time() - t0 > timeout:
            log(f"  module {module_idx}: TIMEOUT after {timeout}s, still '{status}'. Job keeps "
                f"running -- retrieve later with:", 1)
            log(f"    python cloud_runs/iqm_emerald_poll.py --job-id {job_id}", 2)
            return None, job_id
        time.sleep(poll_interval)

    result = job.result()
    return result, job_id


def main():
    ap = argparse.ArgumentParser(description="3-module Emerald submission (safe dry-run by default)")
    ap.add_argument("--module-size", type=int, required=True, choices=[34, 50],
                     help="qubits per module (34 or 50 -- both fit safely under the live cap)")
    ap.add_argument("--n-modules", type=int, default=3)
    ap.add_argument("--submit", action="store_true", help="actually submit -- REAL MONEY. Requires --confirm too.")
    ap.add_argument("--confirm", action="store_true", help="required alongside --submit")
    ap.add_argument("--smoke", action="store_true", help="small smoke shot count instead of full production")
    ap.add_argument("--poll-interval", type=int, default=20)
    ap.add_argument("--timeout", type=int, default=7200)
    a = ap.parse_args()

    run_id = CB.new_run_id()
    log("=" * 92)
    log(f"IQM EMERALD MODULAR SUBMIT  v{__version__}   run={run_id}   device={CB.device_tag(DEVICE)}")
    log("=" * 92)
    log(f"  config: {a.n_modules} x Q={a.module_size}  coupling={COUPLING}  L={L}  Trotter={TROTTER}")

    # live qubit-count check (same fix as iqm_emerald_submit.py v1.1.2, applied from the start here)
    live_cap = None
    try:
        from qbraid.runtime import QbraidProvider
        live_device = QbraidProvider().get_device(DEVICE)
        live_cap = getattr(live_device, "num_qubits", None) or getattr(getattr(live_device, "profile", None), "num_qubits", None)
    except Exception as e:
        log(f"  WARNING: could not verify live qubit count ({type(e).__name__}: {e}) -- proceeding unverified.", 1)
    if live_cap is not None and a.module_size > live_cap:
        log(f"ABORTING: module size {a.module_size} exceeds the LIVE device qubit count ({live_cap}).")
        return

    from qiskit import transpile
    err, src = CB.device_2q_error(DEVICE)
    floor = ED["sweep"]["fid_floor"]
    shots = 50 if a.smoke else ED["shots"]
    per_module_cost = CB.device_cost(DEVICE, shots=shots, tasks=1)
    total_cost = per_module_cost * a.n_modules

    log(f"  PER-MODULE PROJECTION (all {a.n_modules} modules use the same size/config):", 1)
    for i in range(a.n_modules):
        qc = build_module_circuit(a.module_size, MODULE_SEEDS[i])
        tqc = transpile(qc, basis_gates=IQM_BASIS + ["reset"], optimization_level=1)
        two_q = sum(v for k, v in tqc.count_ops().items() if k in ("cz", "cx", "ecr"))
        fid = (1.0 - err) ** two_q
        n_features = a.module_size + a.module_size * (a.module_size - 1) // 2
        log(f"    module {i} (seed={MODULE_SEEDS[i]}): depth={tqc.depth()}  2q-gates={two_q}  "
            f"fid~{fid:.2%}  ({'OK' if fid >= floor else 'BELOW FLOOR'})  "
            f"-> {n_features} correlator features", 2)
        if fid < floor:
            log(f"ABORTING: module {i} projected fidelity is below the {floor:.0%} floor.")
            return

    log(f"  shots/module: {shots} ({'SMOKE' if a.smoke else 'full production'})   "
        f"cost/module: ${per_module_cost:.2f}   TOTAL for {a.n_modules} modules: ${total_cost:.2f}", 1)

    if not (a.submit and a.confirm):
        log("=" * 92)
        log("DRY RUN ONLY -- no network call made, nothing submitted, $0 spent.")
        log(f"  To actually submit: add both --submit --confirm{' --smoke (recommended first)' if not a.smoke else ''}")
        return

    log("=" * 92)
    log(f"  SUBMITTING {a.n_modules} REAL PAID JOBS SEQUENTIALLY: {shots} shots each on {DEVICE}, "
        f"total projected ${total_cost:.2f}. You passed --submit --confirm, proceeding.")

    module_features = []
    module_job_ids = []
    for i in range(a.n_modules):
        log(f"--- module {i+1}/{a.n_modules} ---")
        qc = build_module_circuit(a.module_size, MODULE_SEEDS[i])
        tqc = transpile(qc, basis_gates=IQM_BASIS + ["reset"], optimization_level=1)
        result, job_id = submit_and_wait(tqc, shots, a.poll_interval, a.timeout, i)
        module_job_ids.append(job_id)
        if result is None:
            log(f"  module {i}: TIMED OUT before completion -- stopping here. Modules already "
                f"completed are still saved below; retrieve this one with iqm_emerald_poll.py "
                f"once it finishes, then re-run this script's feature step manually.")
            break
        counts = result.data.get_counts()
        feats = correlator_features(counts, a.module_size)
        module_features.append(feats)
        out_path = HERE / f"emerald_module{i}_{job_id.split('-')[-1]}.txt"
        out_path.write_text(str(result))
        log(f"  module {i}: COMPLETE, {len(feats)} features extracted, raw result -> {out_path}", 1)

    if module_features:
        combined = np.concatenate(module_features)
        out_path = HERE / f"emerald_modular_Q{a.module_size}x{len(module_features)}_{run_id}.npz"
        np.savez(out_path, combined=combined,
                 **{f"module_{i}": f for i, f in enumerate(module_features)},
                 job_ids=np.array(module_job_ids, dtype=object))
        log("=" * 92)
        log(f"  {len(module_features)}/{a.n_modules} modules complete. Combined feature vector: "
            f"{combined.shape[0]} features -> saved to {out_path}")
        log(f"  Feed this into your existing Ridge readout pipeline separately -- this script "
            f"stops at feature extraction, does not retrain/score.")
    CB.log_job(__file__, run_id, DEVICE, f"modular_submit_{a.module_size}", "done")


if __name__ == "__main__":
    main()
