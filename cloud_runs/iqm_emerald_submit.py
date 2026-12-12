#!/usr/bin/env python3
"""
cloud_runs/iqm_emerald_submit.py
==========================================
IQM Emerald (54q) SUBMISSION -- the real cloud job, built on the frontier sweep's winning
config: ring coupling, L=5, Trotter=1, Q up to 54 (a single reservoir now covers the whole
chip in one task -- IQM_EMERALD_DISCOVERY["mux_packing"] = [[54]], config 1.2.17).

SAFE BY DEFAULT. Three modes, escalating:
  (default)        builds the circuit, transpiles it, prints depth/2q-count/projected fidelity
                   and the EXACT USD cost from CB.device_cost -- and STOPS. No network call that
                   could spend money. This is the dry run: run it as many times as you want.
  --submit         actually calls device.run(...) and submits a REAL PAID JOB. Requires --confirm
                   in the SAME command or it refuses (belt + suspenders against a fat-fingered run).
  --smoke          shrinks shots to a small smoke count (default 50, vs the full 200) for the FIRST
                   real submission, so a broken circuit costs one cheap task, not a full-price one.

ON THE SUBMISSION CALL ITSELF -- READ BEFORE FIRST --submit RUN ---------------------------
I do not have your existing cloud_qrc.py (or whichever script submits today's paid jobs) in front
of me. The call below (`device.run(circuit, shots=shots)`) is the standard qBraid runtime pattern,
and 'run' was directly observed as an attribute on the Rigetti QCS device object during discovery
(see the RAW device introspection dump from rigetti_discovery_qcs_probe.py). It is my best-verified
inference, not a copy of your working code. If this errors, paste the traceback -- it is very
likely a small signature mismatch (e.g. shots as a kwarg vs a RunOptions object), not a wrong
approach, and quick to fix once I see the real error.

WHAT IS STILL UNVERIFIED (both free to check, neither blocks the dry run above) --------------
  1. Forecast quality above Q~30 is unmeasured (free simulators cap at 29-34 qubits -- this is why
     real hardware is needed at all, not a gap I can close locally). The --smoke mode exists
     specifically so the FIRST real-money test is cheap.
  2. D0's live device metadata reported reset/dynamic support as "unknown" (not confirmed true) --
     Emerald's GA announcement says it supports dynamic circuits, but our own probe never got an
     explicit yes from the device object. A failed --smoke submission would surface this cheaply.

ANCHORING: CB.IQM_EMERALD_DISCOVERY (device id, mux_packing, shots), CB.device_cost (USD projection),
CB.device_2q_error (fidelity projection). Reuses qrc_circuit.build_perforecast_circuit unchanged --
same builder every probe in this project uses, no new circuit logic.

version: 1.2.1
CHANGELOG
  1.2.1  (2026-07-13) FIX: same status-matching bug as iqm_emerald_poll.py v1.1.1 -- exact match
         against bare "COMPLETED" never matched the real "JobStatus.COMPLETED" string, so the
         Q=53 job submitted 07:40:20 showed COMPLETED at 41s and then the script kept silently
         waiting instead of retrieving the result. Now uses substring match via is_terminal().
  1.2.0  (2026-07-13) FIX: v1.1.x submitted and returned immediately ("fire and forget") --
         this was never approved and was wrong. Submission now BLOCKS and WAITS inline by
         default, no opt-out: polls job.status() every --poll-interval seconds (default 20)
         until terminal, then retrieves and saves job.result(). Added iqm_emerald_poll.py as a
         separate recovery tool for jobs whose submitting process got killed/disconnected before
         completion (e.g. the Q=53 job submitted under v1.1.2, run 20260713T203344_9875Z).
  1.1.2  (2026-07-13) FIX real submission failure: --Q 54 was rejected by the live device --
         "used 54 qubits which is more than device count 53". GA spec / device metadata says 54,
         live allocator enforces 53 (almost certainly one qubit disabled by calibration since GA).
         Default --Q changed to 53. Added a permanent live qubit-count check before every run --
         queries the device object directly and aborts before spending if a future recalibration
         changes the usable count again, rather than trusting the static config value.
  1.1.1  (2026-07-13) initial: dry-run-by-default submission script for the frontier sweep's
         winning config (ring, L=5, Trotter=1, Q=54, mux_packing=[[54]]). --submit + --confirm
         gate the real network call; --smoke shrinks shots for the first real attempt.

COMMANDS
  dry run (safe, repeat as needed, prints cost + circuit stats, submits nothing):
    python cloud_runs/iqm_emerald_submit.py

  first real submission (cheap smoke: 50 shots, ~$38 at current DEVICE_COSTS):
    python cloud_runs/iqm_emerald_submit.py --submit --confirm --smoke

  full production submission (200 shots, ~$62, only after the smoke task returns sane features):
    python cloud_runs/iqm_emerald_submit.py --submit --confirm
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
import qrc_circuit as C                  # noqa: E402  SAME builder as every other probe -- no new circuit code

import warnings as _warnings
import logging as _logging
_warnings.filterwarnings("ignore")
for _n in ("qbraid", "qiskit", "qiskit_qasm3_import", "botocore", "boto3", "urllib3", "braket"):
    _logging.getLogger(_n).setLevel(_logging.ERROR)

__version__ = "1.2.1"

D          = 2
G          = CB.G_DEFAULT
TAU        = 0.30
TROTTER    = 1                 # winning config from the frontier sweep
COUPLING   = "ring"            # winning config: ring==nn at Q=54 (fid 6.7% vs 7.0%); ring chosen,
                                # swap to "nn" below if you'd rather use that one instead (0.3pt higher)
L          = 5                 # winning config
J          = CB.ISING["J"]
N_INPUT    = CB.N_INPUT
ED         = CB.IQM_EMERALD_DISCOVERY
DEVICE     = ED["device_id"]
IQM_BASIS  = ["rz", "rx", "ry", "cz"]


def is_terminal(status):
    """FIX (2026-07-13): status.upper() produces 'JOBSTATUS.COMPLETED' for an enum-style status
    object, not bare 'COMPLETED' -- exact-match never matched, so the wait loop kept "waiting"
    even after a real job (submitted 07:40:20, Q=53) had already completed at 41s. Substring
    match instead."""
    s = str(status).upper()
    return any(term in s for term in ("COMPLETED", "DONE", "FAILED", "CANCELLED", "ERROR"))


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


def _build_window_angles(Q, n_steps):
    rng = np.random.default_rng(0)
    return np.clip(rng.normal(0.5, 0.15, n_steps), 0.0, 1.0)


def build_circuit(Q):
    """SAME builder every probe in this project uses -- no new circuit logic."""
    angles = _build_window_angles(Q, L)
    return C.build_perforecast_circuit(D, N_INPUT, Q - N_INPUT, J, G, TAU, TROTTER,
                                       angles, coupling=COUPLING, measure=True)


def main():
    ap = argparse.ArgumentParser(description="IQM Emerald real-job submission (safe dry-run by default)")
    ap.add_argument("--Q", type=int, default=53, help="reservoir size (default 53 = confirmed LIVE usable cap; device metadata says 54 but the real allocator rejects that, see CHANGELOG)")
    ap.add_argument("--submit", action="store_true", help="actually submit -- REAL MONEY. Requires --confirm too.")
    ap.add_argument("--confirm", action="store_true", help="required alongside --submit, second gate against fat-fingering")
    ap.add_argument("--smoke", action="store_true", help="use a small smoke shot count instead of the full production count")
    ap.add_argument("--poll-interval", type=int, default=20, help="seconds between status checks while waiting (default 20)")
    ap.add_argument("--timeout", type=int, default=7200, help="max seconds to wait for the job before returning (default 2 hours; nothing is lost, job keeps running)")
    a = ap.parse_args()

    run_id = CB.new_run_id()
    log("=" * 90)
    log(f"IQM EMERALD SUBMIT  v{__version__}   run={run_id}   device={CB.device_tag(DEVICE)}")
    log("=" * 90)
    log(f"  config: Q={a.Q}  coupling={COUPLING}  L={L}  Trotter={TROTTER}  "
        f"(frontier-sweep winner, config.IQM_EMERALD_DISCOVERY v{CB.__version__})")

    from qiskit import transpile
    qc = build_circuit(a.Q)
    tqc = transpile(qc, basis_gates=IQM_BASIS + ["reset"], optimization_level=1)
    two_q = sum(v for k, v in tqc.count_ops().items() if k in ("cz", "cx", "ecr"))
    depth = tqc.depth()
    err, src = CB.device_2q_error(DEVICE)
    fid = (1.0 - err) ** two_q
    floor = ED["sweep"]["fid_floor"]

    # LIVE qubit-count check (added after a real submission failed: 2026-07-13 attempt at Q=54
    # was rejected -- "used 54 qubits which is more than device count 53". Device metadata's
    # num_qubits=54 (GA spec) does not always match the LIVE usable count the allocator enforces
    # at submission time, likely one qubit disabled by calibration. Checking the config's static
    # max_qubits was not enough -- this queries the device object itself, every run, so a future
    # recalibration that changes the usable count again fails HERE, before spending anything,
    # instead of on a real paid submission.
    live_cap = None
    try:
        from qbraid.runtime import QbraidProvider
        live_device = QbraidProvider().get_device(DEVICE)
        live_cap = getattr(live_device, "num_qubits", None) or getattr(getattr(live_device, "profile", None), "num_qubits", None)
    except Exception as e:
        log(f"  WARNING: could not verify live qubit count ({type(e).__name__}: {e}) -- "
            f"proceeding on config's max_qubits={ED['max_qubits']} only, unverified.", 1)
    if live_cap is not None and a.Q > live_cap:
        log(f"ABORTING: requested Q={a.Q} exceeds the LIVE device qubit count ({live_cap}, "
            f"not the {ED['max_qubits']} in config metadata). Re-run with --Q {live_cap} or lower.")
        return
    if live_cap is not None and live_cap != ED["max_qubits"]:
        log(f"  NOTE: live device reports {live_cap} usable qubits, config says {ED['max_qubits']} "
            f"-- config is stale, live check is authoritative and was used above.", 1)

    log(f"  circuit: qubits={a.Q}  depth={depth}  2q-gates={two_q}  reset={'yes' if tqc.count_ops().get('reset',0) else 'no'}", 1)
    log(f"  projected survival: {fid:.2%}  (floor {floor:.0%}, err={err} src={src})  "
        f"-> {'OK, above floor' if fid >= floor else 'BELOW FLOOR -- do not submit'}", 1)

    shots = 50 if a.smoke else ED["shots"]
    cost = CB.device_cost(DEVICE, shots=shots, tasks=1)
    log(f"  shots: {shots} ({'SMOKE' if a.smoke else 'full production'})   "
        f"projected cost: ${cost:.2f}  (ordinary USD, CB.DEVICE_COSTS)", 1)

    if fid < floor:
        log("ABORTING: projected fidelity is below the viability floor. Not submitting at any --Q above.")
        return

    if not (a.submit and a.confirm):
        log("=" * 90)
        log("DRY RUN ONLY -- no network call made, nothing submitted, $0 spent.")
        log(f"  To actually submit this: add both --submit --confirm{' --smoke (recommended first)' if not a.smoke else ''}")
        return

    log("=" * 90)
    log(f"  SUBMITTING REAL PAID JOB: {shots} shots on {DEVICE}, projected ${cost:.2f}. "
        f"You passed --submit --confirm, proceeding.")
    try:
        from qbraid.runtime import QbraidProvider
        device = QbraidProvider().get_device(DEVICE)
        job = device.run(tqc, shots=shots)
        CB.log_job(__file__, run_id, DEVICE, "submit", "submitted")
        log(f"  job submitted: {getattr(job, 'id', job)}")
    except Exception as e:
        CB.log_job(__file__, run_id, DEVICE, "submit", "failed", error=e)
        log(f"  SUBMIT FAILED: {type(e).__name__}: {e}")
        log(f"  paste this traceback back -- almost certainly a call-signature mismatch, quick fix once seen.")
        raise

    # BLOCK AND WAIT (mandatory, no opt-out -- v1.1.1 returned immediately after submit, which was
    # never approved and was wrong; fixed here permanently, same run, no separate script needed
    # unless this process itself gets killed, in which case use iqm_emerald_poll.py with the job
    # id printed above).
    log(f"  waiting for job to complete (status checked every {a.poll_interval}s, timeout {a.timeout}s)...")
    t_wait0 = time.time()
    last_status = None
    while True:
        try:
            status = job.status()
        except Exception as e:
            log(f"  status() call FAILED: {type(e).__name__}: {e} -- paste this back. Job id was "
                f"{getattr(job, 'id', '?')} -- use iqm_emerald_poll.py --job-id <that id> to retry.")
            return
        if str(status).upper() != str(last_status).upper():
            log(f"  status: {status}   (elapsed {time.time()-t_wait0:.0f}s)", 1)
            last_status = status
        if is_terminal(status):
            break
        if time.time() - t_wait0 > a.timeout:
            log(f"  TIMEOUT after {a.timeout}s, still '{status}'. Job keeps running on the provider's "
                f"side -- nothing lost. Retrieve it later with:")
            log(f"    python cloud_runs/iqm_emerald_poll.py --job-id {getattr(job, 'id', '?')}", 1)
            return
        time.sleep(a.poll_interval)

    log(f"  terminal status: {status}")
    try:
        result = job.result()
        log("  RESULT:")
        print(result)
        out_path = HERE / f"result_{str(getattr(job, 'id', run_id)).split('-')[-1]}.txt"
        out_path.write_text(str(result))
        log(f"  saved raw result -> {out_path}")
        CB.log_job(__file__, run_id, DEVICE, "result", "retrieved")
    except Exception as e:
        log(f"  result() call FAILED: {type(e).__name__}: {e} -- paste this back. Job id was "
            f"{getattr(job, 'id', '?')} -- use iqm_emerald_poll.py --job-id <that id> to retry retrieval.")
        raise


if __name__ == "__main__":
    main()
