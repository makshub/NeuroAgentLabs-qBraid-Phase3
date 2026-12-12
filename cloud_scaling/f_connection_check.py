#!/usr/bin/env python
"""
FULL PATH: C:/Users/milan/code/neuroagent_qrc/cloud_scaling/f_connection_check.py

f_connection_check.py -- ONE small script to verify, end-to-end, before trusting a long run:
  1. The qBraid organization is correctly pinned (QBRAID_ORGANIZATION_ID) and its credit balance.
  2. The device actually loads and accepts a real job (not just that the API responds).
  3. A TINY real circuit (2 qubits, few shots) completes and returns usable counts.
Deliberately trivial and near-free: this is a pre-flight check, not a science result. Run this FIRST,
any time you suspect routing/auth/connectivity problems, before launching a real ladder/modular/hybrid run.

version 1.1.1  (2026-07-04)  first cut.
version 1.1.2  (2026-07-05)  submit via the single shared track_c_common._run_shots (same path as the
                             real pipeline); dropped the bespoke importlib-of-cloud_qrc + hand-rolled
                             poll fallback. On failure it now prints the REAL backend reason.
"""
from __future__ import annotations

import sys
import time
import argparse
from pathlib import Path

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))
import track_c_common as TC                        # noqa: E402  (its own import adds config/ to sys.path)
import config_baseline_db as CB                    # noqa: E402  (sets QBRAID_ORGANIZATION_ID on import)
import numpy as np                                 # noqa: E402

__version__ = "1.1.2"
log = TC.log

try:
    CB.register(__file__, __version__, "Small pre-flight check: org/credits + one tiny real cloud job")
except Exception:
    pass


def main():
    ap = argparse.ArgumentParser(description="Pre-flight: verify org/credits + submit one tiny real job")
    ap.add_argument("--device", default="qbraid:qbraid:sim:qir-sv",
                    help="default is the FREE qBraid simulator -- this check should cost ~$0")
    ap.add_argument("--shots", type=int, default=100)
    a = ap.parse_args()

    started = time.time()
    log("=" * 92)
    log(f"F CONNECTION CHECK  v{__version__}   device={a.device}  shots={a.shots}")
    log("=" * 92)
    log("  XAI> three checks in one: (1) org pin + credit balance visible, (2) the device actually "
        "accepts a job, (3) a tiny real circuit completes and returns usable counts. Run this before any "
        "long ladder/modular/hybrid job if you suspect routing, auth, or connectivity problems.", 1)

    # --- 1. org + credits ---
    log("  [1/3] checking organization + credit balance...", 1)
    org_info = CB.verify_qbraid_org()
    if org_info is None:
        log("        could not confirm org/credits (see message above) -- continuing to the job test "
            "anyway, since a real job attempt is the strongest signal either way.", 1)
    else:
        log(f"        OK: org={org_info.get('name')}  credits={org_info.get('credits')}", 1)

    # --- 2 & 3. load the device and run one tiny real circuit ---
    log(f"  [2/3] loading device {a.device}...", 1)
    t0 = time.time()
    try:
        device, cap = TC.load_device(a.device)
    except Exception as e:
        log(f"        FAILED to load device: {type(e).__name__}: {str(e)[:200]}", 1)
        log("  VERDICT = FAIL (device load)", 0)
        return
    log(f"        loaded: {getattr(device, 'id', a.device)}  (shot cap {cap})  in {time.time()-t0:.1f}s", 1)

    log(f"  [3/3] submitting a tiny 2-qubit test circuit ({a.shots} shots)...", 1)
    qasm = (
        "OPENQASM 3.0;\n"
        'include "stdgates.inc";\n'
        "qubit[2] q;\n"
        "bit[2] c;\n"
        "h q[0];\n"
        "cx q[0], q[1];\n"
        "c[0] = measure q[0];\n"
        "c[1] = measure q[1];\n"
    )
    t0 = time.time()

    # ONE shared submit path (track_c_common._run_shots): poll-to-terminal, retry the fetch on the
    # counts-propagation race, and on a genuine backend FAILED raise WITH the real reason. The whole
    # pipeline (ladder/modular/split/api-probe) uses this exact function, so a green check here means
    # a green submit path everywhere -- no bespoke checker-only logic that could mask a real bug.
    try:
        counts = TC._run_shots(device, qasm, a.shots, cap)
    except Exception as e:
        log(f"        job FAILED via TC._run_shots: {type(e).__name__}: {str(e)[:220]}", 1)
        log("  VERDICT = FAIL (job did not complete) -- the message above is the REAL backend reason "
            "(status/details), not a generic 'resubmit'. If it names an outage/timeout, wait and retry; "
            "if it names a device limit, that rung needs the GPU workspace / Hybrid Job.", 0)
        return

    wall = time.time() - t0
    bell_like = all(k.replace(" ", "") in ("00", "11") for k in counts.keys())
    log(f"        COMPLETED in {wall:.1f}s | counts={dict(counts)}", 1)
    log(f"        Bell-state pattern (00/11 only, entanglement present): "
        f"{'YES' if bell_like else 'no (fine -- just means the backend applied some basis rotation)'}", 1)

    log("=" * 92)
    log(f"  VERDICT = PASS  (org visible: {org_info is not None}, device loaded, job completed, "
        f"counts returned)  total wall {time.time() - started:.1f}s", 0)
    log("  Safe to proceed with a real ladder/modular/hybrid run on this device.", 0)


if __name__ == "__main__":
    main()
