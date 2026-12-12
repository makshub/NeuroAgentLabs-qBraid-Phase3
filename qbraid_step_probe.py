#!/usr/bin/env python
"""
FULL PATH: C:/Users/milan/code/neuroagent_qrc/qbraid_step_probe.py

qbraid_step_probe.py -- STANDALONE, step-by-step qBraid job-path autopsy.

WHY THIS EXISTS
  For 3 days every cloud job has failed while auth/credits read fine. That split is
  the clue: auth + credits go through qbraid_core (this is exactly why
  check_org_info.py works), but JOB SUBMISSION goes through qbraid.runtime -- a
  different layer with its own version gate. This probe isolates, step by step,
  WHERE the job path breaks and reads the REAL failure reason the old checker hid.

DELIBERATELY SELF-CONTAINED
  It imports ONLY qbraid / qbraid_core / stdlib. It does NOT import
  config_baseline_db, track_c_common, or cloud_qrc, and it hand-writes the Bell
  circuit instead of using the project's circuit builder. That is intentional:
  f_connection_check.py pulls those modules in (config_baseline_db is documented
  to set env vars on import). If importing them is what breaks submission, this
  probe -- which does not import them -- will still succeed, pinning the blame.

WHAT EACH STEP TELLS US
  [0] versions  qBraid migrated to API V2; job submission needs qbraid >= 0.11.0.
                If yours is older, auth/credits still work but EVERY job dies.
                This is the #1 suspect for "everything failed for 3 days".
  [1] auth      Same calls check_org_info.py uses (known-good): org + credits.
  [2] device    Load qir-sv; print its status + qubit/shot limits.
  [3] autopsy   Rebuild an ALREADY-FAILED job from its id and read the REAL
                failure reason. Submits nothing, spends nothing.
  [4] fresh job Submit ONE tiny Bell (qir-sv is FREE) and, pass OR fail, print the
                full status message + details so we finally see the reason.

ONE-LINE RUN COMMANDS
  python qbraid_step_probe.py
  python qbraid_step_probe.py --job-id qbraid:qbraid:sim:qir-sv-bf3d-qjob-6a49ffaa0d6e5eddfaacdc10
  python qbraid_step_probe.py --no-submit          (steps 0-3 only; submits nothing)

version 1.1.1  (2026-07-05)  first cut.
version 1.1.2  (2026-07-05)  add --set-org-env: sets ONLY os.environ["QBRAID_ORGANIZATION_ID"]
                             (exactly what config_baseline_db does on import) before qbraid loads,
                             nothing else. Clean A/B: run once plain (passes), once with this flag.
                             If step 4 now fails, the env pin is the bug and config line ~116 is it.
"""
from __future__ import annotations

import os
import sys
import time
import json
import argparse
import platform

__version__ = "1.1.2"

# Exactly the value config_baseline_db pins. Only applied when --set-org-env is passed.
_ORG_ENV_VALUE = "507f1f77bcf86cd799439011"

# One of YOUR failed job ids (from the 16:53 run) -- used for the step-3 autopsy by default.
DEFAULT_FAILED_JOB = "qbraid:qbraid:sim:qir-sv-bf3d-qjob-6a49ffaa0d6e5eddfaacdc10"

BELL = (
    "OPENQASM 3.0;\n"
    'include "stdgates.inc";\n'
    "qubit[2] q;\n"
    "bit[2] c;\n"
    "h q[0];\n"
    "cx q[0], q[1];\n"
    "c[0] = measure q[0];\n"
    "c[1] = measure q[1];\n"
)

_TERMINAL = {"COMPLETED", "DONE", "FAILED", "CANCELLED", "CANCELED", "ERROR"}


def ts():
    return time.strftime("[%H:%M:%S]")


def log(m="", ind=0):
    print(f"{ts()} {'  ' * ind}{m}", flush=True)


def _show(obj, label):
    """Best-effort dump of a status/result object's message fields (the failure reason)."""
    try:
        log(f"{label}: repr = {obj!r}", 3)
    except Exception as e:
        log(f"{label}: <repr failed: {e}>", 3)
    for attr in ("name", "value", "status", "status_message", "message", "error", "reason"):
        try:
            v = getattr(obj, attr, None)
        except Exception:
            v = None
        if v is not None:
            log(f"{label}.{attr} = {v}", 3)


def _provider():
    from qbraid.runtime import QbraidProvider
    return QbraidProvider()


def step0_versions():
    log("[0/4] environment + SDK versions  (job submission needs qbraid >= 0.11 for API V2)", 1)
    log(f"XAI> if qbraid is older than 0.11, auth/credits still work but every job fails -- "
        "that alone explains 3 days of failures.", 2)
    log(f"python = {platform.python_version()}   ({sys.executable})", 2)
    try:
        import qbraid
        v = getattr(qbraid, "__version__", "?")
        log(f"qbraid.__version__ = {v}", 2)
        try:
            mm = tuple(int(x) for x in str(v).split(".")[:2])
            if mm < (0, 11):
                log("*** SMOKING GUN CANDIDATE: qbraid < 0.11 CANNOT submit jobs to qBraid API V2. "
                    "Fix: pip install -U qbraid qbraid-core  (in qnn_env), then re-run this probe.", 2)
            else:
                log("(version is >= 0.11, so the V2 job-submission gate is NOT the cause -- read on)", 2)
        except Exception:
            pass
        try:
            log("qbraid.about():", 2)
            qbraid.about()
        except Exception as e:
            log(f"(qbraid.about() failed: {type(e).__name__}: {e})", 2)
    except Exception as e:
        log(f"could not import qbraid: {type(e).__name__}: {e}", 2)
    for mod in ("qbraid_core", "qiskit", "pyqasm"):
        try:
            m = __import__(mod)
            log(f"{mod}.__version__ = {getattr(m, '__version__', '?')}", 2)
        except Exception as e:
            log(f"({mod} not import-able: {type(e).__name__}: {e})", 2)


def step1_auth():
    log("[1/4] auth + credits via qbraid_core  (the exact path check_org_info.py uses)", 1)
    try:
        from qbraid_core.sessions import QbraidSessionV1
        session = QbraidSessionV1()
        meta = session.get_user_auth_metadata()
        log(f"userEmail        = {meta.get('userEmail')}", 2)
        log(f"organizationId   = {meta.get('organizationId')}", 2)
        log(f"subscriptionTier = {meta.get('subscriptionTier')}", 2)
        perms = meta.get("userPermissions") or []
        log(f"has jobs|submit  = {'yes' if any('jobs' in p and 'submit' in p for p in perms) else 'NO'}", 2)
        try:
            from qbraid_core.client import QbraidClientV1
            bal = QbraidClientV1(session=session).get_credits_balance()
            log(f"credits balance  = {bal}", 2)
        except Exception as e:
            log(f"(credit balance fetch failed: {type(e).__name__}: {e})", 2)
    except Exception as e:
        log(f"AUTH FAILED: {type(e).__name__}: {e}", 2)


def step2_device(dev_id):
    log(f"[2/4] load device {dev_id} + status/limits", 1)
    try:
        dev = _provider().get_device(dev_id)
    except Exception as e:
        log(f"DEVICE LOAD FAILED: {type(e).__name__}: {e}", 2)
        return None
    log("device loaded.", 2)
    for call in ("status", "num_qubits"):
        try:
            v = getattr(dev, call)
            v = v() if callable(v) else v
            log(f"device.{call} = {v}", 2)
        except Exception as e:
            log(f"(device.{call} -> {type(e).__name__}: {e})", 2)
    for attr in ("profile", "_target_spec"):
        try:
            val = getattr(dev, attr, None)
            if val is not None:
                log(f"device.{attr} = {str(val)[:400]}", 2)
        except Exception:
            pass
    return dev


def step3_autopsy(job_id):
    log("[3/4] AUTOPSY a previously-FAILED job  (submits nothing, spends nothing)", 1)
    log(f"XAI> rebuilds the failed job from its id and reads WHY the backend failed it -- "
        "the one thing the old checker threw away.", 2)
    log(f"job id = {job_id}", 2)
    try:
        from qbraid.runtime import QbraidJob
        prov = _provider()
        job = QbraidJob(job_id, client=prov.client)
    except Exception as e:
        log(f"could not reconstruct job: {type(e).__name__}: {e}", 2)
        return
    try:
        _show(job.status(), "status")
    except Exception as e:
        log(f"(status() -> {type(e).__name__}: {e})", 2)
    for getter in ("metadata", "result"):
        try:
            obj = getattr(job, getter)()
            if getter == "result":
                det = getattr(obj, "details", None)
                log(f"result.details = {json.dumps(det, indent=2, default=str)[:1800]}", 2)
            else:
                log(f"metadata() = {json.dumps(obj, indent=2, default=str)[:1800]}", 2)
        except Exception as e:
            log(f"({getter}() -> {type(e).__name__}: {str(e)[:200]})", 2)


def step4_fresh(dev):
    log("[4/4] submit ONE tiny Bell circuit  (qir-sv is FREE) and read the outcome", 1)
    if dev is None:
        log("skipped: device did not load in step 2.", 2)
        return
    try:
        out = dev.run(BELL, shots=100)
    except Exception as e:
        log(f"SUBMIT raised immediately: {type(e).__name__}: {e}", 2)
        log("=> this is the real submission error (an old checker would just say 'FAILED').", 2)
        return
    job = out[0] if isinstance(out, (list, tuple)) else out
    log(f"submitted job id = {getattr(job, 'id', '?')}", 2)
    st = "UNKNOWN"
    for _ in range(90):  # up to ~3 min
        try:
            s = job.status()
            st = getattr(s, "name", str(s)).upper()
        except Exception as e:
            st = f"ERR({e})"
        if any(t in st for t in _TERMINAL):
            break
        time.sleep(2.0)
    log(f"terminal status = {st}", 2)
    try:
        _show(job.status(), "final status")
    except Exception:
        pass
    try:
        res = job.result()
        det = getattr(res, "details", None)
        if det is not None:
            log(f"result.details = {json.dumps(det, indent=2, default=str)[:1800]}", 2)
        try:
            counts = res.data.get_counts() if hasattr(res, "data") else res.get_counts()
            log(f"counts = {counts}", 2)
            log("=> PASS: the job path works end-to-end. The break is inside f_connection_check's "
                "imports (config_baseline_db / track_c_common), not the qBraid path.", 2)
        except Exception as e:
            log(f"(no counts: {type(e).__name__}: {e})", 2)
    except Exception as e:
        log(f"result() -> {type(e).__name__}: {str(e)[:200]}", 2)
        log("=> the status/details above are the REAL failure reason (the old checker hid it).", 2)


def main():
    ap = argparse.ArgumentParser(description="Step-by-step qBraid job-path autopsy")
    ap.add_argument("--device", default="qbraid:qbraid:sim:qir-sv")
    ap.add_argument("--job-id", default=DEFAULT_FAILED_JOB,
                    help="a previously-FAILED job id to autopsy (default: one from your 16:53 run)")
    ap.add_argument("--no-submit", action="store_true",
                    help="skip step 4 -- submit nothing at all")
    ap.add_argument("--set-org-env", action="store_true",
                    help="A/B: set QBRAID_ORGANIZATION_ID before qbraid loads (mimics config_baseline_db)")
    a = ap.parse_args()

    # MUST happen before the first qbraid import (which is lazy, inside step0) to faithfully
    # replicate config_baseline_db's import-time pin.
    if a.set_org_env:
        os.environ["QBRAID_ORGANIZATION_ID"] = _ORG_ENV_VALUE

    log("=" * 92)
    log(f"QBRAID STEP PROBE  v{__version__}   device={a.device}")
    log("=" * 92)
    if a.set_org_env:
        log(f"*** A/B MODE: QBRAID_ORGANIZATION_ID pinned to {_ORG_ENV_VALUE} before qbraid loaded "
            "(mimics config_baseline_db). If step 4 fails here but passes without this flag, "
            "the env pin is the bug.", 0)
    else:
        log(f"env QBRAID_ORGANIZATION_ID currently = {os.environ.get('QBRAID_ORGANIZATION_ID')!r} "
            "(should be None on a clean shell)", 0)
    step0_versions()
    step1_auth()
    dev = step2_device(a.device)
    if a.job_id:
        step3_autopsy(a.job_id)
    if not a.no_submit:
        step4_fresh(dev)
    log("=" * 92)
    log("done -- paste this WHOLE output back and we take the next step from what it shows.")


if __name__ == "__main__":
    main()
