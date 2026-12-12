#!/usr/bin/env python3
"""
cloud_runs/iqm_emerald_poll.py
==========================================
Reconnects to an already-submitted job by ID and BLOCKS until it finishes -- prints status
every poll interval so it's visible the script is alive and waiting, not hung. Prints and
saves the raw result once terminal.

WHY THIS EXISTS: iqm_emerald_submit.py v1.1.2 printed the job ID and returned immediately
("fire and forget") -- that was my design choice, made without approval, and wrong. This
script recovers the result from that job right now. iqm_emerald_submit.py v1.2.0 (see that
file's own changelog) now blocks and waits INLINE by default, so this script should only be
needed if a submit run gets killed/disconnected before the job finishes.

ON THE RECONNECT CALL -- READ BEFORE RELYING ON THIS ---------------------------------------
I do not have a confirmed-working "reconnect to an existing job by ID" call from your codebase
in front of me. This script tries the qBraid CLI first (`qbraid jobs`), which is the supported,
documented user-facing tool and the safest bet since we already used it successfully for the
org/credits check. It also tries a Python SDK fallback, which is a best-guess and may need a
one-line fix. If BOTH fail, the qBraid dashboard (web UI) will show the job and its result
regardless -- that always works and costs nothing to check while this gets fixed.

version: 1.1.2
CHANGELOG
  1.1.2  (2026-07-13) FIX: replaced the guessed get_job/job/retrieve_job reconnect attempts (all
         three wrong -- AttributeError) with qbraid.runtime.load_job(job_id, "qbraid"), the actual
         documented function for this exact purpose, confirmed from the qBraid SDK changelog. Also
         fixed a NameError (job_id vs a.job_id) in the result-saving path, and switched result
         printing to the documented result.data.get_counts() pattern.
  1.1.1  (2026-07-13) FIX: status comparison used exact match against bare "COMPLETED" etc., but
         the real status object's str() is "JobStatus.COMPLETED" (enum default format) -- never
         matched, so the loop kept "waiting" after the job had already finished (this is why the
         Q=53 job submitted 07:40:20 showed COMPLETED at 41s but nothing after that). Now uses
         substring match via is_terminal().
  1.1.0  (2026-07-13) initial: blocking poll + result retrieval for a job ID already submitted,
         built in direct response to iqm_emerald_submit.py's fire-and-forget design being wrong.

COMMANDS
  python cloud_runs/iqm_emerald_poll.py --job-id aws:iqm:qpu:emerald-bf3d-qjob-6a554bb65e6838c8f545dbf0
"""
from __future__ import annotations

import sys
import time
import argparse
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in ("config",):
    sys.path.insert(0, str(ROOT / p))
import config_baseline_db as CB   # noqa: E402

__version__ = "1.1.2"


def is_terminal(status):
    """FIX (2026-07-13): status.upper() produces 'JOBSTATUS.COMPLETED' for an enum-style status
    object, not bare 'COMPLETED' -- exact-match against ("COMPLETED", ...) never matched, so the
    poll loop kept waiting even after the job had actually finished. Substring match instead."""
    s = str(status).upper()
    return any(term in s for term in ("COMPLETED", "DONE", "FAILED", "CANCELLED", "ERROR"))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def try_cli(job_id):
    """Try the qBraid CLI first -- documented, supported, already proven to work for org/credits."""
    for cmd in (["qbraid", "jobs"], ["qbraid", "job", "status", job_id]):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if r.returncode == 0 and r.stdout.strip():
                return r.stdout
        except Exception:
            continue
    return None


def try_sdk(job_id):
    """Documented qBraid SDK reconnect: qbraid.runtime.load_job(job_id, provider) -- confirmed from
    the official qBraid changelog (added specifically to reconnect to an existing job by ID; the
    earlier get_job/job/retrieve_job guesses were wrong, this is the real, documented call)."""
    from qbraid.runtime import load_job
    return load_job(job_id, "qbraid")


def main():
    ap = argparse.ArgumentParser(description="Poll and wait for a submitted IQM Emerald job")
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--interval", type=int, default=20, help="seconds between status checks (default 20)")
    ap.add_argument("--timeout", type=int, default=7200, help="max seconds to wait (default 2 hours)")
    a = ap.parse_args()

    log("=" * 88)
    log(f"IQM EMERALD POLL  v{__version__}   job={a.job_id}")
    log("=" * 88)
    log("Trying qBraid CLI first (documented, supported path)...")
    cli_out = try_cli(a.job_id)
    if cli_out:
        log("CLI output:")
        print(cli_out)

    log("Attempting SDK reconnect + blocking wait (best-guess call, see docstring)...")
    try:
        job = try_sdk(a.job_id)
    except Exception as e:
        log(f"SDK reconnect FAILED: {type(e).__name__}: {e}")
        log("Paste this traceback back. Meanwhile, check the qBraid web dashboard directly -- "
            "the job and its result will be there regardless of whether this script can reach it.")
        return

    t0 = time.time()
    last_status = None
    while True:
        try:
            status = job.status()
        except Exception as e:
            log(f"status() call FAILED: {type(e).__name__}: {e} -- paste this back")
            return
        if str(status).upper() != str(last_status).upper():
            log(f"status: {status}   (elapsed {time.time()-t0:.0f}s)")
            last_status = status
        if is_terminal(status):
            break
        if time.time() - t0 > a.timeout:
            log(f"TIMEOUT after {a.timeout}s, still {status}. Job keeps running on the provider's "
                f"side -- re-run this same command later to keep waiting, nothing is lost.")
            return
        time.sleep(a.interval)

    log(f"terminal status: {status}")
    try:
        result = job.result()
        log("RESULT:")
        try:
            counts = result.data.get_counts()
            print(f"counts: {counts}")
        except Exception:
            print(result)   # fall back to raw repr if .data.get_counts() isn't applicable
        out_path = HERE / f"result_{a.job_id.split('-')[-1]}.txt"
        out_path.write_text(str(result))
        log(f"saved raw result -> {out_path}")
    except Exception as e:
        log(f"result() call FAILED: {type(e).__name__}: {e} -- paste this back")


if __name__ == "__main__":
    main()
