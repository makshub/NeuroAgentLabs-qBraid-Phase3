#!/usr/bin/env python
"""
FULL PATH: C:/Users/milan/code/neuroagent_qrc/cloud_scaling/f_block_probe.py

f_block_probe.py -- focused failure AUTOPSY for ONE modular reservoir block. Submits a small number of
REAL Q-qubit block jobs to a cloud device and, on any job that does NOT complete, dumps the FULL job
status + metadata() + result.details as indented JSON -- the real reason the modular ladder's months are
failing (which the ladder itself only summarises). Two built-in A/Bs:

  * concurrency  : --workers 1 (sequential) vs --workers 8 (what the ladder uses). If failures vanish at
                   workers=1, the cause is rate-limit/concurrency -> lower the ladder's --max-inflight.
  * block size   : --q 10 vs --q 5. If Q5 passes where Q10 fails, switch the decomposition to 4x5.

Cheap and bounded: --n jobs only (default 4), no window, no scoring, no partials. Run this BEFORE
resuming a long ladder.

ONE-LINE RUNS
  python cloud_scaling/f_block_probe.py --device aws:aws:sim:sv1 --q 10 --n 4 --workers 1
  python cloud_scaling/f_block_probe.py --device aws:aws:sim:sv1 --q 10 --n 8 --workers 8
  python cloud_scaling/f_block_probe.py --device aws:aws:sim:sv1 --q 5  --n 8 --workers 8

version 1.1.1  (2026-07-05)  first cut.
version 1.1.2  (2026-07-05)  add --batch test (one device.run for N circuits) to measure the batch lever.
"""
from __future__ import annotations

import sys
import json
import time
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))
import track_c_common as TC                       # noqa: E402
import config_baseline_db as CB                   # noqa: E402
import numpy as np                                # noqa: E402
import f_modular_ladder as FM                     # noqa: E402  (reuse the exact block QASM builder)

__version__ = "1.1.2"
log = TC.log

try:
    CB.register(__file__, __version__, "Single-block cloud failure autopsy (full job metadata + reason)")
except Exception:
    pass

_TERM = {"COMPLETED", "DONE", "FAILED", "CANCELLED", "CANCELED", "ERROR"}
_lock = __import__("threading").Lock()


def _poll(job):
    st, waited, delay = "", 0.0, 2.0
    while waited < 1800.0:
        try:
            s = job.status()
            st = getattr(s, "name", str(s)).upper()
        except Exception as e:
            st = f"ERR({e})"
        if st in _TERM or st.startswith("ERR"):
            break
        time.sleep(delay); waited += delay; delay = min(delay * 2, 30.0)
    return st


def _autopsy(job, st):
    """Print EVERYTHING the backend exposes about a non-completed job."""
    with _lock:
        log(f"      --- autopsy (status={st}, id={getattr(job, 'id', '?')}) ---", 2)
        try:
            s = job.status()
            log(f"      status.repr = {s!r}", 2)
            for a in ("status_message", "value"):
                v = getattr(s, a, None)
                if v:
                    log(f"      status.{a} = {v}", 2)
        except Exception as e:
            log(f"      status() error: {type(e).__name__}: {e}", 2)
        for getter in ("metadata", "result"):
            try:
                obj = getattr(job, getter)()
                det = getattr(obj, "details", obj) if getter == "result" else obj
                log(f"      {getter}:\n{json.dumps(det, indent=2, default=str)[:2500]}", 2)
            except Exception as e:
                log(f"      {getter}() error: {type(e).__name__}: {str(e)[:200]}", 2)


def _one(idx, device, qasm, K):
    t0 = time.time()
    try:
        out = device.run(qasm, shots=int(K))
        job = out[0] if isinstance(out, (list, tuple)) else out
    except Exception as e:
        log(f"  [job {idx}] SUBMIT raised: {type(e).__name__}: {str(e)[:220]}", 1)
        return False
    st = _poll(job)
    ok = st in {"COMPLETED", "DONE"}
    log(f"  [job {idx}] {st} in {time.time() - t0:.1f}s  id={getattr(job, 'id', '?')}", 1)
    if ok:
        try:
            res = job.result()
            c = res.data.get_counts() if hasattr(res, "data") else res.get_counts()
            log(f"      counts: {len(c)} distinct bitstrings", 2)
        except Exception as e:
            log(f"      COMPLETED but counts error: {type(e).__name__}: {e}", 2)
            ok = False
    if not ok:
        _autopsy(job, st)
    return ok


def main():
    ap = argparse.ArgumentParser(description="Single-block cloud failure autopsy + concurrency/size A/B")
    ap.add_argument("--device", default="aws:aws:sim:sv1")
    ap.add_argument("--q", type=int, default=10)
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--g", type=float, default=getattr(CB, "G_DEFAULT", 1.5))
    ap.add_argument("--tau", type=float, default=0.30)
    ap.add_argument("--trotter", type=int, default=2)
    ap.add_argument("--L", type=int, default=22)
    ap.add_argument("--K", type=int, default=2000)
    ap.add_argument("--n", type=int, default=4, help="how many jobs to submit")
    ap.add_argument("--workers", type=int, default=1, help="concurrency (1=sequential, 8=ladder default)")
    ap.add_argument("--batch", type=int, default=0,
                    help=">1: also submit that many circuits in ONE device.run() call and report wall + "
                         "per-circuit counts, to measure the batch lever vs per-job overhead.")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    log("=" * 92)
    log(f"F BLOCK PROBE  v{__version__}   device={CB.device_tag(a.device)}  Q={a.q}  K={a.K}  "
        f"n={a.n}  workers={a.workers}")
    log("=" * 92)
    log("  XAI> submits n real Q-block jobs and dumps FULL metadata + reason for any that do not "
        "complete. Compare --workers 1 vs 8 (concurrency/rate-limit) and --q 10 vs 5 (go 4x5).", 1)

    rng = np.random.default_rng(a.seed)
    angles = rng.uniform(-1, 1, size=a.L)
    qasm = FM.build_block_qasm(a.q, a.d, 1.0, a.g, a.tau, a.trotter, angles)
    cx = sum(1 for ln in qasm.splitlines() if ln.strip().startswith("cx "))
    log(f"  block Q={a.q}: {cx} CX gates, payload {len(qasm) / 1e6:.2f} MB", 1)

    device, cap = TC.load_device(a.device)
    log(f"  device loaded: {getattr(device, 'id', a.device)}  shot_cap={cap}", 1)

    t0 = time.time(); oks = 0
    if a.workers <= 1:
        for i in range(a.n):
            oks += 1 if _one(i, device, qasm, a.K) else 0
    else:
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            futs = {ex.submit(_one, i, device, qasm, a.K): i for i in range(a.n)}
            for f in as_completed(futs):
                try:
                    oks += 1 if f.result() else 0
                except Exception as e:
                    log(f"  worker error: {type(e).__name__}: {str(e)[:150]}", 1)

    log("=" * 92)
    log(f"  RESULT: {oks}/{a.n} completed  |  device={CB.device_tag(a.device)}  Q={a.q}  "
        f"workers={a.workers}  wall={time.time() - t0:.1f}s", 0)
    if oks < a.n:
        log("  -> read the metadata dumps above for the real reason. If workers=1 passes where 8 fails, "
            "it's concurrency: resume the ladder with --max-inflight 2-3. If Q5 passes where Q10 fails, "
            "switch to 4x5 (--blocks 5,5,5,5).", 0)
    else:
        log("  -> all completed at this setting. Push --workers up / --q up to find the ceiling.", 0)

    if a.batch and a.batch > 1:
        log("=" * 92)
        log(f"  BATCH TEST: submitting {a.batch} circuits in ONE device.run() call...", 0)
        tb = time.time()
        try:
            cl = TC._run_shots_batch(device, [qasm] * a.batch, a.K, cap)
            wall = time.time() - tb
            distinct = [len(c) for c in cl]
            log(f"  batch of {a.batch}: {len(cl)} results in {wall:.1f}s  ({wall / a.batch:.1f}s/circuit)  "
                f"distinct bitstrings/circuit: min {min(distinct)} max {max(distinct)}", 0)
            log("  -> compare s/circuit here vs the per-job wall above. Much lower => batch amortises the "
                "per-job overhead; use --batch in the ladder. Similar => backend runs them as N jobs "
                "anyway (batch still cuts client round-trips + thread churn).", 0)
        except Exception as e:
            log(f"  batch test FAILED: {type(e).__name__}: {str(e)[:400]}", 0)
            log("  -> device may not accept a circuit list; keep --batch 1 in the ladder.", 0)

    try:
        from xai_report import write_xai
        write_xai(_HERE, {"what": "single-block cloud failure autopsy",
                          "device": a.device, "Q": a.q, "K": a.K, "n": a.n, "workers": a.workers,
                          "completed": oks, "cx_gates": cx,
                          "interpretation": "workers=1 pass + 8 fail => rate-limit; Q5 pass + Q10 fail => 4x5."})
    except Exception:
        pass


if __name__ == "__main__":
    main()
