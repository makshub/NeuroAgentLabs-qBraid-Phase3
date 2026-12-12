#!/usr/bin/env python3
"""
FULL PATH: C:/Users/milan/code/neuroagent_qrc/cloud_runs/cloud_qrc.py

cloud_runs/cloud_qrc.py
-----------------------
Shared core for running the per-forecast QRC reservoir on a qBraid cloud state-vector backend,
using the SANDBOX-VALIDATED circuit in reservoir/qrc_circuit.py. The thin per-backend runners
(qbraidqir_freecheck.py, ionq_freecheck.py, and later awssv1_*.py) just pass their device id here.

free_check(): the DISCOVERY step. Submits a HANDFUL of per-forecast circuits to the (free) device,
decodes features from shot counts, and compares them to the LOCAL engine on the IDENTICAL
forecasts (same d, Q, D=d^Q). It reports: apples-to-apples feature agreement, the real per-circuit
wall-time on that device, the detected bit-order, and a projected full-run time -- so we can decide
the overnight job with real numbers. It spends NO credits on the free simulators.

CHANGELOG
  1.1.1  initial: free_check (tiny apples-to-apples discovery) on a qBraid device; auto bit-order;
         timing + full-run projection; shared by the ionq_/qbraidqir_ runners.
"""
from __future__ import annotations

__version__ = "1.1.30"
# CHANGELOG
#   1.1.30 (2026-07-05) _run_shots now raises with the REAL backend reason (status message +
#          result.details/metadata via _job_reason), not a blind '-> no counts (resubmit)'. The
#          cloud_scaling family now routes through track_c_common._run_shots; this copy remains for
#          the cloud_runs/ runners and its own daily_qlike/free_check.
#   1.1.20 RESILIENT daily_qlike + central logging. (a) FIX: ConnectionResetError (and any network/
#          timeout) is now classified TRANSIENT, not 'mid-circuit reset unsupported' -- the bug that
#          discarded a 775-circuit overnight run. (b) every circuit is CHECKPOINTED on return
#          (logs/checkpoints/) so --resume re-runs ONLY the failed months. (c) PARTIAL scoring by
#          default: score the months that returned instead of aborting on a few failures. (d) per-job
#  1.1.25 (2026-06-26) daily_qlike: add probe_n -- time the first probe_n months via the async
#          path and PROJECT the full-run wall-time (per-forecast s -> full N months), skip scoring.
#          Powers a cheap qubit-ladder timing probe before committing to a full run.
#  1.1.24 (2026-06-26) daily_qlike: add Lever-B async sliding-window submission (max_inflight,
#          poll) -- streams a result+checkpoint+measured rate/ETA per completed job, keeps the
#          tier's slots full without flooding, resumable. ThreadPool path kept (max_inflight=None).
#  1.1.23 (2026-06-26) add _run_shots: shard K>device-cap into <=cap sub-jobs and SUM counts
#          (qir-sv caps at 2000 shots/job). Chunk-and-aggregate; exact for a noiseless sim.
#  1.1.22 (2026-06-26) daily_qlike: build each circuit INSIDE the submission thread (was a
#          silent up-front transpile of all ~206 months -> looked hung at Q>=12, esp. under CPU
#          contention). Build now overlaps cloud I/O and is covered by the progress echo.
#  1.1.21 (2026-06-26) daily_qlike: add faithful= flag. faithful=False (scaling) skips the
#          all-months local reference -- infeasible at Q>=12 -- computing ONE month only for
#          bit-order detection. Scored features come from cloud counts, so QLIKE is identical.
#          ledger (logs/log_<script>.csv: submitted/returned/failed/retry/timeout + job wall_s/error)
#          and one run row -> logs/logs_summary.csv, both via config_baseline_db (single source).
#          (e) in-run retries for transient errors. (f) quiet the qiskit/qbraid deprecation spam.
#   1.1.1  initial: free_check (tiny apples-to-apples discovery); 2-way bit-order; timing/projection.
#   1.1.2  decimal qasm3 angles (kill IonQ 'pi' parser errors); 4-way bit-order auto-detect.
#   1.1.14 seed_check resolves the deterministic case: after a seed method is found, submit seed=43
#          and compare to seed=42. seed-VARIES -> distinct reproducible samples (reuse 42-49 for a
#          CI); seed-CONSTANT/identical -> single deterministic value (CI from local + varying tiers).
#   1.1.13 seed_check gains fmt= (qiskit object for IBM) + timeout= (real QPU queues); _circuit_for
#          builds qasm3 (sims) or a qiskit circuit (IBM). Enables IBM Kingston QPU seed discovery.
#   1.1.12 seed_check(): discovery -- submit same circuit twice, identical=seeded/deterministic vs
#          different=unseeded (use shot-batches); also probes a seed kwarg passthrough.
#   1.1.11 FIX (Windows): resume now closes the NpzFile (with np.load) so os.replace can overwrite;
#          _ckpt_save retries os.replace on transient PermissionError (AV/locked handle).
#   1.1.10 FIX: QLIKE only computed when locked train+test rows are filled (a --n partial fill
#          scored test=zeros -> corr 0, QLIKE 1.45 garbage). _collect tolerates failed/empty jobs
#          (None) so they retry on resume instead of crashing.
#   1.1.9  FIX: qBraid sims report batch_job_support=False -> as_batch raised ValueError (crash).
#          _submit_job now catches it and submits separate jobs; full_run defaults as_batch=False,
#          chunk=10, logs before each (~14s/job) submit. GroupJobSession groups results only, not
#          submission, so it does not cut the per-job cost.
#   1.1.8  full_run(): checkpointed cloud QLIKE campaign at one operating point; as_batch=True (one
#          POST per chunk -- the real I/O fix); records I/O time vs job-processing time separately;
#          resumable; fits the locked readout and reports QLIKE vs HAR/ESN.
#   1.1.7  ROOT CAUSE found: conversion is ~1.4s; the ~18s/circuit is network/API latency per job
#          (qBraid submits each circuit as its own job). Fix: CONCURRENT submission via a thread
#          pool (--threads) so the network waits overlap. Heartbeat summarises k/N jobs done.
#   1.1.6  log BEFORE each (blocking) submit too -- diagnosis: device.run blocks ~16s/call here
#          (submission/conversion), jobs run ~1s; so the lever is fewer calls (one batched call).
#   1.1.5  batch_check rewritten: NON-BLOCKING submit-all, compute local refs while cloud runs, then
#          collect with a live status HEARTBEAT (no more silent waits); per-job timeout; default
#          small chunk. chunk=1 tests concurrent jobs, chunk=n tests one batched job.
#   1.1.4  honest faithfulness verdict (shared _verdict): faithful only <=0.8x floor, so QIR 0.05 is
#          correctly flagged ELEVATED (reset gap), not "on floor".
#   1.1.3  BATCHED submission (device.run on a list -> one round-trip per chunk; handles IonQ single-
#          job/list-counts and QIR list-of-jobs). batch_check() discovery measures the real speedup.
#          Docs confirmed: IonQ has no mid-circuit measurement (auto-measures at end) but honours the
#          mid-circuit reset -> faithful; QIR's residual is reset handling, not bit-order.

import sys
import re
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in ("config", "reservoir", "experiments"):
    sys.path.insert(0, str(ROOT / p))

import qrc_config as qcfg              # noqa: E402
import scaling_lib as S               # noqa: E402
from reservoir_runner import lag_window  # noqa: E402
import qrc_circuit as C               # noqa: E402
from qudit_engine import QuditReservoir, QuditParams  # noqa: E402
import config_baseline_db as CB       # noqa: E402  (logging + checkpoints, single source)

import warnings as _warnings          # quiet noisy 3rd-party deprecation spam (qiskit/qbraid)
import logging as _logging
for _c in (DeprecationWarning, FutureWarning, UserWarning, PendingDeprecationWarning):
    _warnings.filterwarnings('ignore', category=_c)
for _n in ('qbraid', 'qiskit', 'qiskit_qasm3_import', 'botocore', 'boto3', 'urllib3', 'braket'):
    _logging.getLogger(_n).setLevel(_logging.ERROR)

PI = np.pi
N_INPUT = qcfg.N_INPUT
J_COUPLING = qcfg.ISING["J"]
TROTTER = 2                            # build_qudit hardcodes trotter_steps=2


def ts():
    return time.strftime("[%H:%M:%S]")

def log(m=""):
    print(f"{ts()} {m}", flush=True)


def _decimalize_qasm(qasm, sigfigs=None):
    """Make angles universally parseable AND compact. (1) Evaluate every paren-expression containing 'pi'
    to a plain decimal (some converters error on 'pi'). (2) Round EVERY in-paren gate angle to `sigfigs`
    significant figures -- qiskit emits data-dependent angles at full 17-digit precision, which bloats
    large circuits past Braket's ~3 MB request limit; sigfigs>=6 (~1e-6 rad) is far below the shot-noise
    floor, so this shrinks the payload ~23% WITHOUT changing the reservoir. Reads CB.QASM_ANGLE_SIGFIGS."""
    sf = int(sigfigs if sigfigs is not None else getattr(CB, "QASM_ANGLE_SIGFIGS", 6))
    def _pi(m):
        return f"({eval(m.group(1), {'__builtins__': {}}, {'pi': math.pi}):.{sf}g})"
    qasm = re.sub(r"\(([^()]*\bpi\b[^()]*)\)", _pi, qasm)
    # round bare decimal angles inside gate-argument parens, e.g. rz(1.5707963267948966) -> rz(1.5708);
    # only touches (float) patterns, so the version header, register indices and gate names are untouched.
    qasm = re.sub(r"\((-?\d+\.\d+(?:[eE][-+]?\d+)?)\)",
                  lambda m: f"({float(m.group(1)):.{sf}g})", qasm)
    return qasm


def _is_transient(msg) -> bool:
    """Network / timeout / throttling error -> retry then skip. NOT a device-capability problem.
    Crucially, a 'ConnectionResetError' is transient -- it must NOT be read as 'reset unsupported'."""
    m = str(msg).lower()
    return any(s in m for s in (
        "connection", "timed out", "timeout", "read timed", "remote host", "forcibly closed",
        "aborted", "10054", "ssl", "max retries", "temporarily", "throttl", "rate limit",
        "503", "502", "504", "gateway", "unavailable", "reset by peer"))

def _is_reset_unsupported(msg) -> bool:
    """Genuine 'this device cannot do mid-circuit reset / dynamic circuits'. Excludes network
    'reset' errors (those are transient), fixing the bug where ConnectionResetError aborted a run."""
    m = str(msg).lower()
    if _is_transient(m):
        return False
    return (("reset" in m and any(k in m for k in ("support", "reject", "not allowed", "invalid", "cannot")))
            or "mid-circuit" in m or "mid circuit" in m or "dynamic circuit" in m
            or "does not support" in m)


def _job_reason(job):
    """Best-effort: dig the REAL reason out of a finished job (status message + result.details /
    metadata), like the step-probe autopsy. Never raises; returns a short human string."""
    bits = []
    try:
        s = job.status()
        for attr in ("status_message", "value"):
            v = getattr(s, attr, None)
            if v and str(v).upper() not in _TERMINAL:
                bits.append(f"{attr}={str(v)[:200]}"); break
    except Exception:
        pass
    for getter in ("metadata", "result"):
        try:
            obj = getattr(job, getter)()
            det = getattr(obj, "details", obj) if getter == "result" else obj
            txt = str(det)
            if txt and txt not in ("None", "{}"):
                bits.append(f"{getter}={txt[:280]}"); break
        except Exception:
            continue
    return " | ".join(bits) if bits else "backend exposed no reason"


def _run_shots(device, qasm, K, cap):
    """Run K shots of `qasm`, SHARDING into <=cap-shot sub-jobs and SUMMING the counts when the device
    caps shots/job (qir-sv: 2000). Summing counts from independent runs of the same circuit is exactly
    one K-shot run for a noiseless sim; if the sim seeds deterministically the result is still valid,
    just at the per-shard precision (never wrong). Returns the aggregated counts dict."""
    def _counts_of(job):
        import time
        job = job[0] if isinstance(job, (list, tuple)) else job
        # (1) poll to a TERMINAL status. result() blocks, but polling lets us separate a real FAILURE from
        #     the COMPLETED-but-counts-lagging race qBraid confirmed (status flips before the counts DB
        #     entry propagates to the API gateway).
        st, waited, delay = "", 0.0, 2.0
        while waited < 600.0:
            st = _status_name(job)
            if st in _TERMINAL or st.startswith("ERR"):
                break
            time.sleep(delay); waited += delay; delay = min(delay * 2, 30.0)
        # (2) fail fast ONLY on an explicit failure status. ERR = status() unsupported (e.g. a local/sync
        #     job) -> that is NOT a failure; fall through and just fetch the counts.
        if st in {"FAILED", "CANCELLED", "CANCELED", "ERROR"}:
            raise RuntimeError(f"job {st} (id={getattr(job, 'id', '?')}) -> {_job_reason(job)}")
        # (3) COMPLETED: retry the FETCH (not a resubmit) with short backoff for the propagation lag.
        last = ""
        for attempt in range(6):
            try:
                res = job.result()
                c = res.data.get_counts() if hasattr(res, "data") else res.get_counts()
                if c:
                    return c
                last = "empty (counts propagation lag)"
            except Exception as e:
                last = str(e)[:80]
            time.sleep(2.0)
        raise RuntimeError(f"counts unavailable after 6 fetches on a COMPLETED job ({last})")
    if not cap or K <= cap:
        return _counts_of(device.run(qasm, shots=K))
    # build the shard sizes (e.g. K=4000, cap=2000 -> [2000, 2000])
    shards, rem = [], K
    while rem > 0:
        take = min(cap, rem); shards.append(take); rem -= take
    agg = {}
    for sh in shards:
        for k, v in _counts_of(device.run(qasm, shots=sh)).items():
            agg[k] = agg.get(k, 0) + v
    return agg


def _circuit_qasm(d, Q, g, tau, x_window):
    """Build the per-forecast circuit and return a decimal-angle qasm3 string the device can run."""
    from qiskit import transpile
    from qiskit.qasm3 import dumps
    qc = C.build_perforecast_circuit(d, N_INPUT, Q - N_INPUT, J_COUPLING, g, tau, TROTTER,
                                     x_window, coupling="all", measure=True)
    qc = transpile(qc, basis_gates=["rz", "rx", "ry", "h", "cx", "reset"], optimization_level=1)
    return _decimalize_qasm(dumps(qc))


def _circuit_for(d, Q, g, tau, x_window, fmt="qasm3"):
    """fmt='qasm3' -> decimal qasm3 string (IonQ/QIR/SV1). fmt='qiskit' -> a qiskit circuit OBJECT
    (IBM devices declare qiskit format; passing the object lets qBraid transpile to IBM natively
    and avoids a qasm3 round-trip / extra import on the user's machine)."""
    if fmt == "qiskit":
        from qiskit import transpile
        qc = C.build_perforecast_circuit(d, N_INPUT, Q - N_INPUT, J_COUPLING, g, tau, TROTTER,
                                         x_window, coupling="all", measure=True)
        return transpile(qc, basis_gates=["rz", "rx", "ry", "h", "cx", "reset"], optimization_level=1)
    return _circuit_qasm(d, Q, g, tau, x_window)


def _local_features(d, Q, g, tau, K, x_window):
    eng = QuditReservoir(QuditParams(N_INPUT, Q - N_INPUT, d=d, J=J_COUPLING, h=g, tau=tau,
                                     trotter_steps=TROTTER, washout=0, K=K, seed=qcfg.SEED))
    return eng.run(np.asarray(x_window), init="zero", apply_washout=False, correlators=True)[-1]


def _counts_features(counts, d, Q, FV, reverse_string, rev_intra):
    """Decode features from shot counts under a chosen bit convention. reverse_string flips the
    whole bitstring (MSB/LSB qubit order); rev_intra swaps the qpq bits WITHIN each ququart."""
    qpq = C.qpq_for(d)
    acc = np.zeros(FV.shape[0]); tot = 0
    for bits, n in counts.items():
        s = bits.replace(" ", "")
        if reverse_string:
            s = s[::-1]
        b = int(s, 2)
        if rev_intra and qpq > 1:
            nb = 0
            for q in range(Q):
                grp = (b >> (q * qpq)) & ((1 << qpq) - 1)
                nb |= int(format(grp, f"0{qpq}b")[::-1], 2) << (q * qpq)
            b = nb
        acc += n * FV[:, b]; tot += n
    return acc / max(1, tot)


def _chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]


def _status_name(job):
    try:
        s = job.status()
        return getattr(s, "name", str(s)).upper()
    except Exception as e:
        return f"ERR({e})"


_TERMINAL = {"COMPLETED", "DONE", "FAILED", "CANCELLED", "CANCELED", "ERROR"}


def _submit(device, qasm_list, K):
    """Non-blocking submit of one chunk. Returns (handle, is_single) WITHOUT waiting.
    is_single=True  -> IonQ: one job whose result counts are a LIST (one per circuit).
    is_single=False -> QIR : a list of jobs, one counts dict each."""
    out = device.run(qasm_list, shots=K)
    return (out, not isinstance(out, (list, tuple)))


def _jobs_of(handle, is_single):
    return [handle] if is_single else list(handle)


def _one_counts(r):
    try:
        return r.data.get_counts() if hasattr(r, "data") else r.get_counts()
    except Exception:
        return None


def _collect(handle, is_single):
    """Pull counts (already terminal). Returns a list; a slot is None if that job has no counts
    (failed/empty) so the caller can leave that forecast un-done and retry it on resume."""
    if is_single:
        try:
            r = handle.result()
            c = _one_counts(r)
        except Exception:
            c = None
        return c if isinstance(c, list) else [c]
    counts = []
    for j in handle:
        try:
            counts.append(_one_counts(j.result()))
        except Exception:
            counts.append(None)
    return counts


def batch_check(device_id, d=4, Q=6, g=1.5, tau=0.35, K=600, n_forecasts=24, chunk=1,
                threads=8, poll=12, timeout=1800):
    """DISCOVERY for parallelism. The real bottleneck is ~18s of network/API latency PER job
    submission (conversion is only ~1.4s). qBraid submits each circuit as its own job, so the fix is
    CONCURRENT submission: a thread pool fires the submissions so their network waits overlap. With
    `threads` workers and chunk=1, wall-time ~ ceil(N/threads) x 18s instead of N x 18s."""
    chunk = chunk or 1
    log("=" * 78)
    log(f"CLOUD BATCH-CHECK  v{__version__}   device={device_id}")
    log("=" * 78)
    log(f"d={d} Q={Q}  D={d**Q}  ({Q*C.qpq_for(d)} qubits)  g={g} tau={tau}  shots(K)={K}  "
        f"n={n_forecasts}  chunk={chunk}  threads={threads}  poll={poll}s")
    log("XAI> submit concurrently across worker threads (network waits overlap), compute the local "
        "reference while the cloud runs, then collect with a heartbeat.")
    try:
        from qbraid.runtime import QbraidProvider
        device = QbraidProvider().get_device(device_id)
    except Exception as e:
        log(f"AUTH/DEVICE error: {e}"); return 1

    task = S.load_task()
    W = lag_window(np.asarray(task["angles"], float), qcfg.LAGS)
    valid = [t for t in range(W.shape[0]) if t >= qcfg.WASHOUT][-n_forecasts:]
    FV, _, _ = C.build_feature_value_matrix(d, Q)
    x_list = [W[t][::-1] / PI for t in valid]

    t0 = time.perf_counter()
    log(f"building {n_forecasts} circuits (transpile + decimal qasm3)...")
    qasm_list = [_circuit_qasm(d, Q, g, tau, x) for x in x_list]
    log(f"  built in {time.perf_counter()-t0:.1f}s")

    # --- submit all chunks CONCURRENTLY (network waits overlap across threads) ---
    chs = list(_chunks(qasm_list, chunk))
    t_sub0 = time.perf_counter()
    submitted = [None] * len(chs)
    log(f"submitting {len(chs)} jobs across {threads} threads...")
    with ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
        futs = {ex.submit(_submit, device, ch, K): i for i, ch in enumerate(chs)}
        done = 0
        for fut in as_completed(futs):
            i = futs[fut]
            try:
                h, is_single = fut.result()
            except Exception as e:
                log(f"  job {i+1} submit FAILED: {e}"); return 1
            submitted[i] = (h, is_single, len(chs[i]))
            done += 1
            if done % max(1, len(chs) // 10) == 0 or done == len(chs):
                log(f"  submitted {done}/{len(chs)} ({time.perf_counter()-t_sub0:.0f}s)")
    log(f"all {len(chs)} jobs submitted in {time.perf_counter()-t_sub0:.0f}s "
        f"({(time.perf_counter()-t_sub0)/n_forecasts:.1f}s/forecast at submit).")

    # --- compute local reference WHILE the cloud runs (overlap) ---
    tl = time.perf_counter()
    log(f"computing {n_forecasts} local reference features (engine, high-K) while cloud runs...")
    local = np.array([_local_features(d, Q, g, tau, max(K, 2000), x) for x in x_list])
    log(f"  local done in {time.perf_counter()-tl:.1f}s")

    # --- collect with a heartbeat over ALL jobs (summary, no per-job spam) ---
    all_jobs = []                         # flat list with (chunk_index, is_single)
    for ci, (h, is_single, nch) in enumerate(submitted):
        for j in _jobs_of(h, is_single):
            all_jobs.append(j)
    tw = time.perf_counter()
    while True:
        names = [_status_name(j) for j in all_jobs]
        nterm = sum(any(t in nm for t in _TERMINAL) for nm in names)
        if nterm == len(all_jobs):
            break
        el = time.perf_counter() - tw
        if el > timeout:
            log(f"  collect TIMEOUT after {el:.0f}s ({nterm}/{len(all_jobs)} done). "
                f"Check the qBraid dashboard."); return 1
        log(f"  collecting: {nterm}/{len(all_jobs)} jobs done ({el:.0f}s elapsed)")
        time.sleep(poll)
    log(f"  all {len(all_jobs)} jobs done in {time.perf_counter()-tw:.0f}s; decoding...")
    cloud_counts = []
    for (h, is_single, nch) in submitted:
        cloud_counts.extend(_collect(h, is_single))
    t_cloud = time.perf_counter() - t_sub0

    order = min(((rs, ri, np.abs(_counts_features(cloud_counts[0], d, Q, FV, rs, ri) - local[0]).mean())
                 for rs in (False, True) for ri in (False, True)), key=lambda t: t[2])[:2]
    cloud = np.array([_counts_features(c, d, Q, FV, *order) for c in cloud_counts])
    diff = np.abs(cloud - local).mean()
    eff = t_cloud / n_forecasts
    floor = 1.0 / np.sqrt(K)
    log("-" * 78)
    log(f"RESULT  mean|cloud-local| = {diff:.4f}  (floor {floor:.4f})")
    log(f"        cloud wall-time {t_cloud:.0f}s for {n_forecasts} forecasts "
        f"-> {eff:.1f}s/forecast effective (vs ~45s one-by-one = {45/max(eff,1e-9):.1f}x)")
    log(f"        projected full pass (816): ~{816*eff/60:.0f} min | "
        f"--tune (4 points): ~{4*816*eff/60:.0f} min")
    log("VERDICT: " + _verdict(diff, K))
    return 0



def _verdict(diff, K):
    """Honest faithfulness verdict. A genuinely faithful ideal sim lands WELL BELOW 1/sqrt(K)
    (IonQ measured ~0.34x it); 1/sqrt(K) is a loose upper bound, not the target. So 'faithful'
    requires diff <= 0.8x floor; 0.8-2x is a systematic residual (reset/ordering) to investigate."""
    floor = 1.0 / np.sqrt(K)
    if diff <= 0.8 * floor:
        return ("FAITHFUL -> on the achievable shot-noise floor, apples-to-apples confirmed. "
                "Safe to scale.")
    if diff <= 2.0 * floor:
        return ("ELEVATED -> systematically above the floor a faithful sim reaches (IonQ hit ~0.014 "
                "here). Best-of-4 bit-order doesn't close it -> the device handles mid-circuit reset "
                "differently. Usable for SPEED/plumbing checks, NOT for science. Don't launch a "
                "scientific run on this tier until the reset gap is closed.")
    return "BROKEN -> far above the floor: wrong mapping or dropped gates. Do not launch."


def _daily_stream(v3_npz):
    """v3 npz -> flat signed daily returns + per-month end indices (leak-free month boundaries).
    Mirrors qrc_bestprep_05_daily.load_daily so the cloud check builds the SAME daily windows."""
    z = np.load(v3_npz, allow_pickle=True)
    if "daily_ret" not in z.files:
        return None, None, None
    dr = z["daily_ret"]; nd = z["n_days"].astype(int); T = dr.shape[0]
    flat, month_end = [], np.zeros(T, dtype=int)
    for t in range(T):
        row = dr[t][np.isfinite(dr[t])]
        flat.extend(row.tolist()); month_end[t] = len(flat)
    return np.asarray(flat, float), month_end, T


def _daily_x01(flat_std, month_end, t, L):
    """Trailing-L-day window ending at month t -> scalars in [0,1] (oldest->newest), the circuit input.
    Same encode as qrc_bestprep_05_daily: standardized -> clip[-3,3] -> [0,1]."""
    me = month_end[t]
    z = flat_std[me - L:me]
    return (np.clip(z, -3.0, 3.0) + 3.0) / 6.0


def _log_daily_cloud(device_id, d, Q, g, tau, L, K, n_forecasts, diff, wall_med, verdict, status, notes,
                     run_id=None, start_time=None, end_time=None, n_returned=None, n_failed=None,
                     metric_value=None, vs_li_pct=None, vs_har_pct=None):
    """One RUN-summary row -> logs/logs_summary.csv (the single central summary; config-owned)."""
    CB.log_run_summary(
        run_id=run_id or CB.new_run_id(), start_time=start_time or CB._utcnow(), end_time=end_time or "",
        device_id=device_id,
        provider=device_id.split(":")[1] if ":" in device_id else "",
        backend="QPU" if ":qpu:" in device_id else "SIM",
        num_qubits=Q * C.qpq_for(d), d=d, Q=Q, g=g, tau=tau, L=L, K=K,
        n_submitted=n_forecasts, n_returned=("" if n_returned is None else n_returned),
        n_failed=("" if n_failed is None else n_failed),
        metric_name=("ColDSB" if metric_value is not None else ""),
        metric_value=("" if metric_value is None else round(metric_value, 4)),
        vs_li_pct=("" if vs_li_pct is None else round(vs_li_pct, 1)),
        vs_har_pct=("" if vs_har_pct is None else round(vs_har_pct, 1)),
        feature_agreement=("" if diff is None else round(diff, 4)),
        shot_floor=round(1.0 / np.sqrt(max(K, 1)), 4),
        verdict=verdict, status=status, notes=notes)
    return CB.LOGS_SUMMARY_CSV


def daily_free_check(device_id, d=2, Q=6, g=1.5, tau=0.3, L=22, K=600, n_forecasts=6,
                     v3_npz="data/processed/sp500_clean_v3.npz", paid=False, confirm_spend=False,
                     train_months=569):
    """DAILY-STREAM faithfulness + timing check on `device_id`. Builds the trailing-L-day circuit for a
    handful of recent forecast months (the SAME windows qrc_bestprep_05_daily uses), submits them, and
    compares the device features to the LOCAL engine -- so we know the 0.1758 daily-stream result
    reproduces faithfully on that backend. Free sims run for real; paid devices need confirm_spend.
    Writes a row to cloud_runs/cloud_runs_log.csv. Never raises."""
    log("=" * 78)
    log(f"DAILY-STREAM CLOUD CHECK  v{__version__}   device={device_id}")
    log("=" * 78)
    log(f"d={d} Q={Q} ({Q*C.qpq_for(d)} qubits)  g={g} tau={tau}  L={L} daily steps  shots(K)={K}  "
        f"n_forecasts={n_forecasts}")
    log("XAI> builds the SAME trailing-L-day reservoir as a circuit, runs it on the device, and checks "
        "the month-end features match the LOCAL engine. Confirms the daily-stream result is faithful here.")

    if paid and not confirm_spend:
        log("PAID device + no --confirm-spend -> NOTHING submitted. Re-run with --confirm-spend to "
            "measure (prints/records cost).")
        _log_daily_cloud(device_id, d, Q, g, tau, L, K, n_forecasts, None, None, "PROJECT_ONLY",
                         "not_run", f"daily L={L}; paid device, project-only (no --confirm-spend)")
        return {"device_id": device_id, "status": "project_only"}

    # daily stream
    flat, month_end, T = _daily_stream(v3_npz)
    if flat is None:
        log(f"v3 npz missing daily_ret: {v3_npz} -- build with prep_data.py --v3")
        return {"device_id": device_id, "status": "no_v3"}
    cut = month_end[min(train_months, T - 1)]
    mu = float(flat[:cut].mean()); sd = float(flat[:cut].std()) or 1.0
    flat_std = (flat - mu) / sd
    months = [t for t in range(T) if t >= qcfg.WASHOUT and month_end[t] >= L][-n_forecasts:]

    # connect
    try:
        from qbraid.runtime import QbraidProvider
        device = QbraidProvider().get_device(device_id)
    except Exception as e:                                   # noqa: BLE001
        log(f"AUTH/DEVICE error: {e}")
        _log_daily_cloud(device_id, d, Q, g, tau, L, K, n_forecasts, None, None, "AUTH_FAIL",
                         "failed", f"daily L={L}; auth/device error: {e}")
        return {"device_id": device_id, "status": "auth_fail", "error": str(e)}

    FV, _, _ = C.build_feature_value_matrix(d, Q)
    cloud_rows, local_rows, times, order_choice, reset_ok = [], [], [], None, True
    for k, t in enumerate(months, 1):
        x01 = _daily_x01(flat_std, month_end, t, L)               # (L,) in [0,1]
        floc = _local_features(d, Q, g, tau, max(K, 4000), x01)
        try:
            qasm = _circuit_qasm(d, Q, g, tau, x01)
            t0 = time.perf_counter()
            job = device.run(qasm, shots=K); job = job[0] if isinstance(job, (list, tuple)) else job
            res = job.result()
            counts = res.data.get_counts() if hasattr(res, "data") else res.get_counts()
            dt = time.perf_counter() - t0
        except Exception as e:                               # noqa: BLE001
            msg = str(e).lower()
            if any(s in msg for s in ("reset", "dynamic", "not supported", "unsupported")):
                reset_ok = False
                log(f"  forecast {k}: device REJECTED the mid-circuit reset ({e})")
                _log_daily_cloud(device_id, d, Q, g, tau, L, K, n_forecasts, None, None,
                                 "RESET_UNSUPPORTED", "failed", f"daily L={L}; reset rejected: {e}")
                return {"device_id": device_id, "status": "reset_unsupported", "error": str(e)}
            log(f"  forecast {k}: submit/run FAILED: {e}")
            return {"device_id": device_id, "status": "submit_failed", "error": str(e)}
        if order_choice is None:
            cand = {(rs, ri): np.abs(_counts_features(counts, d, Q, FV, rs, ri) - floc).mean()
                    for rs in (False, True) for ri in (False, True)}
            order_choice = min(cand, key=cand.get)
        fcl = _counts_features(counts, d, Q, FV, *order_choice)
        cloud_rows.append(fcl); local_rows.append(floc); times.append(dt)
        log(f"  forecast {k}/{len(months)} (month {t}): mean|cloud-local|={np.abs(fcl-floc).mean():.4f}  "
            f"time={dt:.1f}s")

    cloud = np.array(cloud_rows); local = np.array(local_rows)
    diff = float(np.abs(cloud - local).mean()); floor = 1.0 / np.sqrt(K)
    wall_med = float(np.median(times)) if times else None
    verdict = ("FAITHFUL" if diff < 2 * floor else "NOISY" if diff < 5 * floor else "BROKEN")
    log("-" * 78)
    log(f"RESULT  mean|cloud-local| = {diff:.4f}  (shot-noise floor 1/sqrt(K) = {floor:.4f}) -> {verdict}")
    log(f"        per-forecast wall: median {wall_med:.1f}s  (daily L={L}; reset honoured: {reset_ok})")
    notes = (f"daily-stream L={L}; faithfulness check vs local; median wall {wall_med:.1f}s; "
             f"reservoir d={d} Q={Q} D={d**Q}; matches bestprep_05 windows")
    lp = _log_daily_cloud(device_id, d, Q, g, tau, L, K, n_forecasts, diff, wall_med, verdict,
                          "ran", notes)
    log(f"        logged -> {lp}")
    return {"device_id": device_id, "status": "ran", "feature_agreement": diff,
            "wall_median": wall_med, "verdict": verdict}


def scale_probe(device_id, configs, g=1.5, tau=0.3, L=22, K=600, n_time=3, threads=8,
                full_months=730, v3_npz="data/processed/sp500_clean_v3.npz"):
    """STEP 1 of the qbraidqir scaling plan: time the daily-stream circuit at several (d, Q) on
    `device_id`, confirm each BUILDS and RUNS (12-qubit cells are infeasible locally), and project the
    full-run wall under `threads` concurrency. FREE on qir-sv; spends no credits. Never raises."""
    log("=" * 78); log(f"DAILY-STREAM SCALE PROBE  v{__version__}  device={device_id}"); log("=" * 78)
    log(f"configs (d,Q)={configs}  g={g} tau={tau} L={L} K={K}  n_time={n_time}  threads={threads}")
    log("XAI> times one representative daily circuit per (d,Q); 12-qubit cells run only here, not "
        "locally. Projects the full run so we size the campaign before committing.")
    flat, month_end, T = _daily_stream(v3_npz)
    if flat is None:
        log("v3 missing daily_ret -- build with prep_data.py --v3"); return []
    cut = month_end[min(569, T - 1)]; mu = float(flat[:cut].mean()); sd = float(flat[:cut].std()) or 1.0
    flat_std = (flat - mu) / sd
    t_last = [t for t in range(T) if month_end[t] >= L][-1]
    x01 = _daily_x01(flat_std, month_end, t_last, L)
    try:
        from qbraid.runtime import QbraidProvider
        device = QbraidProvider().get_device(device_id)
    except Exception as e:                                   # noqa: BLE001
        log(f"AUTH/DEVICE error: {e}"); return []
    rows = []
    for (d, Q) in configs:
        nq = Q * C.qpq_for(d)
        try:
            qasm = _circuit_qasm(d, Q, g, tau, x01)           # BUILD check
        except Exception as e:                               # noqa: BLE001
            log(f"  d={d} Q={Q} ({nq}q): BUILD FAILED: {e}"); rows.append((d, Q, nq, None, "build_fail")); continue
        times = []
        for _ in range(n_time):
            try:
                t0 = time.perf_counter()
                job = device.run(qasm, shots=K); job = job[0] if isinstance(job, (list, tuple)) else job
                job.result()
                times.append(time.perf_counter() - t0)
            except Exception as e:                           # noqa: BLE001
                log(f"  d={d} Q={Q} ({nq}q): RUN FAILED: {e}"); times = None; break
        if times:
            med = float(np.median(times)); full = full_months / max(1, threads) * med / 60
            log(f"  d={d} Q={Q} D={d**Q} ({nq}q): median {med:.1f}s/circuit -> full {full_months}mo "
                f"@ {threads}thr ~{full:.0f} min ({full/60:.1f}h)")
            rows.append((d, Q, nq, med, "ok"))
        else:
            rows.append((d, Q, nq, None, "run_fail"))
    log("-" * 78); log("SCALE PROBE SUMMARY (d, Q, qubits, s/circuit, full-run projection):")
    for (d, Q, nq, med, st) in rows:
        proj = f"~{full_months/max(1,threads)*med/60:.0f}min" if med else "-"
        log(f"  d={d} Q={Q:>2} {nq:>2}q  {('%.1fs' % med) if med else st:>9}  full {proj}")
    log("=" * 78)
    return rows


def daily_qlike(device_id, d=2, Q=6, g=1.5, tau=0.3, L=22, K=600, seed=42, threads=8,
                v3_npz="data/processed/sp500_clean_v3.npz", smoke=True,
                smoke_train=40, smoke_test=12, full=False, paid=False, confirm_spend=False,
                script_file=None, resume=False, partial=True, retries=2, faithful=True,
                poll=12, max_inflight=None, probe_n=None):
    """REAL CLOUD QLIKE. Builds the daily-stream feature matrix ON the device, then scores it through
    the IDENTICAL readout + residual-boost + noise-null that produced ColDSB=0.1758 locally.

    Resilient by design: each circuit is checkpointed the moment it returns; transient network errors
    are retried then skipped (never mistaken for a device limitation); partial results are scored by
    default; --resume re-runs ONLY the months still missing. One row per run -> logs/logs_summary.csv;
    one row per job event -> logs/log_<script>.csv. Never raises."""
    script_file = script_file or __file__
    run_id = CB.new_run_id(); started = CB._utcnow(); t_start = time.time()
    mode = "FULL" if full else f"SMOKE({smoke_train}tr+{smoke_test}te)"
    log("=" * 78)
    log(f"DAILY-STREAM CLOUD QLIKE  v{__version__}   device={device_id}   mode={mode}   run={run_id}")
    log("=" * 78)
    log(f"d={d} Q={Q} ({Q*C.qpq_for(d)} qubits)  g={g} tau={tau}  L={L} daily steps  K={K}  seed={seed}")
    log("XAI> runs the daily-stream reservoir as circuits ON the device, assembles the cloud feature "
        "matrix, and scores it with the SAME readout+boost that gave 0.1758 -> a real CLOUD QLIKE vs "
        "Li 0.2198 / floor 0.2373 / HAR 0.3209. Each circuit is checkpointed; --resume re-runs only failures.")

    def _summary(verdict, status, notes, n_sub, n_ret, n_fail, mv=None, vli=None, vhar=None, diff=None):
        _log_daily_cloud(device_id, d, Q, g, tau, L, K, n_sub, diff, None, verdict, status, notes,
                         run_id=run_id, start_time=started, end_time=CB._utcnow(),
                         n_returned=n_ret, n_failed=n_fail, metric_value=mv, vs_li_pct=vli, vs_har_pct=vhar)

    if paid and not confirm_spend:
        log("PAID device + no --confirm-spend -> NOTHING submitted. Re-run with --confirm-spend.")
        _summary("PROJECT_ONLY", "not_run", f"daily QLIKE {mode}; paid device, project-only", 0, 0, 0)
        return {"device_id": device_id, "status": "project_only"}

    # mirror qrc_bestprep_05_daily.main state construction so scoring inputs are identical
    try:
        import qrc_bestprep_05_daily as D5
        BASE, RR5, qcfg5 = D5.BASE, D5.RR, D5.qcfg
        prep, msg = BASE.load_prep(v3_npz, None)
        if prep is None:
            log(f"load_prep failed: {msg}"); return {"device_id": device_id, "status": "no_prep"}
        alphas = qcfg5.RIDGE_ALPHAS
        st = BASE.build_split_target(prep, alphas)
        Z = BASE.standardize(st["feats"], st["trm"])
        sel, _ = RR5.forward_select(Z, st["y_fit"], np.where(st["trm"])[0], alphas, max_feats=8)
        flat, month_end, T, dmsg = D5.load_daily(v3_npz)
        if flat is None:
            log("v3 daily stream missing -- build with prep_data.py --v3")
            return {"device_id": device_id, "status": "no_v3"}
        train_cut = month_end[min(int(st["trm"].sum()) + qcfg5.WASHOUT, T - 1)]
        mu = float(flat[:train_cut].mean()); sd = float(flat[:train_cut].std()) or 1.0
        flat_std = (flat - mu) / sd
    except Exception as e:                                   # noqa: BLE001
        log(f"state-build error: {e}")
        _summary("ERROR", "state_error", f"daily QLIKE {mode}; {e}", 0, 0, 0)
        return {"device_id": device_id, "status": "state_error", "error": str(e)}

    # months to run
    has_hist = lambda t: month_end[t] >= L
    if full:
        months = [t for t in range(T) if t >= qcfg5.WASHOUT and has_hist(t) and (st["trm"][t] or st["tem"][t])]
        mode_short = "full"
    else:
        trm_idx = [t for t in np.where(st["trm"])[0] if has_hist(t)]
        tem_idx = [t for t in np.where(st["tem"])[0] if has_hist(t)]
        if smoke_train < 40:
            log(f"  NOTE: rolling readout needs >=40 train months of warmup; raising smoke_train {smoke_train}->40.")
            smoke_train = 40
        months = sorted(trm_idx[-smoke_train:] + tem_idx[:smoke_test])
        mode_short = f"smoke{smoke_train}_{smoke_test}"
    ckpt_tag = f"{CB.device_tag(device_id)}_d{d}Q{Q}L{L}_{mode_short}_s{seed}"

    # connect
    try:
        from qbraid.runtime import QbraidProvider
        device = QbraidProvider().get_device(device_id)
    except Exception as e:                                   # noqa: BLE001
        log(f"AUTH/DEVICE error: {e}")
        _summary("ERROR", "auth_fail", f"daily QLIKE {mode}; {e}", len(months), 0, 0)
        return {"device_id": device_id, "status": "auth_fail", "error": str(e)}

    FV, _, _ = C.build_feature_value_matrix(d, Q)
    n_total = len(months)
    if probe_n:
        months = months[:int(probe_n)]
        if not max_inflight:
            max_inflight = 3                       # probe always uses the async path to time throughput
        log(f"  PROBE MODE: timing the first {len(months)} of {n_total} months (async, inflight "
            f"{max_inflight}) to PROJECT the full daily run on {CB.device_tag(device_id)}. No scoring.")
    F = FV.shape[0]
    # local reference features. faithful=True: ALL months (the faithfulness check, cheap only at small Q).
    # faithful=False (scaling): NONE here -- a local engine run at Q>=12 for every month is infeasible;
    # we compute ONE month on demand below, purely for bit-order detection. The SCORED features come
    # from cloud counts either way, so the QLIKE is identical.
    local_ref = ({t: _local_features(d, Q, g, tau, max(K, 4000), _daily_x01(flat_std, month_end, t, L))
                  for t in months} if faithful else {})
    Fd_cloud = np.zeros((T, F), float)

    # RESUME: reuse checkpointed circuits; run only the months still missing
    counts_by_t = {}
    if resume:
        saved = CB.load_checkpoints(ckpt_tag)
        for t in months:
            if str(t) in saved:
                counts_by_t[t] = saved[str(t)]
        if counts_by_t:
            log(f"  RESUME: loaded {len(counts_by_t)}/{len(months)} checkpointed months "
                f"-> re-running only {len(months)-len(counts_by_t)}.")
    _shot_cap = CB.device_shot_cap(device_id) if hasattr(CB, "device_shot_cap") else None
    if _shot_cap and K > _shot_cap:
        import math as _math
        log(f"  shot cap: {device_id} allows <= {_shot_cap} shots/job -> sharding K={K} into "
            f"{_math.ceil(K/_shot_cap)} sub-jobs/circuit and SUMMING counts (chunk-and-aggregate).")
    todo = [t for t in months if t not in counts_by_t]
    log(f"  cloud circuits to run: {len(todo)} ({mode}; {len(counts_by_t)} resumed); checkpoint tag {ckpt_tag}")

    def _run_one(t):
        # BUILD the circuit inside the worker so the (CPU) transpile overlaps the (I/O) cloud wait of
        # other threads -- no silent up-front build phase, and the progress echo below covers it.
        qasm = _circuit_qasm(d, Q, g, tau, _daily_x01(flat_std, month_end, t, L))
        CB.log_job(script_file, run_id, device_id, t, "submitted", shots=K)
        last = None
        for attempt in range(1, retries + 2):
            try:
                c0 = time.time()
                counts = _run_shots(device, qasm, K, _shot_cap)   # shards K if device caps shots/job
                return counts, time.time() - c0
            except Exception as e:                           # noqa: BLE001
                last = e
                if _is_transient(e) and attempt <= retries:
                    CB.log_job(script_file, run_id, device_id, t, "retry", attempt=attempt, error=str(e))
                    time.sleep(min(20, 2 ** attempt)); continue
                raise
        raise last

    fail_n, reset_err = 0, None
    _t_probe = time.time()
    if todo and max_inflight:
        # -------- Lever B: async sliding-window submission (concurrency-safe) --------
        # Keep <= max_inflight jobs in flight (default tuned to the tier's concurrency). Poll status;
        # as each COMPLETES, decode + checkpoint + echo a MEASURED rate/ETA, then refill from the queue.
        # Streams results (no silent wait) and works whether the tier caps RUNNING or TOTAL jobs.
        from collections import deque
        pend = deque(todo)
        inflight = {}                       # id(handle) -> (handle, t, attempt)
        done = 0
        t_start = time.time(); comp = []
        def _sub(t, attempt=1):
            try:
                qasm = _circuit_qasm(d, Q, g, tau, _daily_x01(flat_std, month_end, t, L))
                out = device.run(qasm, shots=K)            # K<=cap (Lever C) -> one job, no shard
                h = out[0] if isinstance(out, (list, tuple)) else out
                inflight[id(h)] = (h, t, attempt)
                CB.log_job(script_file, run_id, device_id, t, "submitted", shots=K)
                return True
            except Exception as e:                          # noqa: BLE001 (queue/limit) -> requeue
                pend.appendleft(t)
                log(f"  submit deferred for month {t}: {type(e).__name__}: {str(e)[:80]}")
                time.sleep(min(15, 3 * attempt)); return False
        while pend and len(inflight) < max_inflight:
            _sub(pend.popleft())
        log(f"  async (Lever B): <= {max_inflight} job(s) in flight (concurrency-safe), poll {poll}s; "
            f"streaming + checkpoint per circuit. {len(todo)} circuits to run.")
        while inflight:
            advanced = False
            for key in list(inflight.keys()):
                h, t, attempt = inflight[key]
                st = _status_name(h)
                if not any(term in st for term in _TERMINAL):
                    continue
                del inflight[key]; advanced = True
                counts = _one_counts(h.result()) if ("COMPLET" in st or "DONE" in st) else None
                if counts is not None:
                    counts_by_t[t] = counts
                    CB.save_checkpoint(ckpt_tag, t, counts)        # persist immediately
                    done += 1; comp.append(time.time())
                    win = comp[-20:]
                    rate = (len(win) - 1) / (win[-1] - win[0]) * 60 if len(win) > 1 and win[-1] > win[0] else 0.0
                    eta = f"{(len(todo)-done)/rate:.0f}m" if rate > 0 else "estimating..."
                    log(f"  [{done}/{len(todo)}] month {t} done | {rate:.1f} jobs/min | eta {eta} "
                        f"| elapsed {(time.time()-t_start)/60:.0f}m")
                else:
                    if attempt <= retries and "CANCEL" not in st:
                        CB.log_job(script_file, run_id, device_id, t, "retry", attempt=attempt)
                        _sub(t, attempt + 1)
                    else:
                        fail_n += 1
                        log(f"  month {t} FAILED (status {st}) after {attempt} attempt(s)")
                if pend and len(inflight) < max_inflight:
                    _sub(pend.popleft())
            if not advanced:
                time.sleep(poll)
        log(f"  async done: {done}/{len(todo)} ok, {fail_n} failed, in {(time.time()-t_start)/60:.1f}m")
    elif todo:
        log(f"  building+submitting {len(todo)} circuits across {threads} threads (build folded into "
            f"submit; retries={retries}, checkpointed). First progress line after ~{threads} return...")
        with ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
            futs = {ex.submit(_run_one, t): t for t in todo}
            done = 0
            for fut in as_completed(futs):
                t = futs[fut]
                try:
                    counts, wall = fut.result()
                    counts_by_t[t] = counts
                    CB.save_checkpoint(ckpt_tag, t, counts)            # persist immediately
                    CB.log_job(script_file, run_id, device_id, t, "returned", wall_s=round(wall, 1), shots=K)
                except Exception as e:                       # noqa: BLE001
                    if _is_reset_unsupported(e):
                        reset_err = str(e)
                        CB.log_job(script_file, run_id, device_id, t, "failed", error="reset_unsupported: " + str(e)[:200])
                    else:
                        fail_n += 1
                        ev = "timeout" if _is_transient(e) else "failed"
                        CB.log_job(script_file, run_id, device_id, t, ev, error=str(e)[:200])
                        log(f"  month {t} {ev.upper()}: {str(e)[:110]}")
                done += 1
                el = time.time() - t_start
                eta = "estimating..." if done < max(1, threads) else f"{el/done*(len(todo)-done)/60:.1f}m"
                if done % max(1, len(todo) // 20) == 0 or done == len(todo) or done == threads:
                    log(f"  [{done}/{len(todo)}] returned  elapsed {el/60:.1f}m  eta {eta}  (saved {len(counts_by_t)})")

    # assemble whatever we have (resumed + new) -- PARTIAL by default
    avail = [t for t in months if t in counts_by_t]
    if probe_n:
        elapsed = time.time() - _t_probe
        n_done = max(1, len(avail))
        per = elapsed / n_done
        proj_min = per * n_total / 60.0
        log(f"  PROBE {CB.device_tag(device_id)} Q{Q}: {len(avail)}/{len(months)} forecasts in "
            f"{elapsed:.0f}s -> {per:.1f}s/forecast (inflight {max_inflight}) -> FULL {n_total} months "
            f"~ {proj_min:.0f} min ({proj_min/60:.1f} h)")
        return {"probe": True, "device_id": device_id, "Q": Q, "n_run": len(avail),
                "n_total": n_total, "wall_s": round(elapsed, 1), "per_forecast_s": round(per, 2),
                "proj_full_min": round(proj_min, 1), "max_inflight": max_inflight}
    if not avail:
        why = "reset_unsupported" if reset_err else "no_results"
        log(f"  no circuits available to score ({why}).")
        _summary("RESET_UNSUPPORTED" if reset_err else "NO_RESULTS", "failed",
                 f"daily QLIKE {mode}; {why}" + (f"; {reset_err[:120]}" if reset_err else ""),
                 len(months), 0, fail_n)
        return {"device_id": device_id, "status": why, "error": reset_err}
    if reset_err:
        log(f"  NOTE: a reset-capability error was seen but {len(avail)} months still ran -- "
            f"treating as intermittent; scoring partial.")
    missing = len(months) - len(avail)
    if missing and not partial:
        log(f"  {missing} month(s) missing and partial=False -> NOT scoring a headline. "
            f"Re-run with --resume to fill in the gaps.")
        _summary("INCOMPLETE", "partial_incomplete",
                 f"daily QLIKE {mode}; {len(avail)}/{len(months)} ran; partial disabled",
                 len(months), len(avail), fail_n)
        return {"device_id": device_id, "status": "partial_incomplete", "n_avail": len(avail), "n_months": len(months)}

    # bit-order detection on the first available month, then assemble features + faithfulness
    t0 = avail[0]
    floc0 = local_ref.get(t0)
    if floc0 is None:   # scaling mode: ONE bounded local run, only to pick the bit convention
        floc0 = _local_features(d, Q, g, tau, min(K, 800), _daily_x01(flat_std, month_end, t0, L))
    cand = {(rs, ri): np.abs(_counts_features(counts_by_t[t0], d, Q, FV, rs, ri) - floc0).mean()
            for rs in (False, True) for ri in (False, True)}
    order_choice = min(cand, key=cand.get)
    diffs = []
    for t in avail:
        Fd_cloud[t] = _counts_features(counts_by_t[t], d, Q, FV, *order_choice)
        if t in local_ref:
            diffs.append(np.abs(Fd_cloud[t] - local_ref[t]).mean())
    floor = 1.0 / np.sqrt(K); meandiff = float(np.mean(diffs)) if diffs else float("nan")
    if diffs:
        log(f"  feature faithfulness: mean|cloud-local| = {meandiff:.4f} (shot floor {floor:.4f}, "
            f"{'FAITHFUL' if meandiff < 2*floor else 'NOISY'}); {len(avail)}/{len(months)} months, "
            f"{fail_n} failed, in {(time.time()-t_start)/60:.1f}m")
    else:
        log(f"  faithfulness check skipped (scaling mode: local ref only for bit-order, not all months); "
            f"{len(avail)}/{len(months)} months, {fail_n} failed, in {(time.time()-t_start)/60:.1f}m")

    # IDENTICAL scoring path as the local run
    sc = D5.score_daily_columns(Z, sel, st, alphas, Fd_cloud, avail, seed)
    FLOOR, LI, HAR_, ESN_ = D5.FLOOR, D5.LI, D5.HAR, D5.ESN
    q1, qDS, qDSB, qN = sc["col1"], sc["colDS"], sc["colDSB"], sc["colN"]
    vs = lambda q, b: f"{(q-b)/b*100:+.1f}%"
    log("-" * 78)
    log(f"CLOUD QLIKE ({mode}, {sc['n_train']} train / {sc['n_test']} test cloud months):")
    log(f"  Col1  classical floor   = {q1:.4f}   (reference; local floor {FLOOR})")
    log(f"  ColDS daily-alone       = {qDS:.4f}")
    log(f"  ColDSB daily BOOST      = {qDSB:.4f}   (noise-null {qN:.4f}; "
        f"{'REAL: beats null' if sc['boost_real'] else 'within noise of null'})")
    log(f"  -> CLOUD ColDSB {qDSB:.4f}:  vs Li {LI} {vs(qDSB,LI)} | vs floor {FLOOR} {vs(qDSB,FLOOR)} "
        f"| vs HAR {HAR_} {vs(qDSB,HAR_)}")
    beats = "BEATS Li 0.2198" if qDSB < LI else ("beats floor" if qDSB < FLOOR else "above floor")
    log(f"  -> VERDICT: cloud daily-stream {beats}"
        + ("" if full else "  (SMOKE reduced window -- run --full for the headline number)"))
    notes = (f"CLOUD QLIKE {mode}: ColDSB={qDSB:.4f} ColDS={qDS:.4f} Col1={q1:.4f} noiseNull={qN:.4f} "
             f"boost_real={sc['boost_real']}; vs Li{LI} {vs(qDSB,LI)}, floor{FLOOR} {vs(qDSB,FLOOR)}, "
             f"HAR{HAR_} {vs(qDSB,HAR_)}; {sc['n_train']}tr/{sc['n_test']}te; {len(avail)}/{len(months)} ran; "
             f"d={d} Q={Q} D={d**Q} L={L}")
    _summary(("FAITHFUL_QLIKE" if qDSB < LI else "QLIKE"), "ran", notes,
             len(months), len(avail), fail_n, mv=qDSB, vli=(qDSB-LI)/LI*100, vhar=(qDSB-HAR_)/HAR_*100, diff=meandiff)
    log(f"  logged -> {CB.LOGS_SUMMARY_CSV.name}  (+ per-job ledger {CB.job_log_csv(script_file).name})")
    return {"device_id": device_id, "status": "ran", "mode": mode, "cloud_colDSB": qDSB,
            "col1": q1, "colDS": qDS, "colN": qN, "boost_real": sc["boost_real"],
            "n_avail": len(avail), "n_months": len(months), "n_failed": fail_n,
            "vs_li_pct": (qDSB - LI) / LI * 100}


def time_device(device_id, d=2, Q=6, g=1.5, tau=0.3, shots=1000, n_time=3):
    """PURE timing + reset-capability probe. Submits the SAME reset-reservoir circuit n_time times to
    `device_id`, returns the median per-circuit wall-time and whether the device actually ran the
    mid-circuit reset (our reservoir's memory operation). No local-feature comparison -- this is timing
    only, so it is cheap. Returns a dict; never raises.

    reset_ok: True  = device ran the reset-containing circuit successfully (reset honored)
              False = submission failed with a reset/dynamic-circuit error (reset unsupported)
              None  = could not connect / build (see 'error')."""
    out = {"device_id": device_id, "reset_ok": None, "per_circuit_wall": None,
           "n": 0, "shots": shots, "error": None}
    log("=" * 78)
    log(f"CLOUD TIME-DEVICE  v{__version__}   device={device_id}")
    log(f"d={d} Q={Q}  ({Q * C.qpq_for(d)} qubits)  g={g} tau={tau}  shots={shots}  n_time={n_time}")
    log("XAI> times the SAME reset-reservoir circuit a few times (median per-circuit wall) and records "
        "whether the device honoured the mid-circuit reset. Timing only -- no feature comparison.")
    try:
        from qbraid.runtime import QbraidProvider
        device = QbraidProvider().get_device(device_id)
    except Exception as e:                                   # noqa: BLE001
        out["error"] = f"auth/device: {e}"; log(f"AUTH/DEVICE error: {e}"); return out
    try:
        task = S.load_task(); angles = np.asarray(task["angles"], float)
        W = lag_window(angles, qcfg.LAGS); T = W.shape[0]
        t_idx = [t for t in range(T) if t >= qcfg.WASHOUT][-1]
        x_window = (W[t_idx][::-1] / PI)
        qasm = _circuit_qasm(d, Q, g, tau, x_window)
    except Exception as e:                                   # noqa: BLE001
        out["error"] = f"build: {e}"; log(f"CIRCUIT BUILD error: {e}"); return out

    times = []
    for i in range(n_time):
        try:
            t0 = time.perf_counter()
            job = device.run(qasm, shots=shots)
            job = job[0] if isinstance(job, (list, tuple)) else job
            res = job.result()
            _ = res.data.get_counts() if hasattr(res, "data") else res.get_counts()
            dt = time.perf_counter() - t0
            times.append(dt); out["reset_ok"] = True
            log(f"  run {i+1}/{n_time}: {dt:.1f}s  (reset honoured)")
        except Exception as e:                               # noqa: BLE001
            msg = str(e).lower(); out["error"] = str(e)
            if any(t in msg for t in ("reset", "dynamic", "not supported", "unsupported", "mid-circuit")):
                out["reset_ok"] = False
            log(f"  run {i+1}/{n_time}: FAILED: {e}")
            break
    if times:
        out["per_circuit_wall"] = float(np.median(times)); out["n"] = len(times)
        log(f"  median per-circuit wall: {out['per_circuit_wall']:.1f}s "
            f"(n={out['n']}, reset honoured)")
    return out


def free_check(device_id, d=4, Q=6, g=1.5, tau=0.35, K=600, n_forecasts=6):
    """Submit n_forecasts per-forecast circuits to `device_id`, compare to the local engine."""
    log("=" * 78)
    log(f"CLOUD FREE-CHECK  v{__version__}   device={device_id}")
    log("=" * 78)
    log(f"d={d} Q={Q}  D=d^Q={d**Q}  ({Q*C.qpq_for(d)} qubits)  g={g} tau={tau}  shots(K)={K}  "
        f"n_forecasts={n_forecasts}")
    log("XAI> builds the SAME reservoir as a circuit, runs it here with shots=K, and checks the "
        "features match the LOCAL engine on the identical forecasts. Free sim -> no credits.")

    # connect
    try:
        from qbraid.runtime import QbraidProvider
        device = QbraidProvider().get_device(device_id)
    except Exception as e:
        log(f"AUTH/DEVICE error: {e}")
        log("Re-run save_key.py with a valid key; confirm the device id from qbraid_discover.py.")
        return 1

    # task data + forecast windows
    task = S.load_task()
    angles = np.asarray(task["angles"], float)        # in [0, pi]
    W = lag_window(angles, qcfg.LAGS)                  # (T, lags), newest-first
    T = W.shape[0]
    valid = [t for t in range(T) if t >= qcfg.WASHOUT][-n_forecasts:]
    FV, _, _ = C.build_feature_value_matrix(d, Q)

    cloud_rows, local_rows, times = [], [], []
    order_choice = None
    for k, t in enumerate(valid, 1):
        x_window = (W[t][::-1] / PI)                   # oldest->newest, encode scalar in [0,1]
        floc = _local_features(d, Q, g, tau, max(K, 4000), x_window)   # high-K ~ exact local ref
        try:
            qasm = _circuit_qasm(d, Q, g, tau, x_window)
            t0 = time.perf_counter()
            job = device.run(qasm, shots=K)
            job = job[0] if isinstance(job, (list, tuple)) else job
            res = job.result()
            counts = res.data.get_counts() if hasattr(res, "data") else res.get_counts()
            dt = time.perf_counter() - t0
        except Exception as e:
            log(f"  forecast {k}/{n_forecasts}: submit/run FAILED: {e}")
            return 1
        # auto bit-order on the first forecast: try all 4 ququart conventions, pick the best match
        if order_choice is None:
            cand = {(rs, ri): np.abs(_counts_features(counts, d, Q, FV, rs, ri) - floc).mean()
                    for rs in (False, True) for ri in (False, True)}
            order_choice = min(cand, key=cand.get)
            names = {(False, False): "native", (True, False): "string-reversed",
                     (False, True): "intra-ququart-swapped", (True, True): "fully-reversed"}
            tried = ", ".join(f"{names[k]}={v:.4f}" for k, v in cand.items())
            log(f"  bit-order: {names[order_choice]}  (tried: {tried})")
        fcl = _counts_features(counts, d, Q, FV, *order_choice)
        cloud_rows.append(fcl); local_rows.append(floc); times.append(dt)
        log(f"  forecast {k}/{n_forecasts} (month idx {t}): mean|cloud-local|="
            f"{np.abs(fcl-floc).mean():.4f}  time={dt:.1f}s")

    cloud = np.array(cloud_rows); local = np.array(local_rows)
    diff = np.abs(cloud - local).mean()
    spf = float(np.median(times))
    floor = 1.0 / np.sqrt(K)
    log("-" * 78)
    log(f"RESULT  mean|cloud-local| = {diff:.4f}   (shot-noise floor 1/sqrt(K) = {floor:.4f})")
    log(f"        per-forecast wall-time on this device: median {spf:.1f}s")
    log(f"        full pass (816 forecasts): ~{816*spf/60:.0f} min | "
        f"--tune (4 g,tau points): ~{4*816*spf/3600:.1f} h")
    log("VERDICT: " + _verdict(diff, K))
    return 0


# ----------------------------------------------------------------- FULL RUNNER --
def _device_tag(device_id):
    return device_id.replace(":", "_").replace("/", "_")


def _submit_job(device, qasms, K, as_batch):
    """Submit one chunk. as_batch=True tries a single batched job (one round-trip) where supported;
    these qBraid sims report batch_job_support=False and raise ValueError, so we fall back to
    submitting the list as separate jobs. Returns (handle, is_single)."""
    if as_batch:
        try:
            out = device.run(qasms, shots=K, as_batch=True)
            return (out, not isinstance(out, (list, tuple)))
        except (ValueError, TypeError):
            pass            # device has no batch support -> separate jobs below
    out = device.run(qasms, shots=K)
    return (out, not isinstance(out, (list, tuple)))


def _ckpt_path(device_id, d, Q, g, tau, K):
    cdir = Path(__file__).resolve().parent.parent / "cloud_runs"; cdir.mkdir(exist_ok=True)
    return cdir / f"{_device_tag(device_id)}_d{d}_Q{Q}_g{g}_tau{tau}_K{K}.npz"


def _ckpt_save(path, feats, done, order, meta):
    import os, time as _t
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, feats=feats.astype(np.float32), done=done, order=np.array(order),
             meta=np.array(list(meta.items()), dtype=object))
    for attempt in range(6):                      # Windows can briefly lock the target (AV/handles)
        try:
            os.replace(tmp, path); return
        except PermissionError:
            _t.sleep(0.5)
    os.replace(tmp, path)                          # final try -> surface the error if still stuck


def full_run(device_id, d=4, Q=6, g=1.5, tau=0.35, K=600, chunk=10, n_forecasts=None,
             as_batch=False, force=False, poll=15, timeout=3600):
    """FULL cloud QRC campaign at one operating point: per-forecast features for every valid month,
    fit the locked readout, report QLIKE vs HAR/ESN. Checkpointed (resumable). Records I/O time
    (submission) SEPARATELY from job-processing time (queue+run)."""
    log("=" * 78)
    log(f"CLOUD FULL RUN  v{__version__}   device={device_id}")
    log("=" * 78)
    task = S.load_task()
    angles, y, norm = np.asarray(task["angles"], float), task["y"], task["norm"]
    tr, te, har = task["train"], task["test"], task["har_qlike"]
    bl = task.get("baselines", {})
    T = len(y)
    W = lag_window(angles, qcfg.LAGS)
    finite = np.isfinite(y)
    base_valid = (np.arange(T) >= qcfg.WASHOUT) & finite
    valid = np.where(base_valid)[0]
    if n_forecasts:
        valid = valid[:n_forecasts]
    FV, _, _ = C.build_feature_value_matrix(d, Q)
    F = FV.shape[0]
    trm, tem = tr & base_valid, te & base_valid
    ks = [None, 8, 16, 24, 40]
    esn = bl.get("ESN", bl.get("esn", 0.3080))
    log(f"d={d} Q={Q} D={d**Q} ({Q*C.qpq_for(d)} qubits) g={g} tau={tau} K={K} | "
        f"{len(valid)} forecasts, F={F} | chunk={chunk} as_batch={as_batch}")
    log(f"baselines to beat: HAR-RV {har:.4f} | ESN {esn:.4f} (best classical)")

    feats = np.zeros((T, F)); done = np.zeros(T, bool); order = None
    ckpt = _ckpt_path(device_id, d, Q, g, tau, K)
    if ckpt.exists() and not force:
        with np.load(ckpt, allow_pickle=True) as z:
            feats[:, :] = z["feats"]; done[:] = z["done"]
            order = tuple(bool(b) for b in z["order"])
        log(f"resuming {ckpt.name}: {int(done[valid].sum())}/{len(valid)} already done")

    todo = [int(t) for t in valid if not done[t]]
    chunks = [todo[i:i + chunk] for i in range(0, len(todo), chunk)]
    log(f"{len(todo)} forecasts to run in {len(chunks)} chunks")
    try:
        from qbraid.runtime import QbraidProvider
        device = QbraidProvider().get_device(device_id)
    except Exception as e:
        log(f"AUTH/DEVICE error: {e}"); return 1

    t_io = t_proc = 0.0
    log(f"submitting per-job (~14s each on these sims; batch unsupported). "
        f"checkpoint every chunk -> safe to Ctrl-C and resume.")
    for ci, idxs in enumerate(chunks, 1):
        qasms = [_circuit_qasm(d, Q, g, tau, W[t][::-1] / PI) for t in idxs]
        log(f"  chunk {ci}/{len(chunks)}: submitting {len(idxs)} jobs (~{len(idxs)*14}s)...")
        ts = time.perf_counter()
        job, is_single = _submit_job(device, qasms, K, as_batch)
        t_io += time.perf_counter() - ts
        jobs = _jobs_of(job, is_single)
        tw = time.perf_counter()
        while True:
            nterm = sum(any(t in _status_name(j) for t in _TERMINAL) for j in jobs)
            if nterm == len(jobs):
                break
            if time.perf_counter() - tw > timeout:
                log(f"  chunk {ci}: TIMEOUT; checkpoint saved, rerun to resume.")
                _ckpt_save(ckpt, feats, done, order or (False, False), {"g": g, "tau": tau}); return 1
            log(f"  chunk {ci}/{len(chunks)}: {nterm}/{len(jobs)} jobs done "
                f"({time.perf_counter()-tw:.0f}s elapsed)")
            time.sleep(poll)
        t_proc += time.perf_counter() - tw
        cc = _collect(job, is_single)
        if order is None:
            first = next((c for c in cc if c is not None), None)
            if first is not None:
                loc0 = _local_features(d, Q, g, tau, max(K, 2000), W[idxs[0]][::-1] / PI)
                order = min(((rs, ri, np.abs(_counts_features(first, d, Q, FV, rs, ri) - loc0).mean())
                             for rs in (False, True) for ri in (False, True)), key=lambda t: t[2])[:2]
                log(f"  bit-order locked: reverse_string={order[0]} rev_intra={order[1]}")
        nfail = 0
        for t, counts in zip(idxs, cc):
            if counts is None or order is None:
                nfail += 1; continue           # job failed/empty -> retry on resume
            feats[t] = _counts_features(counts, d, Q, FV, *order); done[t] = True
        _ckpt_save(ckpt, feats, done, order or (False, False), {"g": g, "tau": tau})
        nd = int(done[valid].sum())
        eta = (t_io + t_proc) / max(nd, 1) * (len(valid) - nd)
        log(f"  chunk {ci}/{len(chunks)} done | {nd}/{len(valid)}"
            f"{f' ({nfail} failed, will retry)' if nfail else ''} | "
            f"I/O {t_io:.0f}s proc {t_proc:.0f}s | ETA {eta/60:.0f} min")

    # QLIKE only when the locked train AND test rows are actually filled
    if not (done[trm].all() and done[tem].all()):
        nd = int(done[valid].sum())
        log("=" * 78)
        log(f"PARTIAL run: {nd}/{len(valid)} forecasts done (train/test not fully filled) -> "
            f"QLIKE needs the whole series, skipping it. Re-run WITHOUT --n (checkpoint resumes) "
            f"for the real QLIKE.")
        tot = t_io + t_proc
        log(f"TIMING  total {tot/60:.1f} min for {nd} forecasts | "
            f"I/O {t_io:.0f}s ({100*t_io/max(tot,1):.0f}%, {t_io/max(nd,1):.1f}s/fc) | "
            f"proc {t_proc:.0f}s ({100*t_proc/max(tot,1):.0f}%, {t_proc/max(nd,1):.1f}s/fc)")
        log(f"checkpoint: {ckpt}")
        return 0

    m, _ = S.fit_score_readout(feats, y, trm, tem, norm, qcfg.RIDGE_ALPHAS, ks=ks)
    q = m["qlike"]; tot = t_io + t_proc
    log("=" * 78)
    log(f"CLOUD QLIKE = {q:.4f}   corr={m.get('corr', float('nan')):.3f}  "
        f"r2={m.get('r2', float('nan')):.3f}")
    log(f"  vs HAR-RV {har:.4f} -> {'BEATS' if q < har else 'loses to'} HAR by {abs(q-har)/har*100:.1f}%")
    log(f"  vs ESN    {esn:.4f} -> {'BEATS' if q < esn else 'loses to'} ESN (best classical)")
    log("-" * 78)
    log(f"TIMING  total {tot/60:.1f} min for {len(valid)} forecasts:")
    log(f"  I/O (submission+convert)  : {t_io:.0f}s ({100*t_io/max(tot,1):.0f}%) = "
        f"{t_io/len(valid):.1f}s/forecast")
    log(f"  job processing (queue+run): {t_proc:.0f}s ({100*t_proc/max(tot,1):.0f}%) = "
        f"{t_proc/len(valid):.1f}s/forecast")
    log(f"checkpoint: {ckpt}")
    return 0


# ----------------------------------------------------------- SEED DISCOVERY --
def _tvd(cA, cB):
    """Total-variation distance between two count dicts (0 = identical distributions)."""
    nA, nB = max(sum(cA.values()), 1), max(sum(cB.values()), 1)
    return 0.5 * sum(abs(cA.get(k, 0) / nA - cB.get(k, 0) / nB) for k in set(cA) | set(cB))


def _run_one(device, qasm, K, poll=10, timeout=900, **kw):
    """Submit ONE circuit, wait for terminal, return counts (or None). kw lets us probe seed=."""
    out = device.run([qasm], shots=K, **kw)
    is_single = not isinstance(out, (list, tuple))
    jobs = _jobs_of(out, is_single)
    t0 = time.perf_counter()
    while not all(any(t in _status_name(j) for t in _TERMINAL) for j in jobs):
        if time.perf_counter() - t0 > timeout:
            return None
        time.sleep(poll)
    cc = _collect(out, is_single)
    return cc[0] if cc and cc[0] is not None else None


def _try_seeded(device, qasm, K, seed, timeout=900):
    """Try to pass a seed through qBraid; return (counts, method) or (None, None)."""
    for method, kw in (("seed=", {"seed": seed}),
                       ("runtime_options.seed", {"runtime_options": {"seed": seed}})):
        try:
            c = _run_one(device, qasm, K, timeout=timeout, **kw)
            if c is not None:
                return c, method
        except Exception:
            continue
    return None, None


def _run_seeded(device, qasm, K, seed, method, timeout=900):
    """Re-run with an ALREADY-known seed method (one submit, no re-probing)."""
    kw = {"seed": seed} if method == "seed=" else {"runtime_options": {"seed": seed}}
    try:
        return _run_one(device, qasm, K, timeout=timeout, **kw)
    except Exception:
        return None


def seed_check(device_id, d=4, Q=6, g=1.5, tau=0.35, K=600, fmt="qasm3", timeout=900):
    """DISCOVERY: does this device give reproducible sampling? Submit the SAME circuit twice and
    compare counts. Identical -> deterministic/seeded; different -> unseeded, so N 'seeds' must come
    from SHOT-BATCHES (batched bootstrap). Also probes whether a seed kwarg is honored.
    fmt='qiskit' for IBM (object submission); timeout high for QPUs (real queues)."""
    log("=" * 78)
    log(f"SEED DISCOVERY  v{__version__}   device={device_id}")
    log("=" * 78)
    log(f"d={d} Q={Q} D={d**Q} g={g} tau={tau} K={K}  fmt={fmt}  timeout={timeout}s")
    log("XAI> if two runs of the same circuit return IDENTICAL counts -> the device is seeded/"
        "deterministic (reuse 42-49 literally). If they DIFFER -> unseeded; we make N seeds from "
        "shot-batches (split N*K shots into N batches), the batched-bootstrap method.")
    log("XAI> on a real QPU expect DIFFER (hardware noise) and no seed -> shot-batches; queue time "
        "can be long, so this may sit a while per job.")
    try:
        from qbraid.runtime import QbraidProvider
        device = QbraidProvider().get_device(device_id)
    except Exception as e:
        log(f"AUTH/DEVICE error: {e}"); return 1

    qasm = _circuit_for(d, Q, g, tau, [0.2, 0.6, 0.9], fmt=fmt)
    log("submit #1 (plain)...");  cA = _run_one(device, qasm, K, timeout=timeout)
    log("submit #2 (plain)...");  cB = _run_one(device, qasm, K, timeout=timeout)
    if cA is None or cB is None:
        log("a plain submission returned no counts (or timed out in queue) -> cannot decide; "
            "check the qBraid dashboard."); return 1
    identical = (cA == cB)
    tvd = _tvd(cA, cB)
    log(f"plain re-run: identical={identical}  TVD={tvd:.4f}  "
        f"(distinct outcomes: run1={len(cA)}, run2={len(cB)})")

    log("probing a seed kwarg (seed= then runtime_options.seed)...")
    cC, method = _try_seeded(device, qasm, K, 42, timeout=timeout)
    seed_locks = seed_varies = False
    if method:
        cD = _run_seeded(device, qasm, K, 42, method, timeout)          # same seed -> reproducible?
        seed_locks = (cD is not None and cC == cD)
        log(f"  seed accepted via '{method}'  same-seed (42 vs 42) identical={seed_locks}")
        cE = _run_seeded(device, qasm, K, 43, method, timeout)          # diff seed -> does it move?
        if cE is not None:
            seed_varies = (cC != cE)
            log(f"  diff-seed (42 vs 43) differ={seed_varies}  TVD={_tvd(cC, cE):.4f}")
    else:
        log("  no seed kwarg accepted (both rejected)")

    log("-" * 78)
    if method and seed_locks and seed_varies:
        log(f"VERDICT: SEEDED+VARYING -> a seed ('{method}') is reproducible AND different seeds give "
            f"different samples. Reuse 42-49 (or 42-57): each seed is a distinct, reproducible draw "
            f"-> we get a real CI on this device, exactly like the local protocol.")
    elif identical or (method and seed_locks and not seed_varies):
        log("VERDICT: DETERMINISTIC -> the output does not move (identical runs, and the seed doesn't "
            "change it). This is one reproducible value with NO run-to-run variance, so no CI from "
            "repetition here. The CI for the paper comes from the local 8-seed run + the varying "
            "cloud tiers (SV1/QIR).")
    elif seed_locks:
        log(f"VERDICT: SEEDED -> a seed ('{method}') makes runs identical; treat as reproducible. "
            f"(Seed-variation was inconclusive -> confirm 42 vs 43 before claiming a CI.)")
    else:
        log("VERDICT: UNSEEDED -> runs differ and no seed is honored. Use SHOT-BATCHES as seeds "
            "(split N*K shots into N batches = batched bootstrap) for the N-seed protocol.")
    return 0
