#!/usr/bin/env python3
"""
cloud_runs/rigetti_qcs_capacity_probe.py
=========================================
MINIMAL capacity/addressing probe on the Rigetti QCS/Quil device
(rigetti:rigetti:qpu:cepheus-1-108q). Answers ONE narrow question, cleanly isolated from
everything rigetti_qcs_smoke.py is fighting: can this platform address, execute, and return
measurement counts for a Q-qubit register at all -- independent of the quilc compile-timeout
wall and the T2/gate-error walls that block the real reservoir circuit.

WHY THIS SCRIPT EXISTS ------------------------------------------------------------------------
  rigetti_qcs_smoke.py's Q=16-18 failures are NOT capacity failures. They're quilc's ~30s
  server-side compile/route budget being exceeded by a ~90-100 CZ *connected* circuit, and
  separately, a T2 (~10us) coherence budget being exceeded by circuit depth. Both scale with
  2-QUBIT GATE COUNT and CONNECTIVITY, not with register size. The device's "up to 107 qubits"
  capability is a register-addressing fact -- it does not promise any given circuit shape will
  compile in time or survive decoherence.
  This probe holds 2q-gate count and connectivity trivial (default: zero-to-few CZ gates,
  always on disjoint local pairs, never a connected chain) while sweeping register size up to
  RIGETTI_DISCOVERY["max_qubits"] (config_baseline_db.py), so a failure here would mean
  something OTHER than compile-time/coherence is capping usable qubit count -- e.g. a real
  addressing/allocation limit, distinct from what rigetti_qcs_smoke.py is hitting.
  This is Rung 0 of validating RIGETTI_DISCOVERY["mux_packing"] (config_baseline_db.py L723):
  the spatial-multiplex design (several small disjoint reservoir blocks summing to <=107
  qubits in one task) already assumes disjoint blocks compile fast -- this script is the
  cheapest possible test of that assumption, before spending real credits on a full multi-
  block reservoir circuit.

WHAT THIS SCRIPT DELIBERATELY DOES NOT DO --------------------------------------------------
  - It does not build the real qrc_circuit reservoir (no qudit_ops/qudit_engine dependency).
  - It does not pass a coupling_map to the local transpile. The CZ pairs here are placed on
    DISJOINT logical qubit pairs (0-1, 10-11, 20-21, ...) specifically so that even a naive
    all-to-all-assuming local transpile + server-side quilc router has nothing to route --
    each pair is independent regardless of physical adjacency. This is orthogonal to (does not
    test) whether feeding quilc a real ISA coupling_map would raise the ceiling for a
    CONNECTED circuit -- that's a separate follow-up once we can see what the qBraid device
    object exposes for Cepheus's real edges (ask: `print(dir(device))`,
    `device.profile()`/`device.metadata()` on your end and share the output).

version: 1.0.0
CHANGELOG
  1.0.0  (2026-07-21) initial capacity probe. Default Q=102 (RIGETTI_DISCOVERY sweep target,
         config_baseline_db.py L730), --cz-per-block default Q//10 disjoint pairs (trivial to
         compile at any register size), shots=50 (cheap -- this measures addressing, not signal).

COMMANDS
  dry run (safe, 0 credits) -- confirms Q=102 clears the local device.num_qubits check:
    python cloud_runs/rigetti_qcs_capacity_probe.py --Q 102

  the actual probe (real credits, small -- see the printed COST PROJECTION before confirming):
    python cloud_runs/rigetti_qcs_capacity_probe.py --submit --confirm --Q 102

  purest possible first rung -- zero 2-qubit gates, addressing+measurement only:
    python cloud_runs/rigetti_qcs_capacity_probe.py --submit --confirm --Q 102 --cz-per-block 0

  step down if 102 itself fails, to bisect where addressing breaks:
    python cloud_runs/rigetti_qcs_capacity_probe.py --submit --confirm --Q 80
"""
from __future__ import annotations

import sys
import time
import json
import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in ("config",):
    sys.path.insert(0, str(ROOT / p))
import config_baseline_db as CB          # noqa: E402

import warnings as _warnings
import logging as _logging
_warnings.filterwarnings("ignore")
for _n in ("qbraid", "qiskit", "pyquil", "qcs_sdk", "botocore", "urllib3"):
    _logging.getLogger(_n).setLevel(_logging.ERROR)

__version__ = "1.0.0"

DEVICE     = "rigetti:rigetti:qpu:cepheus-1-108q"
RIGETTI_BASIS = ["rx", "rz", "cz"]
BASE_PER_SHOT_S = 750e-6
PER_MIN_CREDITS_DEFAULT = 12000.0
DEVICE_MAX_QUBITS = CB.RIGETTI_DISCOVERY.get("max_qubits", 107)


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


def is_terminal(status):
    s = str(status).upper()
    return any(t in s for t in ("COMPLETED", "DONE", "FAILED", "CANCELLED", "ERROR"))


def build_capacity_circuit(Q, seed, cz_per_block):
    """Q qubits, one random 1q rotation each (so the register isn't trivially |0...0>), then
    `cz_per_block` CZ gates on DISJOINT pairs spaced across the register (never a chain -- each
    pair only touches itself), then measure all Q. No coupling_map is needed for this to
    compile trivially: disjoint pairs need zero SWAPs under ANY physical topology."""
    from qiskit import QuantumCircuit

    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(Q, Q)
    for qb in range(Q):
        qc.rx(float(rng.uniform(0.1, np.pi - 0.1)), qb)
        qc.rz(float(rng.uniform(0, 2 * np.pi)), qb)

    if cz_per_block > 0 and Q >= 2:
        stride = max(1, Q // cz_per_block)
        placed = 0
        i = 0
        while i + 1 < Q and placed < cz_per_block:
            qc.cz(i, i + 1)
            placed += 1
            i += stride
        if placed < cz_per_block:
            log(f"  NOTE: requested {cz_per_block} CZ pairs but only room for {placed} disjoint "
                f"pairs at stride {stride} -- placed {placed}.", 1)

    qc.measure(range(Q), range(Q))
    return qc


def project_cost(n2q, n1q, n_meas, shots, per_min):
    gate_time = n2q * 60e-9 + n1q * 40e-9 + n_meas * 1e-6
    per_shot = BASE_PER_SHOT_S + gate_time
    total_s = per_shot * shots + 5e-3
    return per_shot, total_s, total_s / 60.0 * per_min


def _walk_for_cost(obj, hits, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            kk = f"{prefix}.{k}" if prefix else str(k)
            if any(t in str(k).lower() for t in ("cost", "credit", "time", "duration", "billed", "usage", "exec")):
                if not isinstance(v, (dict, list)):
                    hits[kk] = v
            _walk_for_cost(v, hits, kk)
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:10]):
            _walk_for_cost(v, hits, f"{prefix}[{i}]")


def report_cost(job, elapsed_s, projected_credits, per_min, log):
    md = None
    try:
        md = job.metadata() if callable(getattr(job, "metadata", None)) else getattr(job, "metadata", None)
    except Exception:
        md = None
    if md is not None:
        try:
            log("full job.metadata:", 1)
            for line in json.dumps(md, indent=2, default=str).splitlines():
                log(line, 3)
        except Exception:
            log(f"job.metadata (repr): {str(md)[:800]}", 1)
        hits = {}
        _walk_for_cost(md if isinstance(md, (dict, list)) else {}, hits)
        if hits:
            log("cost/time fields found in metadata (this is the REAL cost, if present):", 1)
            for k, v in hits.items():
                log(f"{k} = {v}", 3)
        else:
            log("no explicit cost/time field in metadata -> check the qBraid console for billed credits.", 1)
    log(f"COST: wall-clock {elapsed_s:.1f}s is NOT the bill (it includes queue + compile). Billed = on-QPU "
        f"execution only; projected ~{projected_credits:.0f} credits at {per_min:g}/min.", 1)


def main():
    ap = argparse.ArgumentParser(description="Minimal capacity/addressing probe on the Rigetti QCS device.")
    ap.add_argument("--Q", type=int, default=102)
    ap.add_argument("--cz-per-block", type=int, default=None,
                     help="disjoint CZ pairs to include (default: Q//10). 0 = pure addressing test.")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--shots", type=int, default=50)
    ap.add_argument("--opt-level", type=int, default=3, choices=[0, 1, 2, 3])
    ap.add_argument("--submit", action="store_true", help="actually submit -- REAL CREDITS. Needs --confirm.")
    ap.add_argument("--confirm", action="store_true", help="required alongside --submit")
    ap.add_argument("--poll-interval", type=int, default=15)
    ap.add_argument("--timeout", type=int, default=600)
    a = ap.parse_args()

    cz_per_block = a.Q // 10 if a.cz_per_block is None else a.cz_per_block

    run_id = CB.new_run_id()
    t0 = time.time()
    per_min = float(CB.load_calibration(DEVICE).get("per_minute_credits", PER_MIN_CREDITS_DEFAULT))

    log("=" * 92)
    log(f"RIGETTI QCS CAPACITY PROBE  v{__version__}   run={run_id}   device={CB.device_tag(DEVICE)}")
    log("=" * 92)
    log(f"  Q={a.Q}  cz_per_block={cz_per_block} (disjoint pairs, no chain)  seed={a.seed}  opt={a.opt_level}")
    log(f"  device qubit ceiling (RIGETTI_DISCOVERY.max_qubits): {DEVICE_MAX_QUBITS}", 1)
    if a.Q > DEVICE_MAX_QUBITS:
        log(f"ABORTING: Q={a.Q} exceeds the configured device ceiling ({DEVICE_MAX_QUBITS}).")
        return

    from qiskit import transpile
    qc = build_capacity_circuit(a.Q, a.seed, cz_per_block)
    tqc = transpile(qc, basis_gates=RIGETTI_BASIS, optimization_level=a.opt_level)
    ops = dict(tqc.count_ops())
    n2q = sum(v for k, v in ops.items() if k in ("cz", "cx", "ecr"))
    n1q = sum(v for k, v in ops.items() if k in ("rx", "rz", "ry", "u", "u3"))
    n_meas = ops.get("measure", a.Q)
    err, src = CB.device_2q_error(DEVICE)
    fid = (1 - err) ** n2q if n2q else 1.0

    log(f"  circuit: depth={tqc.depth()}  2q(cz)={n2q}  1q={n1q}  measure={n_meas}", 1)
    log(f"  survival estimate: (1-{err:.3f})^{n2q} = {fid:.2%}  [{src} 2q error] -- irrelevant to this "
        f"probe's pass/fail, kept for comparability with rigetti_qcs_smoke.py logs", 1)
    log(f"  quilc compile-time risk: LOW BY CONSTRUCTION -- {n2q} CZ gates on disjoint pairs, "
        f"no chain/connected structure to route (smoke.py's danger zone starts ~85 CZ on a CONNECTED "
        f"chain; this is a different, easier problem for the router)", 1)

    per_shot, total_s, credits = project_cost(n2q, n1q, n_meas, a.shots, per_min)
    log(f"  COST PROJECTION ({per_min:g} credits/min): ~{total_s*1e3:.0f} ms on-QPU -> ~{credits:.0f} credits", 1)

    if not (a.submit and a.confirm):
        log("=" * 92)
        log("DRY RUN ONLY -- no network call, 0 credits spent.")
        return

    log("=" * 92)
    log(f"  SUBMITTING 1 REAL JOB (capacity probe, Q={a.Q}): {a.shots} shots, projected ~{credits:.0f} credits.")
    from qbraid.runtime import QbraidProvider
    device = QbraidProvider().get_device(DEVICE)

    live_cap = getattr(device, "num_qubits", None) or getattr(getattr(device, "profile", None), "num_qubits", None)
    if live_cap is not None and a.Q > live_cap:
        log(f"ABORTING: Q={a.Q} exceeds live device qubit count ({live_cap}).")
        return
    log(f"  live device.num_qubits reports: {live_cap}", 1)

    try:
        job = device.run(tqc, shots=a.shots)
    except Exception as e:
        log(f"  submit FAILED: {type(e).__name__}: {str(e)[:300]}", 1)
        CB.log_job(__file__, run_id, DEVICE, "capacity_probe", "failed", error=e)
        return
    job_id = getattr(job, "id", None)
    log(f"  job submitted: {job_id}", 1)

    t_sub = time.time()
    last = None
    while True:
        status = job.status()
        if str(status).upper() != str(last).upper():
            log(f"  status: {status}  (elapsed {time.time()-t_sub:.0f}s)", 1)
            last = status
        if is_terminal(status):
            break
        if time.time() - t_sub > a.timeout:
            log(f"  TIMEOUT after {a.timeout}s, still '{status}'. Retrieve later with job id {job_id}.", 1)
            return
        time.sleep(a.poll_interval)

    if "COMPLET" not in str(status).upper() and "DONE" not in str(status).upper():
        log(f"  job ended non-successfully: {status}  (elapsed {time.time()-t_sub:.0f}s)", 1)
        log(f"  IMPORTANT: unlike smoke.py, this is NOT expected to be a quilc compile timeout "
            f"(2q count is trivial and disjoint). If this fails, it points at something else -- "
            f"a real addressing/allocation cap, a shots/task limit at this Q, or an infra issue. "
            f"Worth filing as a distinct finding rather than assuming 'same cause as smoke.py'.", 1)
        for attr in ("result", "metadata", "error", "failure_reason"):
            try:
                v = getattr(job, attr, None)
                v = v() if callable(v) else v
                if v:
                    log(f"    job.{attr}: {str(v)[:400]}", 2)
            except Exception:
                pass
        CB.log_job(__file__, run_id, DEVICE, "capacity_probe", "failed")
        CB.log_run_summary(
            run_id=run_id, start_time=CB._utcnow(), end_time=CB._utcnow(),
            duration_s=round(time.time() - t0, 1), script=Path(__file__).stem,
            device_id=DEVICE, provider="rigetti_qcs", backend="QPU", num_qubits=a.Q,
            n_submitted=1, n_returned=0, n_failed=1, metric_name="", metric_value="",
            feature_agreement="", verdict="CAPACITY-FAIL", status="probe", proj_usd=0.0, actual_usd=0.0,
            notes=f"Q={a.Q} cz_per_block={cz_per_block} n2q={n2q} opt={a.opt_level} -> failed, cause unclear")
        return

    result = job.result()
    elapsed = time.time() - t_sub
    counts = result.data.get_counts()
    n_unique = len(counts)
    lengths = {len(b.replace(" ", "")) for b in counts.keys()}
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:3]

    log("=" * 92)
    log(f"  RESULT: {n_unique} unique bitstrings / {a.shots} shots; bitstring length(s) seen: {lengths} "
        f"(expect {{{a.Q}}}); top: {top}", 1)
    if lengths == {a.Q}:
        log(f"  CAPACITY CONFIRMED: all returned bitstrings address the full Q={a.Q} register.", 1)
    else:
        log(f"  WARNING: returned bitstring length(s) {lengths} != Q={a.Q} -- register may not be "
            f"fully addressed as expected. Worth a closer look before trusting Q={a.Q} results elsewhere.", 1)
    report_cost(job, elapsed, credits, per_min, log)

    out = HERE / f"rigetti_qcs_capacity_Q{a.Q}_{run_id}.npz"
    np.savez(out, counts_keys=np.array(list(counts.keys()), dtype=object),
             counts_vals=np.array(list(counts.values())), job_id=str(job_id),
             n2q=n2q, cz_per_block=cz_per_block, depth=tqc.depth(), shots=a.shots)
    log(f"  saved -> {out.name}", 1)

    CB.log_job(__file__, run_id, DEVICE, "capacity_probe", "completed")
    CB.log_run_summary(
        run_id=run_id, start_time=CB._utcnow(), end_time=CB._utcnow(),
        duration_s=round(time.time() - t0, 1), script=Path(__file__).stem,
        device_id=DEVICE, provider="rigetti_qcs", backend="QPU", num_qubits=a.Q,
        n_submitted=1, n_returned=1, n_failed=0,
        metric_name="bitstring_len_ok", metric_value=int(lengths == {a.Q}),
        feature_agreement="", verdict="CAPACITY-OK" if lengths == {a.Q} else "CAPACITY-PARTIAL",
        status="probe", proj_usd=0.0, actual_usd=0.0,
        notes=(f"Q={a.Q} cz_per_block={cz_per_block} n2q={n2q} opt={a.opt_level}; "
               f"unique={n_unique}; elapsed={elapsed:.1f}s"))
    log("=" * 92)
    log(f"DONE in {time.time()-t0:.1f}s. Q={a.Q} capacity probe result above.", 0)


if __name__ == "__main__":
    main()
