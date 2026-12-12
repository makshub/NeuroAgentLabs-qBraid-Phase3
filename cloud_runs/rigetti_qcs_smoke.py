#!/usr/bin/env python3
"""
cloud_runs/rigetti_qcs_smoke.py
===============================
SMALL single-module smoke on the Rigetti QCS/Quil device (rigetti:rigetti:qpu:cepheus-1-108q),
per-minute billed. Minimal end-to-end pipeline + cost test, laddered up in Q.

MEASURED HARDWARE ENVELOPE (2026-07-21 runs) -----------------------------------------------------
  Q=6  ring L3 (36 CZ): COMPLETED 16 s, z_rms 0.103, within coherence (8.5 us vs T2~10 us).
  Q=10 ring L3 (60 CZ): COMPLETED 32 s, z_rms 0.196 (more structure), ~14 us (slightly past T2).
  Q=16 nn  L3 (90 CZ): FAILED -- quilc 30 s COMPILE TIMEOUT (counts=None, ~47 s = queue + 30 s limit).
  Q=20 nn  L3 (114 CZ): FAILED -- same quilc compile timeout.
  => COMPILE ceiling ~Q10-12 (quilc nativizes arbitrary rotations + routes within a 30 s budget). This
     is SEPARATE from decoherence: a decohered job still returns (noisy) counts; these returned none.
     Q=34 (204 CZ) is out of reach on this path, both on compile time and on coherence.

WHAT v1.3.0 CHANGES ------------------------------------------------------------------------------
  (1) HONEST COST READOUT: the old "<= N credits at 12000/min" line multiplied WALL-CLOCK (which
      includes unbilled queue + compile) by the rate -- alarming and wrong. Now we print the full job
      metadata and dig out the real billed-time / cost fields; the projection (~on-QPU ms) is the estimate.
  (2) optimization_level=3 in the local transpile (heavier gate fusion -> fewer gates for quilc),
      which may push the compile ceiling to ~Q12-14. It will NOT reach Q=34.

VARIANT: reset-free (Track F). Faithful reset needs the fresh-ancilla rewrite (separate task).
PATH: gates-only -> compiled path -> quilc nativizes + ROUTES (no coupling map needed).
Structure note: z_rms>0 means "not maximally mixed" (necessary, not sufficient) -- the real test is
predictive power through the Ridge readout, since reset-free bias can also raise z_rms.

version: 1.3.0
CHANGELOG
  1.3.0  (2026-07-21) honest cost readout (full metadata + real billed fields; drop misleading wall-clock
         x rate line); optimization_level=3 to shrink quilc's workload and push the compile ceiling.
  1.2.0  (2026-07-21) default Q=6 after the Q=34 quilc compile timeout; --coupling flag; ladder strategy.
  1.1.0  (2026-07-21) reset-free default after ProtoQuil rejected mid-circuit RESET.
  1.0.0  (2026-07-21) initial Q=34 smoke.

COMMANDS
  dry run (safe, 0 credits):
    python cloud_runs/rigetti_qcs_smoke.py --Q 10

  re-run Q=10 with the fixed cost readout (confirms the REAL billed cost, ~18 credits):
    python cloud_runs/rigetti_qcs_smoke.py --submit --confirm --Q 10

  find the exact compile ceiling with opt3 (run in turn, watch for the quilc timeout):
    python cloud_runs/rigetti_qcs_smoke.py --submit --confirm --Q 12
    python cloud_runs/rigetti_qcs_smoke.py --submit --confirm --Q 14 --coupling nn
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
for p in ("config", "reservoir", "experiments"):
    sys.path.insert(0, str(ROOT / p))
import config_baseline_db as CB          # noqa: E402
import qrc_circuit as C                  # noqa: E402

import warnings as _warnings
import logging as _logging
_warnings.filterwarnings("ignore")
for _n in ("qbraid", "qiskit", "pyquil", "qcs_sdk", "botocore", "urllib3"):
    _logging.getLogger(_n).setLevel(_logging.ERROR)

__version__ = "1.3.0"

DEVICE     = "rigetti:rigetti:qpu:cepheus-1-108q"
D          = 2
G          = CB.G_DEFAULT
TAU        = 0.30
TROTTER    = 1
J          = CB.ISING["J"]
N_INPUT    = CB.N_INPUT
RIGETTI_BASIS = ["rx", "rz", "cz"]
BASE_PER_SHOT_S = 750e-6
PER_MIN_CREDITS_DEFAULT = 12000.0


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


def is_terminal(status):
    s = str(status).upper()
    return any(t in s for t in ("COMPLETED", "DONE", "FAILED", "CANCELLED", "ERROR"))


def build_module_circuit(Q, seed, L, coupling, reset_free):
    rng = np.random.default_rng(seed)
    angles = np.clip(rng.normal(0.5, 0.15, L), 0.0, 1.0)
    return C.build_perforecast_circuit(D, N_INPUT, Q - N_INPUT, J, G, TAU, TROTTER,
                                       angles, coupling=coupling, measure=True, reset_free=reset_free)


def correlator_features(counts, Q):
    total = sum(counts.values())
    z_sum = np.zeros(Q)
    zz_sum = np.zeros((Q, Q))
    for bitstring, n in counts.items():
        bits = np.array([1.0 if b == "0" else -1.0 for b in bitstring.replace(" ", "")])
        if bits.shape[0] != Q:
            continue
        z_sum += bits * n
        zz_sum += np.outer(bits, bits) * n
    z_mean = z_sum / total
    zz_mean = zz_sum / total
    pairwise = [zz_mean[i, j] for i in range(Q) for j in range(i + 1, Q)]
    return np.concatenate([z_mean, np.array(pairwise)]), z_mean


def project_cost(n2q, n1q, n_meas, n_reset, shots, reset_delay, per_min):
    gate_time = n2q * 60e-9 + n1q * 40e-9 + (n_meas + n_reset) * 1e-6
    per_shot = BASE_PER_SHOT_S + gate_time + max(reset_delay, 0.0)
    total_s = per_shot * shots + 5e-3
    return per_shot, total_s, total_s / 60.0 * per_min


def _walk_for_cost(obj, hits, prefix=""):
    """Recurse a metadata dict/list and collect any key that looks like cost/time/usage."""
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
    """Print the FULL metadata and dig out the real billed-time/cost fields. Never present wall-clock
    x rate as the cost (wall-clock includes unbilled queue + compile)."""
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
    ap = argparse.ArgumentParser(description="Small single-module smoke on the Rigetti QCS device.")
    ap.add_argument("--Q", type=int, default=6)
    ap.add_argument("--L", type=int, default=3)
    ap.add_argument("--coupling", choices=["ring", "nn"], default="ring")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--shots", type=int, default=100)
    ap.add_argument("--reset-delay", type=float, default=1e-4)
    ap.add_argument("--opt-level", type=int, default=3, choices=[0, 1, 2, 3],
                     help="local transpile optimization (3 = fewest gates for quilc)")
    ap.add_argument("--with-reset", action="store_true",
                     help="force faithful reset build (mid-circuit RESET -> FAILS on the compiled path)")
    ap.add_argument("--submit", action="store_true", help="actually submit -- REAL CREDITS. Needs --confirm.")
    ap.add_argument("--confirm", action="store_true", help="required alongside --submit")
    ap.add_argument("--poll-interval", type=int, default=15)
    ap.add_argument("--timeout", type=int, default=3600)
    a = ap.parse_args()

    reset_free = not a.with_reset
    variant = "RESET-FREE (Track F)" if reset_free else "WITH-RESET (faithful; rejected by ProtoQuil)"

    run_id = CB.new_run_id()
    t0 = time.time()
    per_min = float(CB.load_calibration(DEVICE).get("per_minute_credits", PER_MIN_CREDITS_DEFAULT))

    log("=" * 92)
    log(f"RIGETTI QCS SMOKE  v{__version__}   run={run_id}   device={CB.device_tag(DEVICE)}")
    log("=" * 92)
    log(f"  1 module: Q={a.Q}  L={a.L}  coupling={a.coupling}  Trotter={TROTTER}  seed={a.seed}  opt={a.opt_level}")
    log(f"  variant: {variant}")

    from qiskit import transpile
    qc = build_module_circuit(a.Q, a.seed, a.L, a.coupling, reset_free)
    if any(inst.operation.name == "delay" for inst in qc.data):
        log("ABORTING: circuit contains a delay -> would divert to the direct path. This smoke is gates-only.")
        return
    tqc = transpile(qc, basis_gates=RIGETTI_BASIS, optimization_level=a.opt_level)
    ops = dict(tqc.count_ops())
    n2q = sum(v for k, v in ops.items() if k in ("cz", "cx", "ecr"))
    n1q = sum(v for k, v in ops.items() if k in ("rx", "rz", "ry", "u", "u3"))
    n_meas = ops.get("measure", a.Q)
    n_reset = ops.get("reset", 0)
    err, src = CB.device_2q_error(DEVICE)
    fid = (1 - err) ** n2q if n2q else None

    log(f"  circuit: depth={tqc.depth()}  2q(cz)={n2q}  1q={n1q}  reset={n_reset}  measure={n_meas}", 1)
    log(f"  survival estimate: (1-{err:.3f})^{n2q} = {fid:.2%}  [{src} 2q error]", 1)
    if n_reset > 0:
        log(f"  WARNING: {n_reset} mid-circuit RESET ops -> quilc rejects these (ProtoQuil). Drop --with-reset.", 1)

    gate_us = (n2q * 60e-9 + n1q * 40e-9) * 1e6
    coh = "WITHIN a few x T2 (should carry signal)" if gate_us <= 12 else "past T2 -> signal degrades (watch z_rms)"
    log(f"  coherence check: ~{gate_us:.1f} us of gates/shot vs T2~10us -> {coh}", 1)
    route_risk = ("low" if n2q <= 60 else ("EDGE (Q10=60CZ compiled at ~32s)" if n2q <= 80
                  else "HIGH (>=90 CZ timed out at 30s)"))
    log(f"  quilc compile-time risk (30 s limit): {route_risk}  [2q={n2q}]", 1)

    per_shot, total_s, credits = project_cost(n2q, n1q, n_meas, n_reset, a.shots, a.reset_delay, per_min)
    log(f"  COST PROJECTION ({per_min:g} credits/min): ~{total_s*1e3:.0f} ms on-QPU -> ~{credits:.0f} credits", 1)

    if not (a.submit and a.confirm):
        log("=" * 92)
        log("DRY RUN ONLY -- no network call, 0 credits spent.")
        return

    if n_reset > 0:
        log("=" * 92)
        log("REFUSING TO SUBMIT: mid-circuit RESET present -> quilc will reject it. Drop --with-reset.")
        return

    log("=" * 92)
    log(f"  SUBMITTING 1 REAL JOB ({variant}, Q={a.Q}): {a.shots} shots, projected ~{credits:.0f} credits.")
    from qbraid.runtime import QbraidProvider
    device = QbraidProvider().get_device(DEVICE)

    live_cap = getattr(device, "num_qubits", None) or getattr(getattr(device, "profile", None), "num_qubits", None)
    if live_cap is not None and a.Q > live_cap:
        log(f"ABORTING: Q={a.Q} exceeds live device qubit count ({live_cap}).")
        return

    try:
        job = device.run(tqc, shots=a.shots,
                         runtime_options={"passive_reset_delay_seconds": a.reset_delay})
    except Exception as e:
        log(f"  submit FAILED: {type(e).__name__}: {str(e)[:200]}", 1)
        CB.log_job(__file__, run_id, DEVICE, "qcs_smoke", "failed", error=e)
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
        log(f"  likely quilc COMPILE TIMEOUT if elapsed ~= queue + 30s and Q>=~12. Lower --Q or raise --opt-level.", 1)
        for attr in ("result", "metadata", "error", "failure_reason"):
            try:
                v = getattr(job, attr, None)
                v = v() if callable(v) else v
                if v:
                    log(f"    job.{attr}: {str(v)[:300]}", 2)
            except Exception:
                pass
        CB.log_job(__file__, run_id, DEVICE, "qcs_smoke", "failed")
        CB.log_run_summary(
            run_id=run_id, start_time=CB._utcnow(), end_time=CB._utcnow(),
            duration_s=round(time.time() - t0, 1), script=Path(__file__).stem,
            device_id=DEVICE, provider="rigetti_qcs", backend="QPU", num_qubits=a.Q,
            n_submitted=1, n_returned=0, n_failed=1, metric_name="z_rms", metric_value="",
            feature_agreement="", verdict="COMPILE-FAIL", status="smoke", proj_usd=0.0, actual_usd=0.0,
            notes=f"Q={a.Q} L={a.L} coupling={a.coupling} n2q={n2q} opt={a.opt_level} -> failed (likely quilc 30s)")
        return

    result = job.result()
    elapsed = time.time() - t_sub
    counts = result.data.get_counts()

    feats, z_mean = correlator_features(counts, a.Q)
    n_unique = len(counts)
    top = sorted(counts.items(), key=lambda kv: -kv[1])[:3]
    z_rms = float(np.sqrt(np.mean(z_mean ** 2)))
    z_bias = float(np.mean(z_mean))    # net bias -- high |bias| may be reset-free drift, not reservoir structure
    log("=" * 92)
    log(f"  RESULT: {n_unique} unique bitstrings / {a.shots} shots; top: {top}", 1)
    log(f"  <Z> rms={z_rms:.3f}  net bias={z_bias:+.3f}  "
        f"({'structure' if z_rms > 0.05 else 'near-mixed (noise floor)'}"
        f"{'; NOTE high |bias| may be reset-free drift, confirm via readout' if abs(z_bias) > 0.3 else ''})", 1)
    report_cost(job, elapsed, credits, per_min, log)

    out = HERE / f"rigetti_qcs_smoke_Q{a.Q}_L{a.L}_{a.coupling}_{run_id}.npz"
    np.savez(out, features=feats, z_mean=z_mean, counts_keys=np.array(list(counts.keys()), dtype=object),
             counts_vals=np.array(list(counts.values())), job_id=str(job_id),
             n2q=n2q, depth=tqc.depth(), shots=a.shots, reset_delay=a.reset_delay,
             reset_free=reset_free, coupling=a.coupling, z_rms=z_rms, z_bias=z_bias)
    log(f"  saved -> {out.name}", 1)

    CB.log_run_summary(
        run_id=run_id, start_time=CB._utcnow(), end_time=CB._utcnow(),
        duration_s=round(time.time() - t0, 1), script=Path(__file__).stem,
        device_id=DEVICE, provider="rigetti_qcs", backend="QPU", num_qubits=a.Q,
        n_submitted=1, n_returned=1, n_failed=0,
        metric_name="z_rms", metric_value=round(z_rms, 4),
        feature_agreement="", verdict=("STRUCTURE" if z_rms > 0.05 else "NOISE-FLOOR"),
        status="smoke", proj_usd=0.0, actual_usd=0.0,
        notes=(f"variant={'reset_free' if reset_free else 'with_reset'}; Q={a.Q} L={a.L} coupling={a.coupling} "
               f"opt={a.opt_level} n2q={n2q}; unique={n_unique}; z_bias={z_bias:.3f}; elapsed={elapsed:.1f}s"),
    )
    log("=" * 92)
    log(f"DONE in {time.time()-t0:.1f}s. Q={a.Q} ran; z_rms={z_rms:.3f}; real cost in the metadata above.", 0)


if __name__ == "__main__":
    main()
