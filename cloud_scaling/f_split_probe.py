#!/usr/bin/env python
"""
FULL PATH: C:/Users/milan/code/neuroagent_qrc/cloud_scaling/f_split_probe.py

f_split_probe.py -- SIMPLE CLOUD test for the split-reservoir architecture (Option B). Builds TWO
independent small reservoir blocks (Qa + Qb qubits, each all-to-all coupled WITHIN itself, NO cross-
coupling yet), submits EACH as its own REAL qBraid API job to a cloud device (default: AWS SV1 -- the
fastest/cleanest backend we measured: rel-err 0.031, fast, free), decodes both with the shot correlator,
and CONCATENATES the two feature vectors into one combined vector.

This is deliberately the simplest possible version: prove the submit -> decode -> aggregate loop works
end-to-end ON THE CLOUD, on real traceable jobs, before adding the weak-cross-coupling correction on top
(the next step, once this is confirmed working).

version 1.1.1  (2026-07-03)  first cut.
"""
from __future__ import annotations

import sys
import time
import argparse
from pathlib import Path

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))
import track_c_common as TC                       # noqa: E402
import numpy as np                                # noqa: E402
import config_baseline_db as CB                   # noqa: E402
import qrc_circuit as QC                          # noqa: E402  (low-level gate builders)
import re, math, time as _time                    # noqa: E402
from qiskit import QuantumCircuit, transpile      # noqa: E402
from qiskit.circuit.library import UnitaryGate    # noqa: E402
from qiskit.qasm3 import dumps                    # noqa: E402

__version__ = "1.1.4"   # 2026-07-05: submit via shared TC._run_shots (dropped inlined copy)
log = TC.log

def _decimalize_qasm(qasm, sigfigs=6):
    """Round every in-paren gate angle to `sigfigs` sig figs -> compact, universally-parseable payload
    (same fix validated earlier: ~23% smaller, statevector fidelity 0.99999992, physics-safe)."""
    def _pi(m):
        return f"({eval(m.group(1), {'__builtins__': {}}, {'pi': math.pi}):.{sigfigs}g})"
    qasm = re.sub(r"\(([^()]*\bpi\b[^()]*)\)", _pi, qasm)
    qasm = re.sub(r"\((-?\d+\.\d+(?:[eE][-+]?\d+)?)\)",
                  lambda m: f"({float(m.group(1)):.{sigfigs}g})", qasm)
    return qasm


try:
    CB.register(__file__, __version__, "Simple 2-block cloud split probe (seed for split-reservoir Option B)")
except Exception:
    pass


def build_block_qasm(n, d, J, h, tau, trotter, angles):
    """All-to-all coupling WITHIN a block of n qubits only (no cross terms yet) -- same low-level gates
    (encode/transverse/coupling) as the real reservoir circuit, so this is physically faithful per-block."""
    dt = tau / max(1, trotter)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    Utrans = UnitaryGate(QC.transverse_gate(d, h, dt), label="transv")
    Ucoup = UnitaryGate(np.diag(QC.coupling_diag(d, J, dt)), label="ZZ")
    qc = QuantumCircuit(n, n)
    for x in angles:
        ge = UnitaryGate(QC.encode_gate(d, float(x)), label="enc")
        qc.append(ge, [0])                         # n_input=1 qubit, reset-free (Track F style)
        for _ in range(trotter):
            for (i, j) in pairs:
                qc.append(Ucoup, [i, j])
            for q in range(n):
                qc.append(Utrans, [q])
    qc.measure(range(n), range(n))
    qc = transpile(qc, basis_gates=["rz", "rx", "ry", "h", "cx"], optimization_level=1)
    return _decimalize_qasm(dumps(qc))          # 6-sig-fig angles -> compact payload


def main():
    ap = argparse.ArgumentParser(description="Simple 2-block CLOUD split test (Qa + Qb, no cross-coupling yet)")
    ap.add_argument("--device", default="aws:aws:sim:sv1",
                    help="fastest/cleanest cloud sim we measured (rel-err 0.031); default AWS SV1")
    ap.add_argument("--qa", type=int, default=6)
    ap.add_argument("--qb", type=int, default=6)
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--g", type=float, default=1.5, help="h; J fixed at 1.0 so g=h/J")
    ap.add_argument("--tau", type=float, default=0.30)
    ap.add_argument("--trotter", type=int, default=2)
    ap.add_argument("--L", type=int, default=22)
    ap.add_argument("--K", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    started = time.time(); run_id = CB.new_run_id()
    log("=" * 92)
    log(f"F SPLIT PROBE  v{__version__}   device={CB.device_tag(a.device)}  Qa={a.qa} Qb={a.qb}  K={a.K}")
    log("=" * 92)
    log("  XAI> two INDEPENDENT within-block reservoirs, each submitted as its own REAL cloud API job; "
        "features concatenated. No cross-coupling yet -- this proves the split+aggregate plumbing works "
        "on the cloud before we add the weak-cross-coupling sweep (Option B) on top.", 1)

    rng = np.random.default_rng(a.seed)
    angles = rng.uniform(-1, 1, size=a.L)          # same angles fed to both blocks for this first test

    try:
        device, cap = TC.load_device(a.device)
    except Exception as e:
        log(f"  device load FAILED: {type(e).__name__}: {str(e)[:160]}", 1); return
    log(f"  device loaded: {getattr(device, 'id', a.device)}  shot_cap={cap}", 1)

    results = {}
    for name, n in (("A", a.qa), ("B", a.qb)):
        qasm = build_block_qasm(n, a.d, 1.0, a.g, a.tau, a.trotter, angles)
        cx = sum(1 for ln in qasm.splitlines() if ln.strip().startswith("cx "))
        log(f"  block {name}: {n} qubits, {cx} CX gates, payload {len(qasm) / 1e6:.2f} MB "
            f"-> submitting REAL API job to {CB.device_tag(a.device)}...", 1)
        t0 = time.time()
        item = f"split_{name}_{CB.device_tag(a.device)}"
        CB.log_job(str(_HERE), run_id, a.device, item, "submitted", shots=a.K)
        try:
            counts = TC._run_shots(device, qasm, a.K)          # shared: poll-to-terminal, retry-fetch, real reason
            wall = time.time() - t0
            feat = np.asarray(TC.shot_correlators(counts, a.d, n, False, False), float)
            CB.log_job(str(_HERE), run_id, a.device, item, "returned", wall_s=round(wall, 1), shots=a.K)
            log(f"  block {name}: COMPLETED in {wall:.1f}s | {len(counts)} distinct bitstrings | "
                f"F={feat.shape[0]} features | finite={np.all(np.isfinite(feat))}", 1)
            results[name] = feat
        except Exception as e:
            wall = time.time() - t0
            CB.log_job(str(_HERE), run_id, a.device, item, "failed", wall_s=round(wall, 1),
                       shots=a.K, error=str(e)[:200])
            log(f"  block {name}: FAILED after {wall:.1f}s: {type(e).__name__}: {str(e)[:120]}", 1)
            results[name] = None

    log("=" * 92)
    if results.get("A") is not None and results.get("B") is not None:
        combined = np.concatenate([results["A"], results["B"]])
        log(f"  AGGREGATE: combined feature vector F_total={combined.shape[0]} "
            f"(A:{results['A'].shape[0]} + B:{results['B'].shape[0]})", 0)
        log(f"  first 6 combined features: {np.round(combined[:6], 3).tolist()}", 0)
        log("  VERDICT = SPLIT+AGGREGATE WORKS ON CLOUD (2 real jobs, concatenated).", 0)
        log("  Next (Option B): add the weak cross-block coupling correction and sweep its strength to "
            "find where the split stays numerically close to the true all-to-all circuit.", 0)
        status = "ok"
    else:
        log("  VERDICT = one or both blocks FAILED -- fix that before adding cross-coupling.", 0)
        status = "failed"

    TC.run_summary(str(_HERE), run_id, a.device, started, qa=a.qa, qb=a.qb, K=a.K, status=status,
                   notes=f"split probe A={a.qa}q B={a.qb}q on {CB.device_tag(a.device)}")


if __name__ == "__main__":
    main()
