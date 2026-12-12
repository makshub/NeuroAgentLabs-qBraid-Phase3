#!/usr/bin/env python3
"""
cloud_runs/iqm_emerald_discovery_probe.py
==========================================
IQM Emerald (54q) DISCOVERY -- stage D0 (capability) + D1 (layout & readout). Same FREE /
NO-SPEND pattern as rigetti_discovery_d0_probe.py: only reads device metadata and builds &
transpiles circuits LOCALLY. Never submits a paid task.

WHY THIS PROBE ---------------------------------------------------------------------------
Two things make Emerald worth checking before any further Rigetti spend:
  (1) Emerald supports dynamic circuits (mid-circuit measurement + reset) over the STANDARD
      AWS Braket path, per AWS's own GA announcement (2025-07-21). Rigetti's Braket path does
      NOT support this for our reservoir (see config_baseline_db.DEVICE_TAGS comment) -- the
      only way to run our reset-based circuit on Rigetti is the QCS/Quil path, which bills per
      QPU-MINUTE in qBraid credits (12,000/min), not the ordinary per-shot/task USD billing
      every other device in this project uses. Emerald's dynamic-circuit support means it may
      let us run the SAME circuit on ordinary, already-priced Braket billing ($0.16/shot +
      $30/task, per config_baseline_db.DEVICE_COSTS).
  (2) Emerald's published 2q error is 0.005 (99.5% CZ fidelity) -- roughly HALF Rigetti's
      0.009. At the same fidelity floor this roughly doubles the 2q-gate budget, so it is
      worth checking whether a SINGLE connected reservoir survives well past this chip's own
      54-qubit ceiling, before assuming a modular multi-task packing scheme is needed at all.
HARD CAP: Emerald is a real 54-qubit device (GA spec, not a projection). No single task can
exceed 54 qubits here, unlike Cepheus's 107.

WHAT IT DOES (all free) -------------------------------------------------------------------
  D0  capability: same QbraidProvider().get_device(DEVICE) introspection as the Rigetti probe.
  D1  layout: per size Q in IQM_EMERALD_DISCOVERY['size_ladder'], build the SAME reservoir
      circuit (qrc_circuit.build_perforecast_circuit -- identical builder, no new circuit
      logic), transpile to an IQM-native-ish basis, report depth / 2q-count / reset survival.
  D1  readout: reuse the SAME verify_multiplex() exact-check as the Rigetti probe (the
      composition + slicing logic is device-independent).
  PROJECT per-task/window/discovery cost via CB.device_cost -- this one IS in DEVICE_COSTS,
  ordinary USD, no unresolved credit-conversion question.

ANCHORING (single source of truth = config_baseline_db) -----------------------------------
  device id, size ladder, shots, mux packing : CB.IQM_EMERALD_DISCOVERY
  costs                                       : CB.device_cost / CB.DEVICE_COSTS
  reservoir params                            : CB.N_INPUT, CB.G_DEFAULT, CB.ISING
  logging                                     : CB.new_run_id / log_run_summary / log_job / device_tag

version: 1.1.1
CHANGELOG
  1.1.1  (2026-07-13) initial: adapted from rigetti_discovery_d0_probe.py v1.1.2 -- same D0
         capability + D1 layout/readout pattern, IQM Emerald device id / native basis / 54q
         ceiling, sized off IQM_EMERALD_DISCOVERY (config 1.2.16). No new circuit logic --
         reuses qrc_circuit.build_perforecast_circuit and verify_multiplex unchanged.

ONE-LINE RUN (your machine, qBraid creds active; FREE -- metadata + local transpile only):
  python cloud_runs/iqm_emerald_discovery_probe.py
SKIP the live metadata call (local layout/projection only):
  python cloud_runs/iqm_emerald_discovery_probe.py --offline
FAST (transpile 1 step and scale by L; for a quick depth read):
  python cloud_runs/iqm_emerald_discovery_probe.py --quick
"""
from __future__ import annotations

import sys
import time
import argparse
from pathlib import Path

import numpy as np

# --- repo imports (identical pattern to the Rigetti probe) --------------------------------
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in ("config", "reservoir", "experiments"):
    sys.path.insert(0, str(ROOT / p))
import config_baseline_db as CB          # noqa: E402
import qrc_circuit as C                  # noqa: E402  SAME builder as the Rigetti probe -- no new circuit code

import warnings as _warnings
import logging as _logging
_warnings.filterwarnings("ignore")
for _n in ("qbraid", "qiskit", "qiskit_qasm3_import", "botocore", "boto3", "urllib3", "braket"):
    _logging.getLogger(_n).setLevel(_logging.ERROR)

__version__ = "1.1.1"

# reservoir cell -- IDENTICAL to the Rigetti probe's locked daily-stream winner, scaled in Q only
D          = 2
G          = CB.G_DEFAULT
TAU        = 0.30
TROTTER    = 2
J          = CB.ISING["J"]
L          = 22
N_INPUT    = CB.N_INPUT
ED         = CB.IQM_EMERALD_DISCOVERY
DEVICE     = ED["device_id"]
# IQM's published native gate set: arbitrary X/Y rotation (1q) + CZ (2q) -- per AWS Braket GA
# announcement, 2025-07-21. Approximate mapping to qiskit basis names (same "native-ish"
# approximation the Rigetti probe uses for its own basis; exact IQM gate names may differ).
IQM_BASIS = ["rz", "rx", "ry", "cz"]
TWO_Q_ERR, TWO_Q_ERR_SRC = CB.device_2q_error(DEVICE)


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


# =============================================================================
# D0 -- capability (live, free). Identical logic to the Rigetti probe.
# =============================================================================
def probe_capability(run_id):
    out = {"reachable": False, "num_qubits": None, "native_gates": None,
           "reset_support": "unknown", "coupling_map": None, "raw": ""}
    try:
        from qbraid.runtime import QbraidProvider
        device = QbraidProvider().get_device(DEVICE)
        out["reachable"] = True
        CB.log_job(__file__, run_id, DEVICE, "capability", "returned")
    except Exception as e:
        out["raw"] = f"get_device failed: {type(e).__name__}: {str(e)[:200]}"
        CB.log_job(__file__, run_id, DEVICE, "capability", "failed", error=e)
        return out

    prof = getattr(device, "profile", None)
    def grab(*names):
        for src in (device, prof):
            for n in names:
                v = getattr(src, n, None) if src is not None else None
                if v is None and isinstance(src, dict):
                    v = src.get(n)
                if v is not None:
                    return v
        return None
    try:
        out["num_qubits"] = grab("num_qubits", "numQubits", "n_qubits")
        out["native_gates"] = grab("native_gates", "basis_gates", "gateset", "nativeGateSet")
        out["coupling_map"] = grab("coupling_map", "couplingMap", "connectivity", "edges")
        e2 = grab("two_qubit_error", "cz_error", "ecr_error", "avg_2q_error", "twoQubitError")
        if e2 is None:
            f2 = grab("two_qubit_fidelity", "cz_fidelity", "avg_2q_fidelity", "twoQubitFidelity")
            e2 = (1.0 - float(f2)) if f2 is not None else None
        try:
            out["per_2q_error"] = float(e2) if (e2 is not None and 0.0 < float(e2) < 1.0) else None
        except Exception:
            out["per_2q_error"] = None
        blob = str(grab("capabilities", "metadata", "_data") or "") + " " + str(prof or "")
        bl = blob.lower()
        if any(k in bl for k in ("dynamic", "mid-circuit", "mid_circuit", "midcircuit", "reset")):
            out["reset_support"] = "declared" if "reset" in bl or "dynamic" in bl else "unknown"
        out["raw"] = str(prof or device)[:600]
    except Exception as e:
        out["raw"] = f"introspect partial: {type(e).__name__}: {str(e)[:200]}"
    return out


# =============================================================================
# D1 -- circuit cost per size (local transpile; free). Identical logic, IQM basis + cap at 54.
# =============================================================================
def _build_window_angles(Q, n_steps):
    rng = np.random.default_rng(0)
    return np.clip(rng.normal(0.5, 0.15, n_steps), 0.0, 1.0)


def size_depth(Q, quick=False):
    """Same builder + same transpile-only (no coupling_map routing) approach as the Rigetti
    probe -- see that file's docstring for why this is basis-only, not routing-aware."""
    from qiskit import transpile
    steps = 1 if quick else L
    angles = _build_window_angles(Q, steps)
    qc = C.build_perforecast_circuit(D, N_INPUT, Q - N_INPUT, J, G, TAU, TROTTER,
                                     angles, coupling="all", measure=True)
    tqc = transpile(qc, basis_gates=IQM_BASIS + ["reset"], optimization_level=1)
    ops = tqc.count_ops()
    two_q = sum(v for k, v in ops.items() if k in ("cz", "cx", "ecr"))
    depth = tqc.depth()
    has_reset = ops.get("reset", 0) > 0
    if quick:
        depth = depth * L
        two_q = two_q * L
    return {"Q": Q, "qubits": Q * C.qpq_for(D), "depth": int(depth),
            "two_q": int(two_q), "reset_in_circuit": bool(has_reset)}


# D1 readout verification -- import unchanged from the Rigetti probe module (same logic,
# device-independent: composition + bitstring slicing does not depend on which QPU it targets).
sys.path.insert(0, str(HERE))
from rigetti_discovery_d0_probe import verify_multiplex, _exact_probs, _exact_features  # noqa: E402


# =============================================================================
# main
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="IQM Emerald discovery probe (D0+D1, free)")
    ap.add_argument("--offline", action="store_true", help="skip the live metadata call")
    ap.add_argument("--quick", action="store_true", help="transpile 1 step and scale by L (fast depth read)")
    a = ap.parse_args()

    run_id = CB.new_run_id()
    t0 = time.time()
    log("=" * 86)
    log(f"IQM EMERALD DISCOVERY  D0+D1 probe  v{__version__}   run={run_id}   device={CB.device_tag(DEVICE)}")
    log("=" * 86)
    log(f"  cell d={D} Q=<ladder, capped at 54> g={G} tau={TAU} L={L}  (same reservoir as the Rigetti probe)")
    log(f"  XAI> FREE probe. Checks (a) can Emerald run our reset-based circuit over STANDARD Braket "
        f"billing (not a per-minute credit path like Rigetti QCS), (b) depth/2q-count per size up to the "
        f"real 54-qubit ceiling, (c) does multiplex readout still slice correctly, (d) what a real run "
        f"would cost in ordinary USD (CB.DEVICE_COSTS already has this device priced).", 0)

    if a.offline:
        cap = {"reachable": False, "raw": "offline (skipped live metadata)", "num_qubits": None,
               "native_gates": None, "reset_support": "unknown", "coupling_map": None}
        log("D0 capability: SKIPPED (--offline)", 1)
    else:
        log("D0 capability: querying device metadata (free)...", 1)
        cap = probe_capability(run_id)

    if cap["reachable"]:
        calib = {"reset_support": cap["reset_support"], "num_qubits": cap.get("num_qubits"),
                 "native_gates": str(cap.get("native_gates")), "source": "D0 metadata"}
        if cap.get("per_2q_error") is not None:
            calib["per_2q_error"] = cap["per_2q_error"]
        CB.save_calibration(DEVICE, **calib)
        log(f"    reachable=YES  num_qubits={cap.get('num_qubits')}  "
            f"reset/dynamic={cap.get('reset_support')}  2q_err={cap.get('per_2q_error')}", 2)
        log(f"    saved calibration -> {CB.calibration_path(DEVICE).name}  "
            f"(the sweep will read the real 2q error from here)", 2)
        log(f"    native_gates={cap.get('native_gates')}", 2)
        log(f"    coupling_map={'not exposed' if cap.get('coupling_map') is None else cap.get('coupling_map')}", 2)
        log(f"    XAI> reset/dynamic support is the GATE, same as Rigetti: if declared here, our "
            f"reset-based circuit can run on Emerald's STANDARD Braket path (no QCS-style per-minute "
            f"billing needed). If not declared, we fall back to the reset-free variant, same as Rigetti.", 2)
    else:
        log(f"    reachable=NO  ({cap['raw']})", 2)

    log("D1 layout: transpiling reset-based circuit per size (free, local)...", 1)
    for Q in ED["size_ladder"]:
        r = size_depth(Q, quick=a.quick)
        err, src = CB.device_2q_error(DEVICE)
        fid = (1.0 - err) ** r["two_q"]
        log(f"    Q={Q:3d} ({r['qubits']:3d} qubits): depth~{r['depth']:6d}  2q-gates~{r['two_q']:6d}  "
            f"reset={'yes' if r['reset_in_circuit'] else 'no'}  est.fid~{fid:.2e}  (err={err} src={src})", 2)
    log(f"    XAI> est.fid ~ (1-{TWO_Q_ERR})^(2q count) [2q error: {TWO_Q_ERR_SRC}]: same rough survival "
        f"model as the Rigetti probe -- err is roughly half Rigetti's, so expect a materially higher "
        f"viable Q before the fidelity floor bites, but the HARD cap here is the real 54-qubit chip size, "
        f"not the noise floor -- Emerald cannot run a single task above 54 qubits regardless of fidelity.", 2)

    log("D1 readout: verifying multiplex bitstring-slicing (small-size exact check, reused unchanged)...", 1)
    mux_check = verify_multiplex()
    worst = max(mux_check.values())
    for Qs, diff in mux_check.items():
        log(f"    sub Q={Qs}: |multiplex-sliced - standalone| = {diff:.2e}", 2)
    log(f"    -> multiplex readout {'VERIFIED bit-for-bit' if worst < 1e-9 else 'MISMATCH'} (worst {worst:.2e})", 2)

    # ---- cost projection: ordinary USD, this device IS in DEVICE_COSTS ----
    shots = ED["shots"]; n_windows = ED["n_windows"]
    n_tasks_per_window = len(ED["mux_packing"])
    cost_per_task = CB.device_cost(DEVICE, shots=shots, tasks=1)
    cost_per_window = cost_per_task * n_tasks_per_window
    cost_full = cost_per_window * n_windows
    log("PROJECTION (cost from config DEVICE_COSTS -- ordinary USD, no credit-conversion unknowns):", 1)
    log(f"    packing={ED['mux_packing']} -> {n_tasks_per_window} tasks/window, {shots} shots each", 2)
    log(f"    1 task ${cost_per_task:.2f} | 1 window ${cost_per_window:.2f} | "
        f"full discovery ({n_windows} windows, {n_tasks_per_window * n_windows} tasks) ${cost_full:.2f}", 2)

    log("=" * 86)
    log(f"DONE in {time.time()-t0:.1f}s  (free; logged -> logs_summary.csv). Compare est.fid across the "
        f"size_ladder against the 1% floor before deciding whether a single connected reservoir already "
        f"covers this chip's full 54 qubits, or whether modular packing is still needed here too.")
    CB.log_job(__file__, run_id, DEVICE, "D0+D1", "done")


if __name__ == "__main__":
    main()
