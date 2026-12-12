#!/usr/bin/env python3
"""
cloud_runs/rigetti_discovery_qcs_probe.py
=========================================
Rigetti Cepheus discovery on the QCS / Quil PATH (rigetti:rigetti:qpu:cepheus-1-108q), as opposed to
the AWS Braket path. FREE: reads device metadata, hunts the coupling map across every surface the
device object exposes, and does NO-SPEND compile checks. It never submits a paid QPU job.

WHAT THE v1.1.3 RUN ESTABLISHED (2026-07-21, run 20260721T020801) ----------------------------------
  * device reachable; profile carries num_qubits=107, program_spec=[qasm2, qasm3], and
    pricing=perTask 0 / perShot 0 / perMinute 12000 credits (pure per-minute billing) -- CONFIRMED.
  * mid-circuit measure+reset COMPILES on this path (reset is viable).
  * BUT device._get_target_spec() is NOT a qiskit Target -- it returned nothing my extractor could
    read, so coupling map / native gates / per-edge CZ error all came back empty. The qBraid device
    object does not surface the Cepheus ISA the way a Braket/IBM Target does.

WHAT v1.1.4 DOES (locate the graph, or prove it is submit-time-only) --------------------------------
The v1.1.3 dir listing showed untried surfaces: _get_target_spec (returns SOMETHING, just not a
Target), _target_spec, metadata, _resolve_noise_model, plus transpile/transform. This pass is a
pure DIAGNOSTIC: it DUMPS the raw type/repr/keys of each of those, and tests whether device.transpile
on the real 34-qubit reservoir ROUTES to native rx/rz/cz (=> we can read true routed 2q count offline)
or merely reformats (=> routing is server-side at submit, and the graph must come from QCS/pyQuil).
It also reads num_qubits from the device/profile directly (the v1.1.3 miss). Still 100% free.

Whatever it finds is persisted; whatever it does not, it names precisely so the next step is unambiguous:
  - graph found in one of the surfaces  -> Stage 2 placement proceeds on the real edges,
  - graph only at submit-time           -> we fetch the ISA via QCS/pyQuil (needs QCS creds), OR accept
                                           quilc server-side routing and measure depth from a free
                                           compile-only round-trip.

ANCHORING (single source of truth = config_baseline_db) --------------------------------------------
  device id + tag : CB.DEVICE_TAGS  (rigetti:rigetti:qpu:cepheus-1-108q -> rigetti_qcs)
  calibration     : CB.save_calibration     2q error tiers : CB.device_2q_error
  logging         : CB.new_run_id / log_run_summary / log_job / device_tag

version: 1.1.4
CHANGELOG
  1.1.4  (2026-07-21) ISA-HUNT diagnostic: dump raw _get_target_spec()/_target_spec/metadata/
         _resolve_noise_model(); test whether device.transpile ROUTES or reformats; read num_qubits
         from device/profile directly (v1.1.3 read it only from the empty target). Free.
  1.1.3  (2026-07-21) _get_target_spec() promoted to primary; persist real coupling map; routed
         transpile; state initialised up front. (Run showed target-spec is not a qiskit Target -> ISA
         empty; superseded by the 1.1.4 hunt.)
  1.1.2  (2026-06-26) full pricing + target-spec coupling map + routed transpile (target-spec fallback).
  1.1.1  (2026-06-26) initial QCS-path metadata + ISA introspection + free reset-compile check.

ONE-LINE RUN (your machine, qBraid creds active; FREE -- metadata + compile only, no QPU job):
  python cloud_runs/rigetti_discovery_qcs_probe.py
"""
from __future__ import annotations

import sys
import time
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in ("config", "reservoir", "experiments"):
    sys.path.insert(0, str(ROOT / p))
import config_baseline_db as CB          # noqa: E402

import warnings as _warnings
import logging as _logging
_warnings.filterwarnings("ignore")
for _n in ("qbraid", "qiskit", "pyquil", "qcs_sdk", "botocore", "urllib3"):
    _logging.getLogger(_n).setLevel(_logging.ERROR)

__version__ = "1.1.4"
DEVICE = "rigetti:rigetti:qpu:cepheus-1-108q"     # the QCS / Quil access path


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


def _dump(label, obj, indent=2):
    """Print the raw shape of an unknown object: type, short repr, dict keys or non-dunder dir."""
    if obj is None:
        log(f"{label}: None", indent)
        return
    log(f"{label}: type={type(obj).__name__}", indent)
    r = repr(obj)
    log(f"  repr[:300]: {r[:300]}", indent)
    if isinstance(obj, dict):
        log(f"  dict keys: {list(obj.keys())[:30]}", indent)
    else:
        d = [a for a in dir(obj) if not a.startswith("__")]
        log(f"  attrs: {d[:30]}", indent)


def _call_or_attr(device, name):
    """Return device.<name>() if callable, else device.<name>, else None -- never raises."""
    try:
        v = getattr(device, name, None)
        if callable(v):
            try:
                return v()
            except Exception as e:
                return f"<call raised {type(e).__name__}: {str(e)[:80]}>"
        return v
    except Exception as e:
        return f"<attr raised {type(e).__name__}: {str(e)[:80]}>"


def _find_edges_anywhere(obj, _depth=0):
    """Search an arbitrary object/dict tree (shallow) for something that looks like a coupling graph:
    a list of 2-int pairs, or an 'edges'/'coupling_map' field. Returns a list of [i,j] or None."""
    if obj is None or _depth > 4 or isinstance(obj, (str, bytes, int, float, bool)):
        return None
    # direct list-of-pairs?
    if isinstance(obj, (list, tuple)) and obj:
        try:
            pairs = [[int(a), int(b)] for a, b in obj if len((a, b)) == 2]
            if pairs and all(0 <= a < 500 and 0 <= b < 500 for a, b in pairs):
                return sorted(pairs)
        except Exception:
            pass
    # dict: check the usual keys, then recurse into values
    if isinstance(obj, dict):
        for k in ("coupling_map", "couplingMap", "edges", "Edges", "connectivity"):
            if k in obj:
                got = _find_edges_anywhere(obj[k], _depth + 1)
                if got:
                    return got
        for v in list(obj.values())[:20]:
            got = _find_edges_anywhere(v, _depth + 1)
            if got:
                return got
        return None
    # object: check common attrs, then recurse into a few
    for k in ("coupling_map", "couplingMap", "edges", "connectivity"):
        v = getattr(obj, k, None)
        if v is not None:
            got = _find_edges_anywhere(v, _depth + 1)
            if got:
                return got
    for a in ("architecture", "isa", "instructions", "topology", "graph", "_data", "properties"):
        v = getattr(obj, a, None)
        if v is not None and v is not obj:
            got = _find_edges_anywhere(v, _depth + 1)
            if got:
                return got
    return None


def _native_summary(compiled):
    """Given whatever device.transpile/transform returns (qiskit circuit OR qasm/quil string),
    report (op_counts_or_None, n_2q, has_reset, looks_routed)."""
    # qiskit circuit path
    if hasattr(compiled, "count_ops"):
        ops = dict(compiled.count_ops())
        n2q = sum(v for k, v in ops.items() if k in ("cz", "cx", "ecr", "xy", "iswap"))
        has_reset = "reset" in ops
        looks_routed = bool({"rx", "rz", "cz"} & set(ops.keys()))
        return ops, n2q, has_reset, looks_routed
    # string path (qasm2/qasm3/quil)
    s = str(compiled).lower()
    n2q = s.count("cz ") + s.count("cz(") + s.count("\ncz") + s.count("cx ") + s.count("ecr")
    has_reset = "reset" in s
    looks_routed = ("cz" in s) and ("rx" in s or "rz" in s)
    return None, n2q, has_reset, looks_routed


def main():
    run_id = CB.new_run_id()
    t0 = time.time()

    num_qubits = has_reset = None
    coupling_edges = avg_2q_err = perm = None
    native_gates = []
    per_edge_err = {}
    n_edges = None
    routed_2q = None
    graph_source = None

    log("=" * 90)
    log(f"RIGETTI QCS ISA-HUNT  v{__version__}   run={run_id}   device={CB.device_tag(DEVICE)}")
    log("=" * 90)
    log(f"  target = {DEVICE}")
    log(f"  XAI> v1.1.3 confirmed reset+pricing but the coupling map was hidden. This pass hunts the "
        f"graph across every device surface and tests whether device.transpile routes. All free.")

    try:
        from qbraid.runtime import QbraidProvider
        device = QbraidProvider().get_device(DEVICE)
        CB.log_job(__file__, run_id, DEVICE, "qcs_isa_hunt", "returned")
        log("device: reachable", 1)
    except Exception as e:
        CB.log_job(__file__, run_id, DEVICE, "qcs_isa_hunt", "failed", error=e)
        log(f"device: NOT reachable ({type(e).__name__}: {str(e)[:120]})", 1)
        log("  -> run on your machine with qBraid creds active. Stopping.", 1)
        return

    # --- num_qubits directly from the device/profile (v1.1.3 miss) ---
    num_qubits = (getattr(device, "num_qubits", None)
                  or getattr(getattr(device, "profile", None), "num_qubits", None))
    log(f"num_qubits (device/profile): {num_qubits}", 1)
    if num_qubits:
        fit = 3 * 34
        log(f"  XAI> 3 x 34 = {fit} logical qubits vs {num_qubits} physical -> "
            f"{'FITS' if fit <= num_qubits else 'DOES NOT FIT'} (single-task multiplex feasibility).", 2)

    # --- ISA HUNT: dump each surface, then search each for a coupling graph ---
    log("ISA HUNT -- dumping every surface that might carry the coupling map:", 1)
    for name in ("_get_target_spec", "_target_spec", "metadata", "_resolve_noise_model"):
        val = _call_or_attr(device, name)
        _dump(f"  [{name}]", val, indent=2)
        if not isinstance(val, str):        # skip the "<call raised ...>" sentinels
            edges = _find_edges_anywhere(val)
            if edges and coupling_edges is None:
                coupling_edges = edges
                graph_source = name
                log(f"    -> FOUND {len(edges)} edges in {name}", 2)

    n_edges = len(coupling_edges) if coupling_edges is not None else None
    if coupling_edges is not None:
        log(f"COUPLING MAP: {n_edges} edges found via {graph_source}", 1)
    else:
        log("COUPLING MAP: not found in any device surface (graph is likely resolved server-side at "
            "submit; offline preview needs QCS/pyQuil ISA).", 1)

    # --- does device.transpile ROUTE, or just reformat? (decides offline depth preview) ---
    log("COMPILE-BEHAVIOUR TEST -- transpile the real ring-34 reservoir, inspect the output:", 1)
    try:
        import numpy as np
        import qrc_circuit as C
        ang = np.clip(np.random.default_rng(0).normal(0.5, 0.15, 5), 0, 1)   # L=5
        qc = C.build_perforecast_circuit(2, CB.N_INPUT, 34 - CB.N_INPUT, CB.ISING["J"],
                                         CB.G_DEFAULT, 0.3, 1, ang, coupling="ring", measure=True)
        # decompose the custom UnitaryGates to a generic basis first (same step the submit script does)
        from qiskit import transpile as qk_transpile
        try:
            qc_basis = qk_transpile(qc, basis_gates=["rx", "rz", "cz"], optimization_level=1)
            ops0 = dict(qc_basis.count_ops())
            n2q0 = sum(v for k, v in ops0.items() if k in ("cz", "cx", "ecr"))
            log(f"  local UNROUTED native (no coupling map): 2q={n2q0}  depth={qc_basis.depth()}  ops={ops0}", 2)
        except Exception as e:
            qc_basis = qc
            log(f"  local basis transpile failed ({type(e).__name__}: {str(e)[:80]}) -- passing raw circuit", 2)
        for meth in ("transpile", "transform"):
            fn = getattr(device, meth, None)
            if not callable(fn):
                continue
            try:
                out = fn(qc_basis)
                ops, n2q, hr, routed = _native_summary(out)
                routed_2q = n2q if routed else routed_2q
                has_reset = has_reset or hr
                log(f"  device.{meth}(): out_type={type(out).__name__}  2q={n2q}  reset_in_output={hr}  "
                    f"{'ROUTED (native rx/rz/cz)' if routed else 'reformat-only (NOT routed)'}", 2)
                if ops is not None:
                    log(f"    native op counts: {ops}", 2)
            except Exception as e:
                log(f"  device.{meth}() raised: {type(e).__name__}: {str(e)[:100]}", 2)
        if routed_2q is not None:
            er = avg_2q_err if avg_2q_err is not None else CB.device_2q_error(DEVICE)[0]
            log(f"  XAI> device.transpile ROUTES -> true routed 2q={routed_2q}, est.fid@{er:.3f}="
                f"{(1-er)**routed_2q:.1e}. We can preview modular depth offline, no graph needed.", 2)
        else:
            log(f"  XAI> device.transpile does NOT route (reformat only) -> routed depth is only knowable "
                f"from the QCS/pyQuil ISA or a free compile-only submit. Flagging for the next step.", 2)
    except Exception as e:
        log(f"  compile-behaviour test error: {type(e).__name__}: {str(e)[:120]}", 1)

    # --- pricing (confirmed 12000/min in v1.1.3; re-read + persist) ---
    try:
        prof = getattr(device, "profile", None)
        pricing = getattr(prof, "pricing", None)
        if pricing is not None:
            pm = getattr(pricing, "perMinute", None)
            log(f"PRICING: perMinute={pm!r}  perTask={getattr(pricing,'perTask',None)!r}  "
                f"perShot={getattr(pricing,'perShot',None)!r}", 1)
            try:
                perm = float(str(pm).strip("Credits()' "))
            except Exception:
                perm = None
    except Exception as e:
        log(f"  pricing read error: {type(e).__name__}: {str(e)[:120]}", 1)

    # --- persist whatever truth we captured ---
    calib = {
        "path": "QCS/Quil",
        "source": f"device surfaces; graph_source={graph_source}",
        "reset_support": ("native" if has_reset else "compiles"),
        "num_qubits": num_qubits,
        "native_gates": native_gates[:24],
        "n_edges": n_edges,
    }
    if coupling_edges is not None:
        calib["coupling_map"] = coupling_edges
    if avg_2q_err is not None:
        calib["per_2q_error"] = avg_2q_err
        calib["per_edge_2q_error"] = per_edge_err
    if perm is not None:
        calib["per_minute_credits"] = perm
    if routed_2q is not None:
        calib["routed_2q_ring34"] = routed_2q
    cpath = CB.save_calibration(DEVICE, **calib)
    log(f"saved calibration -> {cpath.name}", 1)

    # --- verdict ---
    if coupling_edges is not None:
        verdict = f"GRAPH-CAPTURED via {graph_source} ({n_edges} edges) -> Stage 2 placement can proceed"
    elif routed_2q is not None:
        verdict = "ROUTES-OFFLINE (no raw graph, but device.transpile routes -> depth previewable; placement needs graph)"
    else:
        verdict = "GRAPH-SUBMIT-TIME-ONLY (no surface exposes it, transpile reformats only -> need QCS/pyQuil ISA)"

    CB.log_run_summary(
        run_id=run_id, start_time=CB._utcnow(), end_time=CB._utcnow(),
        duration_s=round(time.time() - t0, 1), script=Path(__file__).stem,
        device_id=DEVICE, provider="rigetti_qcs", backend="QPU", num_qubits=num_qubits or "",
        n_submitted=0, n_returned=0, n_failed=0,
        metric_name="qcs_isa_hunt", metric_value="",
        feature_agreement="", verdict=verdict, status="probe", proj_usd=0.0, actual_usd=0.0,
        notes=(f"graph_source={graph_source}; n_edges={n_edges}; routed_2q_ring34={routed_2q}; "
               f"reset={has_reset}; per_min_credits={perm}"),
    )
    log("=" * 90)
    log(f"VERDICT: {verdict}", 0)
    log(f"DONE in {time.time()-t0:.1f}s  (free; logged -> {CB.LOGS_SUMMARY_CSV.name})", 0)
    log("  PASTE the ISA HUNT dump + COMPILE-BEHAVIOUR block back -- those two decide Stage 2.", 0)


if __name__ == "__main__":
    main()
