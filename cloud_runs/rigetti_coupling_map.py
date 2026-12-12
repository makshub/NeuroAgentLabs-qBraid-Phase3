#!/usr/bin/env python3
"""
cloud_runs/rigetti_coupling_map.py
==================================
Get the REAL Cepheus-1-108Q coupling map (+ per-edge CZ error if available) and save it to the shared
calibration file. FREE: reads device metadata / ISA only, submits NO task, spends nothing.

Two methods, tried in order:

  METHOD A -- qBraid-NATIVE (no install, uses only your qBraid creds). PRIMARY.
    The v1.1.4 probe showed device._get_target_spec() and device.transpile() both fail with
    "missing 1 required positional argument: 'run_input_spec'", and device._target_spec is the list
    [ProgramSpec(qasm2), ProgramSpec(qasm3)]. So qBraid HAS the ISA internally (it routes at submit) --
    those methods just need a program spec passed in. This method calls device._get_target_spec(spec)
    for each spec and pulls the coupling map out of the returned qiskit Target.

  METHOD B -- BRAKET properties (fallback; needs amazon-braket-sdk + AWS creds).
    The same physical chip on the Braket path publishes device.properties.paradigm.connectivity.
    Used only if Method A comes back empty.

Cepheus-1-108Q: twelve 9-qubit chiplets in a 3x4 array, each a square lattice (each qubit up to 4
nearest neighbours), tunable intra-chiplet couplers + inter-module couplers. Native RX/RY + CZ, median
2Q CZ fidelity 99.1% (-> 0.009 error). Connectivity is a property of the physical chip, so the saved
calibration is keyed by the QCS device tag (rigetti_qcs) regardless of which method read it.

version: 1.0.0
CHANGELOG
  1.0.0  (2026-07-21) qBraid-native _get_target_spec(spec) as primary (no install), Braket properties
         as fallback; normalise to an undirected [i,j] edge list; persist to calibration. Supersedes
         rigetti_coupling_from_braket.py (delete that file).

ONE-LINE RUN (your machine, qBraid creds active; FREE -- metadata/ISA only, no task):
  python cloud_runs/rigetti_coupling_map.py

  fallback route, only if the run prints GRAPH-NOT-READ:
    pip install amazon-braket-sdk           # then re-run the same command
    python cloud_runs/rigetti_coupling_map.py
    (if that errors on credentials, configure AWS once: `aws configure`, then re-run)
"""
from __future__ import annotations

import sys
import time
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in ("config", "reservoir", "experiments"):
    sys.path.insert(0, str(ROOT / p))
import config_baseline_db as CB          # noqa: E402

import warnings as _warnings
import logging as _logging
_warnings.filterwarnings("ignore")
for _n in ("qbraid", "qiskit", "braket", "boto3", "botocore", "urllib3"):
    _logging.getLogger(_n).setLevel(_logging.ERROR)

__version__ = "1.0.0"
QCS_DEVICE = "rigetti:rigetti:qpu:cepheus-1-108q"   # calibration key (physical chip)
AWS_DEVICE = "aws:rigetti:qpu:cepheus-1-108q"       # same chip, Braket access path


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


def _find_edges_anywhere(obj, _depth=0):
    """Search an arbitrary object/dict tree (shallow) for something shaped like a coupling graph:
    a list of 2-int pairs, or an 'edges'/'coupling_map' field. Returns a list of [i,j] or None."""
    if obj is None or _depth > 5 or isinstance(obj, (str, bytes, int, float, bool)):
        return None
    if isinstance(obj, (list, tuple)) and obj:
        try:
            pairs = [(int(a), int(b)) for a, b in obj if len((a, b)) == 2]
            if pairs and all(0 <= a < 500 and 0 <= b < 500 for a, b in pairs):
                uniq = {(min(a, b), max(a, b)) for a, b in pairs}
                return sorted([list(e) for e in uniq])
        except Exception:
            pass
    if isinstance(obj, dict):
        for k in ("coupling_map", "couplingMap", "edges", "Edges", "connectivity", "connectivityGraph"):
            if k in obj:
                got = _find_edges_anywhere(obj[k], _depth + 1)
                if got:
                    return got
        # connectivityGraph style {q: [neighbours]}
        g = _edges_from_adjacency(obj)
        if g:
            return g
        for v in list(obj.values())[:30]:
            got = _find_edges_anywhere(v, _depth + 1)
            if got:
                return got
        return None
    for k in ("coupling_map", "couplingMap", "edges", "connectivity", "connectivityGraph"):
        v = getattr(obj, k, None)
        if v is not None:
            got = _find_edges_anywhere(v, _depth + 1)
            if got:
                return got
    for a in ("paradigm", "architecture", "isa", "instructions", "topology", "graph",
              "_data", "properties", "target", "_target"):
        v = getattr(obj, a, None)
        if v is not None and v is not obj:
            got = _find_edges_anywhere(v, _depth + 1)
            if got:
                return got
    return None


def _edges_from_adjacency(d):
    """{qubit: [neighbour, ...]} -> sorted undirected [i,j] list, or None if it doesn't look like one."""
    try:
        keys = list(d.keys())
        if not keys:
            return None
        # must look like qubit -> list-of-qubits
        sample = d[keys[0]]
        if not isinstance(sample, (list, tuple)):
            return None
        edges = set()
        for q, nbrs in d.items():
            a = int(q)
            for n in nbrs:
                b = int(n)
                if a != b:
                    edges.add((min(a, b), max(a, b)))
        return sorted([list(e) for e in edges]) if edges else None
    except Exception:
        return None


def _extract_from_target(tgt):
    """From a qiskit Target (or unknown spec object): (edges|None, per_edge_err{}, avg|None,
    num_qubits|None, native_gates[])."""
    per_edge, avg, nq, native = {}, None, None, []
    try:
        from qiskit.transpiler import Target
        if isinstance(tgt, Target):
            native = sorted(tgt.operation_names)
            try:
                nq = int(tgt.num_qubits)
            except Exception:
                nq = None
            cm = None
            for g in (None, "cz", "cx", "ecr", "xy"):
                try:
                    cm = tgt.build_coupling_map(g) if g else tgt.build_coupling_map()
                except Exception:
                    cm = None
                if cm is not None:
                    break
            edges = None
            if cm is not None:
                edges = sorted([[int(a), int(b)] for a, b in cm.get_edges()])
            errs = []
            for g in ("cz", "cx", "ecr", "xy"):
                if g in native:
                    try:
                        props = tgt[g] or {}
                    except Exception:
                        props = {}
                    for qargs, ip in props.items():
                        e = getattr(ip, "error", None) if ip is not None else None
                        if e is not None and qargs is not None and len(qargs) == 2:
                            per_edge[f"{int(qargs[0])}-{int(qargs[1])}"] = float(e)
                            errs.append(float(e))
                    if errs:
                        break
            if errs:
                avg = round(sum(errs) / len(errs), 5)
            return edges, per_edge, avg, nq, native
    except Exception:
        pass
    # not a qiskit Target -- best-effort edge search
    return _find_edges_anywhere(tgt), per_edge, avg, nq, native


def method_a_qbraid_native(log):
    """Drive device._get_target_spec(spec) with each program spec. Returns dict or None."""
    try:
        from qbraid.runtime import QbraidProvider
        device = QbraidProvider().get_device(QCS_DEVICE)
    except Exception as e:
        log(f"  qBraid device not reachable: {type(e).__name__}: {str(e)[:100]}", 2)
        return None
    log("  device reachable; driving _get_target_spec(spec) with each program spec...", 2)

    specs = list(getattr(device, "_target_spec", []) or [])
    # also try string program-type hints in case the arg is a type name
    candidates = specs + ["qasm3", "qasm2"]
    tried = []
    for spec in candidates:
        for fn_name in ("_get_target_spec", "get_target_spec"):
            fn = getattr(device, fn_name, None)
            if not callable(fn):
                continue
            try:
                tgt = fn(spec)
            except Exception as e:
                tried.append(f"{fn_name}({spec!r})->{type(e).__name__}")
                continue
            edges, per_edge, avg, nq, native = _extract_from_target(tgt)
            log(f"    {fn_name}({spec!r}) returned {type(tgt).__name__}; edges={len(edges) if edges else 0}", 2)
            if edges:
                return {"edges": edges, "per_edge": per_edge, "avg": avg,
                        "num_qubits": nq, "native": native, "source": f"qbraid:{fn_name}({spec!r})"}
    if tried:
        log(f"    attempts that raised: {tried[:8]}", 2)
    # last qBraid resort: transpile a small circuit WITH the spec and read used edges (partial graph)
    try:
        from qiskit import QuantumCircuit
        qc = QuantumCircuit(3, 3)
        qc.h(0); qc.cx(0, 1); qc.cx(1, 2); qc.measure(range(3), range(3))
        for spec in specs:
            for fn_name in ("transpile", "transform"):
                fn = getattr(device, fn_name, None)
                if not callable(fn):
                    continue
                try:
                    out = fn(qc, spec)
                except Exception:
                    continue
                edges = _find_edges_anywhere(out)
                if edges:
                    log(f"    {fn_name}(qc, {spec!r}) exposed {len(edges)} used edges (partial)", 2)
                    return {"edges": edges, "per_edge": {}, "avg": None,
                            "num_qubits": None, "native": [], "source": f"qbraid:{fn_name}(spec)-partial"}
    except Exception:
        pass
    return None


def method_b_braket(arn, log):
    """Read device.properties.paradigm.connectivity from Braket. Needs amazon-braket-sdk + AWS creds."""
    try:
        from braket.aws import AwsDevice
    except ImportError:
        log("  amazon-braket-sdk not installed -> `pip install amazon-braket-sdk` then re-run.", 2)
        return None
    dev = None
    if arn:
        try:
            dev = AwsDevice(arn)
        except Exception as e:
            log(f"  AwsDevice({arn}) failed: {type(e).__name__}: {str(e)[:90]}", 2)
    if dev is None:
        try:
            found = AwsDevice.get_devices(names=["Cepheus-1-108Q"])
            dev = found[0] if found else None
        except Exception as e:
            log(f"  device discovery failed: {type(e).__name__}: {str(e)[:90]} (pass --arn)", 2)
    if dev is None:
        for cand in ("arn:aws:braket:us-west-1::device/qpu/rigetti/Cepheus-1-108Q",
                     "arn:aws:braket:us-west-2::device/qpu/rigetti/Cepheus-1-108Q"):
            try:
                d = AwsDevice(cand); _ = d.properties; dev = d; break
            except Exception:
                continue
    if dev is None:
        log("  could not resolve a Braket device (creds/region?) -- pass --arn explicitly.", 2)
        return None
    try:
        props = dev.properties
        graph = props.paradigm.connectivity.connectivityGraph
        edges = _edges_from_adjacency(dict(graph)) if graph else None
        nq = int(getattr(props.paradigm, "qubitCount", 0)) or None
        per_edge = {}
        specs = getattr(props.provider, "specs", None)
        if isinstance(specs, dict):
            for k, v in (specs.get("2Q") or {}).items():
                if isinstance(v, dict):
                    f = v.get("fCZ") or v.get("fCPHASE") or v.get("fidelity")
                    if f is not None:
                        per_edge[str(k)] = round(1.0 - float(f), 5)
        avg = round(sum(per_edge.values()) / len(per_edge), 5) if per_edge else None
        if edges:
            return {"edges": edges, "per_edge": per_edge, "avg": avg,
                    "num_qubits": nq, "native": [], "source": "braket:properties"}
    except Exception as e:
        log(f"  Braket properties read error: {type(e).__name__}: {str(e)[:100]}", 2)
    return None


def main():
    ap = argparse.ArgumentParser(description="Fetch Cepheus coupling map (qBraid-native, Braket fallback).")
    ap.add_argument("--arn", default=None, help="explicit Braket device ARN (Method B only)")
    a = ap.parse_args()

    run_id = CB.new_run_id()
    t0 = time.time()
    log("=" * 90)
    log(f"RIGETTI COUPLING MAP  v{__version__}   run={run_id}   -> calibration({CB.device_tag(QCS_DEVICE)})")
    log("=" * 90)
    log("  FREE: reads ISA / device metadata only. No task submitted, nothing spent.")

    log("METHOD A -- qBraid-native (_get_target_spec(spec)); no install, qBraid creds only:", 1)
    res = method_a_qbraid_native(log)

    if res is None:
        log("METHOD B -- Braket device.properties (needs amazon-braket-sdk + AWS creds):", 1)
        res = method_b_braket(a.arn, log)

    if res and res.get("edges"):
        edges = res["edges"]
        calib = {
            "coupling_map": edges,
            "n_edges": len(edges),
            "coupling_source": res["source"],
            "num_qubits": res.get("num_qubits") or 107,
            "path": "QCS/Quil (connectivity of the physical chip)",
        }
        if res.get("per_edge"):
            calib["per_edge_2q_error"] = res["per_edge"]
        if res.get("avg") is not None:
            calib["per_2q_error"] = res["avg"]           # device_2q_error() -> "measured"
        cpath = CB.save_calibration(QCS_DEVICE, **calib)
        log(f"saved calibration -> {cpath.name}  ({len(edges)} edges via {res['source']}"
            + (f", avg CZ error {res['avg']:.4f}" if res.get("avg") is not None else "") + ")", 1)
        verdict = f"GRAPH-CAPTURED ({len(edges)} edges via {res['source']}) -> Stage 2 placement can proceed"
    else:
        verdict = ("GRAPH-NOT-READ -> run the Braket fallback: `pip install amazon-braket-sdk` then "
                   "re-run; if it errors on creds, `aws configure` once. Or paste this output.")

    CB.log_run_summary(
        run_id=run_id, start_time=CB._utcnow(), end_time=CB._utcnow(),
        duration_s=round(time.time() - t0, 1), script=Path(__file__).stem,
        device_id=QCS_DEVICE, provider="rigetti_qcs", backend="metadata",
        num_qubits=(res.get("num_qubits") if res else "") or "",
        n_submitted=0, n_returned=0, n_failed=0,
        metric_name="coupling_map", metric_value=(len(res["edges"]) if res and res.get("edges") else ""),
        feature_agreement="", verdict=verdict, status="probe", proj_usd=0.0, actual_usd=0.0,
        notes=(f"source={res['source'] if res else None}; "
               f"edges={len(res['edges']) if res and res.get('edges') else None}"),
    )
    log("=" * 90)
    log(f"VERDICT: {verdict}", 0)
    log(f"DONE in {time.time()-t0:.1f}s  (free; logged -> {CB.LOGS_SUMMARY_CSV.name})", 0)


if __name__ == "__main__":
    main()
