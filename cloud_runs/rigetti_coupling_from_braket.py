#!/usr/bin/env python3
"""
cloud_runs/rigetti_coupling_from_braket.py
==========================================
Pull the REAL Cepheus-1-108Q coupling map (+ per-edge CZ fidelity if published) from the AWS Braket
device PROPERTIES, and save it to the shared calibration file. FREE: reads device metadata only,
submits NO task, spends nothing.

WHY THIS EXISTS ------------------------------------------------------------------------------------
The qBraid QCS-path device (rigetti:rigetti:qpu:cepheus-1-108q) is reset-capable and per-minute-billed,
but its object does NOT expose the coupling graph -- the v1.1.3/1.1.4 probes proved it: the metadata
dict, the _target_spec list, and the pipeline methods (_get_target_spec/_resolve_noise_model/transpile,
which each need a run_input_spec arg) all lack connectivity. The SAME physical chip on the AWS Braket
path DOES publish its full connectivity + real-time calibration in device.properties. So we read the
graph from Braket (free) and use it to place the modular reservoir, then submit via the reset-capable
QCS path. Same physical device, identical connectivity graph.

Cepheus-1-108Q architecture (Rigetti/AWS GA, 2026-04-07): twelve 9-qubit chiplets in a 3x4 array, each
a square lattice (each qubit up to 4 nearest neighbours), tunable intra-chiplet couplers + inter-module
couplers (IMCs) between chiplets. Native gates RX/RY + CZ. Median 2Q CZ fidelity 99.1% (-> 0.009 error).
This script reads the ACTUAL per-edge numbers rather than assuming that median.

The saved calibration is keyed by the QCS device tag (rigetti_qcs), because that is the device the
modular submit will run on -- the connectivity is a property of the physical chip, not the access path.

version: 1.0.0
CHANGELOG
  1.0.0  (2026-07-21) initial: read connectivityGraph + per-edge fCZ from Braket properties (with a
         qBraid AWS-path fallback), normalise to an undirected [i,j] edge list, persist to calibration.

ONE-LINE RUN (your machine, AWS/Braket creds active -- the same ones the original Braket runs used):
  python cloud_runs/rigetti_coupling_from_braket.py

  optional, if device discovery cannot find it automatically:
  python cloud_runs/rigetti_coupling_from_braket.py --arn arn:aws:braket:us-west-1::device/qpu/rigetti/Cepheus-1-108Q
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
for _n in ("braket", "boto3", "botocore", "urllib3", "qbraid"):
    _logging.getLogger(_n).setLevel(_logging.ERROR)

__version__ = "1.0.0"
QCS_DEVICE = "rigetti:rigetti:qpu:cepheus-1-108q"   # calibration key (physical chip, QCS access path)


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


def _edges_from_graph(graph):
    """connectivityGraph is {qubit_str: [neighbour_str, ...]} (both directions listed). Return a
    sorted, de-duplicated list of undirected [i, j] int pairs."""
    edges = set()
    for q, nbrs in dict(graph).items():
        try:
            a = int(q)
        except Exception:
            continue
        for n in nbrs:
            try:
                b = int(n)
            except Exception:
                continue
            if a != b:
                edges.add((min(a, b), max(a, b)))
    return sorted([list(e) for e in edges])


def _per_edge_cz_error(provider_props):
    """Best-effort: pull per-edge CZ error (1 - fCZ) from Rigetti's Braket provider specs.
    Structure is historically provider.specs["2Q"]["i-j"] = {"fCZ": ...}. Returns {'i-j': err}."""
    per_edge = {}
    specs = getattr(provider_props, "specs", None)
    if specs is None and hasattr(provider_props, "dict"):
        try:
            specs = provider_props.dict().get("specs")
        except Exception:
            specs = None
    if not isinstance(specs, dict):
        return per_edge
    two_q = specs.get("2Q") or specs.get("2q") or {}
    for edge_key, vals in dict(two_q).items():
        if not isinstance(vals, dict):
            continue
        f = vals.get("fCZ") or vals.get("fCPHASE") or vals.get("fidelity")
        if f is not None:
            try:
                per_edge[str(edge_key)] = round(1.0 - float(f), 5)
            except Exception:
                pass
    return per_edge


def _get_braket_device(arn):
    """Return an AwsDevice for Cepheus, trying an explicit ARN, then name discovery."""
    from braket.aws import AwsDevice
    if arn:
        return AwsDevice(arn)
    # discovery by name across enabled regions
    try:
        found = AwsDevice.get_devices(names=["Cepheus-1-108Q"])
        if found:
            return found[0]
    except Exception as e:
        log(f"  name discovery failed ({type(e).__name__}: {str(e)[:90]}) -- trying known ARNs", 2)
    for cand in (
        "arn:aws:braket:us-west-1::device/qpu/rigetti/Cepheus-1-108Q",
        "arn:aws:braket:us-west-2::device/qpu/rigetti/Cepheus-1-108Q",
    ):
        try:
            d = AwsDevice(cand)
            _ = d.properties            # force a fetch; raises if the ARN is wrong
            return d
        except Exception:
            continue
    return None


def main():
    ap = argparse.ArgumentParser(description="Pull Cepheus coupling map from Braket properties (free).")
    ap.add_argument("--arn", default=None, help="explicit Braket device ARN (skips discovery)")
    a = ap.parse_args()

    run_id = CB.new_run_id()
    t0 = time.time()
    log("=" * 90)
    log(f"RIGETTI COUPLING FROM BRAKET  v{__version__}   run={run_id}   -> calibration({CB.device_tag(QCS_DEVICE)})")
    log("=" * 90)
    log("  FREE: reads Braket device.properties only (topology + calibration). No task submitted.")

    coupling_edges = None
    per_edge_err = {}
    avg_err = None
    num_qubits = None

    # --- primary: native Braket AwsDevice.properties.paradigm.connectivity ---
    try:
        dev = _get_braket_device(a.arn)
        if dev is None:
            log("device: could not resolve a Braket AwsDevice for Cepheus (see fallback note below).", 1)
        else:
            log(f"device: {getattr(dev, 'name', 'Cepheus-1-108Q')} reachable via Braket properties", 1)
            props = dev.properties
            # connectivity graph
            try:
                conn = props.paradigm.connectivity
                graph = getattr(conn, "connectivityGraph", None)
                fully = getattr(conn, "fullyConnected", None)
                if graph:
                    coupling_edges = _edges_from_graph(graph)
                    log(f"  connectivity: {len(coupling_edges)} undirected edges  (fullyConnected={fully})", 2)
                else:
                    log(f"  connectivity graph empty on properties (fullyConnected={fully})", 2)
            except Exception as e:
                log(f"  connectivity read error: {type(e).__name__}: {str(e)[:100]}", 2)
            # qubit count
            try:
                num_qubits = int(props.paradigm.qubitCount)
            except Exception:
                num_qubits = None
            # per-edge CZ error from provider specs
            try:
                per_edge_err = _per_edge_cz_error(props.provider)
                if per_edge_err:
                    avg_err = round(sum(per_edge_err.values()) / len(per_edge_err), 5)
                    log(f"  per-edge CZ error: {len(per_edge_err)} edges characterised, avg={avg_err:.4f} "
                        f"(published median ~0.009)", 2)
                else:
                    log("  per-edge CZ error: not found in provider specs -> published 0.009 stays the fallback", 2)
            except Exception as e:
                log(f"  provider specs read error: {type(e).__name__}: {str(e)[:100]}", 2)
    except ImportError:
        log("device: `braket` SDK not importable in this env -- install amazon-braket-sdk, or run the "
            "qBraid AWS-path fallback below.", 1)
    except Exception as e:
        log(f"device: Braket read failed ({type(e).__name__}: {str(e)[:120]})", 1)

    # --- fallback: qBraid AWS-path device (uses qBraid creds; may or may not expose connectivity) ---
    if coupling_edges is None:
        log("FALLBACK: trying the qBraid AWS-path device object for connectivity...", 1)
        try:
            from qbraid.runtime import QbraidProvider
            qdev = QbraidProvider().get_device("aws:rigetti:qpu:cepheus-1-108q")
            md = getattr(qdev, "metadata", None)
            md = md() if callable(md) else md
            cand = None
            if isinstance(md, dict):
                for k in ("connectivityGraph", "connectivity", "coupling_map", "edges", "paradigm"):
                    if k in md and md[k]:
                        cand = md[k]; break
            if isinstance(cand, dict) and cand:
                coupling_edges = _edges_from_graph(cand)
                log(f"  qBraid AWS-path exposed {len(coupling_edges)} edges", 2)
            else:
                log("  qBraid AWS-path did not expose a connectivity graph either.", 2)
        except Exception as e:
            log(f"  qBraid AWS-path fallback error: {type(e).__name__}: {str(e)[:100]}", 2)

    # --- persist ---
    if coupling_edges is not None:
        calib = {
            "coupling_map": coupling_edges,
            "n_edges": len(coupling_edges),
            "coupling_source": "braket_device_properties",
            "num_qubits": num_qubits or 107,
            "path": "QCS/Quil (graph read from Braket properties; same physical chip)",
        }
        if per_edge_err:
            calib["per_edge_2q_error"] = per_edge_err
        if avg_err is not None:
            calib["per_2q_error"] = avg_err          # device_2q_error() now reports "measured"
        cpath = CB.save_calibration(QCS_DEVICE, **calib)
        log(f"saved calibration -> {cpath.name}  ({len(coupling_edges)} edges"
            + (f", measured avg CZ error {avg_err:.4f}" if avg_err is not None else "") + ")", 1)
        verdict = (f"GRAPH-CAPTURED ({len(coupling_edges)} edges) -> Stage 2 placement can proceed on the "
                   f"real chiplet graph")
    else:
        verdict = ("GRAPH-NOT-READ (neither Braket properties nor qBraid AWS-path exposed connectivity "
                   "here -> check Braket creds/region, or pass --arn)")

    CB.log_run_summary(
        run_id=run_id, start_time=CB._utcnow(), end_time=CB._utcnow(),
        duration_s=round(time.time() - t0, 1), script=Path(__file__).stem,
        device_id=QCS_DEVICE, provider="rigetti_qcs", backend="metadata", num_qubits=num_qubits or "",
        n_submitted=0, n_returned=0, n_failed=0,
        metric_name="coupling_from_braket",
        metric_value=(len(coupling_edges) if coupling_edges is not None else ""),
        feature_agreement="", verdict=verdict, status="probe", proj_usd=0.0, actual_usd=0.0,
        notes=f"edges={len(coupling_edges) if coupling_edges is not None else None}; avg_cz_err={avg_err}",
    )
    log("=" * 90)
    log(f"VERDICT: {verdict}", 0)
    log(f"DONE in {time.time()-t0:.1f}s  (free; logged -> {CB.LOGS_SUMMARY_CSV.name})", 0)
    if coupling_edges is not None:
        log("  Next: Stage 2 reads calibration['coupling_map'] to place three 34-qubit chains on real edges.", 0)
    else:
        log("  Paste the output -- if Braket creds/region are the issue we pass --arn or read via QCS/pyQuil.", 0)


if __name__ == "__main__":
    main()
