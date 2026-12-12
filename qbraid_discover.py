#!/usr/bin/env python3
"""
qbraid_discover.py  --  qBraid environment DISCOVERY (read-only; spends NO credits by default)
==============================================================================================
Lists every device this account can reach -- qubit limit, online status, queue depth, provider,
and per-task / per-shot / per-minute credit pricing -- confirms the API key authenticated, and
EXPORTS the full inventory to qbraid_inventory.csv. Submits NO jobs unless --smoke (one 2-qubit
Bell on the FREE QIR sim, which costs nothing).

Three-tier plan this maps onto (all empirically confirmed):
  - LOCAL   : exact statevector, ~12 qubits  (= 6 ququarts at d=4)   -- development / exact reference
  - QIR-SV  : qbraid:qbraid:sim:qir-sv, 30 q (= 15 ququarts at d=4), FREE   -- final validation
  - SV1     : aws:aws:sim:sv1, 34 q (= 17 ququarts at d=4), 7.5 credits/min  -- production

ONE-LINE RUN COMMANDS (in the env where qbraid is installed):
  python qbraid_discover.py            # full inventory + CSV export, no credits spent
  python qbraid_discover.py --smoke    # also fire one FREE Bell at the QIR sim

CHANGELOG
  1.1.1  initial: auth, device table, highlight QIR sim + SV1, best-effort credits, --smoke, _xai.txt.
  1.1.2  exact device IDs ('qbraid:qbraid:sim:qir-sv' FREE, 'aws:aws:sim:sv1' CHARGES); free/paid labels.
  1.1.3  FIX auth: get_devices() is the REAL auth gate; guard credits probe; clear 401 guidance.
  1.1.4  FIX: restore rows init (NameError) so the inventory table builds.
  1.1.5  richer parse (type from 'simulator', queue_depth, provider, per-task/shot/minute pricing,
         target program types, FREE flag); NO column truncation; CSV export (qbraid_inventory.csv);
         summary of free online simulators; d=2/d=4 capacity note on the targets.
"""
from __future__ import annotations

__version__ = "1.1.5"

import argparse
import csv
import sys
import time
from pathlib import Path


def ts():
    return time.strftime("[%H:%M:%S]")

def log(msg="", indent=0):
    print(f"{ts()} {'  ' * indent}{msg}", flush=True)

def xai(msg, indent=1):
    print(f"{ts()} {'  ' * indent}XAI> {msg}", flush=True)


def import_provider():
    try:
        from qbraid.runtime import QbraidProvider
        return QbraidProvider, "qbraid.runtime"
    except Exception:
        from qbraid import QbraidProvider
        return QbraidProvider, "qbraid"


def sdk_version():
    try:
        import qbraid
        return getattr(qbraid, "__version__", "unknown")
    except Exception:
        return "unknown"


def get_attr_any(obj, names):
    for n in names:
        if hasattr(obj, n):
            try:
                v = getattr(obj, n)
                return v() if callable(v) else v
            except Exception:
                continue
    return None


def fetch_credits(provider):
    """Best-effort credit balance; the web UI is authoritative. Fully guarded."""
    try:
        client = provider.client
    except Exception:
        client = None
    if client is not None:
        v = get_attr_any(client, ["get_credits", "credits", "get_credit_balance"])
        if v is not None:
            return v
    try:
        import qbraid_core
        for svc in ("quantum", "runtime"):
            try:
                qc = qbraid_core.client(svc)
            except Exception:
                continue
            v = get_attr_any(qc, ["get_credits", "credits", "get_credit_balance"])
            if v is not None:
                return v
    except Exception:
        pass
    return None


def device_row(dev):
    """Uniform summary dict pulled from device.metadata() (rich) with attribute fallbacks."""
    try:
        md = dev.metadata() if hasattr(dev, "metadata") else {}
    except Exception:
        md = {}
    md = md or {}

    def g(*keys, default=None):
        for k in keys:
            if md.get(k) is not None:
                return md.get(k)
        return default

    # type: prefer the 'simulator' boolean, else device_type/paradigm
    sim = md.get("simulator")
    if sim is True:
        dtype = "SIM"
    elif sim is False:
        dtype = "QPU"
    else:
        dtype = g("device_type", "paradigm", default="?")

    pricing = md.get("pricing") or {}
    per_task = pricing.get("perTask")
    per_shot = pricing.get("perShot")
    per_min = pricing.get("perMinute")
    free = all((x == 0) for x in (per_task, per_shot, per_min) if x is not None) and bool(pricing)

    try:
        st = dev.status()
        status = getattr(st, "name", str(st))
    except Exception:
        status = "?"

    rc = md.get("runtime_config") or {}
    targets = rc.get("target_program_type") if isinstance(rc, dict) else None

    return {
        "id": g("device_id") or getattr(dev, "id", None),
        "name": g("name", default=""),
        "type": dtype,
        "qubits": g("num_qubits", "qubits"),
        "status": status,
        "queue": g("queue_depth"),
        "provider": g("provider_name"),
        "perTask": per_task, "perShot": per_shot, "perMinute": per_min,
        "free": free,
        "targets": targets,
    }


def main():
    ap = argparse.ArgumentParser(description="qBraid environment discovery (read-only by default)")
    ap.add_argument("--smoke", action="store_true",
                    help="ALSO submit ONE 2-qubit Bell to the FREE QIR sim (costs nothing)")
    ap.add_argument("--shots", type=int, default=20, help="shots for the --smoke Bell test")
    a = ap.parse_args()

    QIR_ID = "qbraid:qbraid:sim:qir-sv"   # FREE
    SV1_ID = "aws:aws:sim:sv1"            # CHARGES (per-minute)

    print("=" * 92)
    log(f"qBraid ENVIRONMENT DISCOVERY  v{__version__}   (read-only unless --smoke)")
    print("=" * 92)
    xai("Lists devices, qubit limits, status, queue, and credit pricing; confirms the key; exports a "
        "CSV. Submits NO jobs (no credits) unless --smoke.", 0)
    log(f"qbraid SDK version: {sdk_version()}", 0)

    # ---- auth (real verification) ----------------------------------------
    try:
        QbraidProvider, where = import_provider()
        provider = QbraidProvider()
        devices = provider.get_devices()
        log(f"AUTH OK -- key VERIFIED; {len(devices)} devices visible (from {where}).", 1)
    except Exception as e:
        log(f"AUTH FAILED: {e}", 1)
        xai("The stored key was rejected (401). Re-run save_key.py with a fresh key from "
            "account.qbraid.com > Account > API Keys; unset QBRAID_API_KEY if it is set.")
        return 1

    credits = fetch_credits(provider)
    log(f"CREDITS: {credits if credits is not None else 'not exposed by SDK -- see account.qbraid.com (expected 20,000)'}", 1)

    # ---- build inventory --------------------------------------------------
    rows = []
    for dev in devices:
        try:
            rows.append(device_row(dev))
        except Exception as e:
            log(f"(skipped a device: {e!r})", 1)
    rows.sort(key=lambda r: (r["type"] or "", -(r["qubits"] or 0)))

    # ---- print WIDE table (no truncation) --------------------------------
    print("-" * 92)
    log("DEVICE INVENTORY", 0)
    id_w = max([len(str(r["id"])) for r in rows] + [9])
    hdr = f"{'qbraid_id':<{id_w}}  {'type':<4} {'qubits':>6} {'status':<11} {'free':<5} pricing(task/shot/min)"
    log(hdr, 1)
    log("-" * len(hdr), 1)
    for r in rows:
        price = f"{r['perTask']}/{r['perShot']}/{r['perMinute']}"
        log(f"{str(r['id']):<{id_w}}  {str(r['type']):<4} {str(r['qubits']):>6} "
            f"{str(r['status']):<11} {('YES' if r['free'] else 'no'):<5} {price}", 1)
    xai(f"{len(rows)} devices. 'free' = task+shot+minute all zero. Pricing is in qBraid credits.")

    # ---- CSV export -------------------------------------------------------
    try:
        csv_path = Path(__file__).with_name("qbraid_inventory.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["device_id", "name", "type", "num_qubits", "status", "queue_depth",
                        "provider", "perTask", "perShot", "perMinute", "free", "target_program_type"])
            for r in rows:
                w.writerow([r["id"], r["name"], r["type"], r["qubits"], r["status"], r["queue"],
                            r["provider"], r["perTask"], r["perShot"], r["perMinute"], r["free"],
                            r["targets"]])
        log(f"wrote {csv_path.name}  (full inventory, {len(rows)} rows)", 1)
    except Exception as e:
        log(f"(could not write CSV: {e!r})", 1)

    # ---- targets + capacity ----------------------------------------------
    print("-" * 92)
    log("OUR TARGETS  (capacity at d=2 qubits / d=4 ququarts, ququart = 2 qubits)", 0)
    qir = next((r for r in rows if r["id"] == QIR_ID), None)
    sv1 = next((r for r in rows if r["id"] == SV1_ID), None)
    if qir:
        nq = qir["qubits"] or 0
        log(f"QIR-SV (FREE, validation): {nq} qubits -> d=2 Q<={nq}, d=4 Q<={nq // 2}  "
            f"status={qir['status']}  free={qir['free']}", 1)
    if sv1:
        nq = sv1["qubits"] or 0
        log(f"SV1 (PAID {sv1['perMinute']} cr/min, production): {nq} qubits -> d=2 Q<={nq}, "
            f"d=4 Q<={nq // 2}  status={sv1['status']}", 1)
    log("LOCAL (exact statevector): ~12 qubits -> d=2 Q<=12, d=4 Q<=6  (memory-bound; confirm empirically)", 1)
    xai("Our headline cell d=4 Q=6 (= 12 qubits) and the d=2 Q=12 comparison fit on ALL three tiers, "
        "so we can run the same configs everywhere and compare results directly.")

    # ---- summary: free online simulators ---------------------------------
    print("-" * 92)
    free_sims = [r for r in rows if r["free"] and r["type"] == "SIM" and r["status"] == "ONLINE"]
    log(f"FREE online simulators ({len(free_sims)}):", 0)
    for r in free_sims:
        log(f"{r['id']}  ({r['qubits']} qubits)", 1)
    xai("These cost zero credits -- the QRC grid lives here. SV1 (per-minute) and QPUs are reserved.")

    # ---- optional smoke (free) -------------------------------------------
    if a.smoke and qir:
        print("-" * 92)
        log(f"--smoke: ONE 2-qubit Bell on {QIR_ID} ({a.shots} shots, FREE) ...", 1)
        bell = ('OPENQASM 3.0;\ninclude "stdgates.inc";\n'
                'qubit[2] q;\nbit[2] c;\nh q[0];\ncx q[0], q[1];\nc = measure q;\n')
        try:
            dev = provider.get_device(QIR_ID)
            job = dev.run(bell, shots=a.shots)
            job = job[0] if isinstance(job, (list, tuple)) else job
            res = job.result()
            counts = res.data.get_counts() if hasattr(res, "data") else res.get_counts()
            log(f"RESULT counts = {counts}  (Bell ~50/50 on 00/11)", 2)
        except Exception as e:
            log(f"--smoke failed: {e!r}", 2)

    print("-" * 92)
    log("DISCOVERY COMPLETE. CSV: qbraid_inventory.csv. Next: plan the qBraid QRC run.", 0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
