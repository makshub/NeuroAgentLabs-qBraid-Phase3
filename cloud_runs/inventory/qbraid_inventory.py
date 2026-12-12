#!/usr/bin/env python3
"""
cloud_runs/inventory/qbraid_inventory.py
========================================
Keep an up-to-date, DECISION-READY inventory of qBraid-reachable devices for the QRC project.
Two commands:

  refresh   query qBraid live (needs the qBraid SDK + your API key), write the raw inventory CSV,
            then annotate it. Use this to see current status + which devices your credits reach.
  annotate  read an existing raw inventory CSV (the columns qBraid exports) and write an annotated
            CSV + a ranked summary. No SDK needed -- works offline, and is the reliable path if the
            live query's fields differ across SDK versions.

WHY annotate matters: the raw list doesn't tell you what to USE. This adds, per device, the
simulator/QPU backend kind, qubit headroom over the LOCAL density wall (~12 qubits), free-vs-cost,
and a QRC-fit verdict (HEADLINE-SIM / DEMO-QPU / local-equiv / AVOID), so the cloud plan is in the
file, not in your head. The headline use is the d=2-vs-d=4 efficiency study at qubit counts the
local engine cannot reach.

OUTPUTS (written next to this script, in cloud_runs/inventory/):
  qbraid_inventory.csv            raw inventory (refresh only)
  qbraid_inventory_annotated.csv  raw + [backend_kind, qubit_headroom, cost_basis, qrc_fit, note]
  qbraid_inventory_xai.txt        plain-language companion

RUN
  refresh (live):   python cloud_runs/inventory/qbraid_inventory.py refresh
  annotate a file:  python cloud_runs/inventory/qbraid_inventory.py annotate path/to/raw.csv
  self-test:        python cloud_runs/inventory/qbraid_inventory.py --selftest

CHANGELOG
  1.1.1  initial: refresh (qBraid SDK, best-effort) + annotate (offline, tested). QRC-fit verdicts,
         qubit-headroom vs the local ~12q wall, cost basis, ranked summary, _xai companion, selftest.
"""
from __future__ import annotations

__version__ = "1.1.1"

import argparse
import csv
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW_CSV = HERE / "qbraid_inventory.csv"
ANNOT_CSV = HERE / "qbraid_inventory_annotated.csv"
XAI_TXT = HERE / "qbraid_inventory_xai.txt"

LOCAL_WALL = 12                 # density-matrix local engine ceiling (qubits) -- headroom is vs this
RAW_COLS = ["device_id", "name", "type", "num_qubits", "status", "queue_depth", "provider",
            "perTask", "perShot", "perMinute", "free", "target_program_type"]
ANNOT_COLS = RAW_COLS + ["sim_or_qpu", "backend_kind", "qubit_headroom", "cost_basis", "qrc_fit", "note"]


def _ts():
    return time.strftime("%H:%M:%S")

def log(msg="", indent=0):
    print(f"[{_ts()}] {'  ' * indent}{msg}", flush=True)

def xai(msg, indent=1):
    log(f"XAI> {msg}", indent)


# ---------------------------------------------------------------------------
#  ANNOTATION  (the decision logic -- tested, SDK-free)
# ---------------------------------------------------------------------------
def _fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0

def _inum(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return 0

def classify(row):
    """Return (sim_or_qpu, backend_kind, headroom, cost_basis, qrc_fit, note) for one raw row."""
    did = str(row.get("device_id", "")).lower()
    prov = str(row.get("provider", "")).lower()
    typ = str(row.get("type", "")).upper()
    status = str(row.get("status", "")).upper()
    num = _inum(row.get("num_qubits"))
    free = str(row.get("free", "")).strip().lower() in ("true", "1", "yes")
    per_min, per_shot, per_task = _fnum(row.get("perMinute")), _fnum(row.get("perShot")), _fnum(row.get("perTask"))
    online = status == "ONLINE"

    # backend kind
    if typ == "SIM":
        sim_or_qpu = "SIM"
        if "dm" in did.split(":")[-1]:
            kind = "density"
        elif "tn" in did.split(":")[-1]:
            kind = "tensor-net"
        elif "quantinuum" in did or "emu" in did:
            kind = "emulator"
        else:
            kind = "statevector"                       # qir-sv, sv1, ionq sim, rigetti qvm
    else:
        sim_or_qpu = "QPU"
        if prov in ("ionq", "aqt", "quantinuum"):
            kind = "trapped-ion"
        elif prov in ("iqm", "rigetti"):
            kind = "superconducting"
        elif prov in ("quera", "pasqal"):
            kind = "neutral-atom"
        else:
            kind = "qpu"

    headroom = num - LOCAL_WALL

    if free:
        cost = "free"
    elif per_min > 0:
        cost = f"${per_min:g}/min"
    elif per_shot > 0:
        cost = f"${per_shot:g}/shot"
    elif per_task > 0:
        cost = f"${per_task:g}/task"
    else:
        cost = "unknown"

    # QRC-fit verdict + note -------------------------------------------------
    note = ""
    if status in ("OFFLINE", "UNAVAILABLE"):
        fit = f"OFFLINE ({status})"
        note = "not reachable now; re-check on refresh"
    elif kind == "neutral-atom":
        fit = "AVOID"
        note = "analog/neutral-atom -> paradigm mismatch with the gate-model reservoir"
    elif per_min > 1000:
        fit = "AVOID"
        note = f"prohibitively expensive ({cost})"
    elif sim_or_qpu == "SIM":
        if kind in ("statevector", "tensor-net") and num > LOCAL_WALL:
            fit = "HEADLINE-SIM" + (" (free)" if free else "")
            note = (f"exact {kind} to {num}q (+{headroom} over local) -> runs d=2/d=4 past the local wall"
                    + ("; zero credit cost" if free else f"; {cost}"))
            if kind == "tensor-net":
                note += "; CAUTION: reservoir is entangled, TN may be slow"
        elif kind == "density":
            fit = "local-equiv"
            note = f"same paradigm as local, only +{headroom}q headroom"
        elif kind == "emulator":
            fit = "emulator"
            note = "vendor emulator; verify noise model before trusting numbers"
        else:
            fit = "SIM"
    else:                                              # QPU
        if per_shot and per_shot < 1.0:
            fit = "DEMO-QPU"
            note = f"cheap shots ({cost}) -> good for a small real-hardware demonstration"
        elif per_shot and per_shot >= 1.0:
            fit = "DEMO-QPU (pricey)"
            note = f"real QPU but {cost}; reserve for ONE small faithful demo"
        else:
            fit = "QPU"
            note = "real hardware; check cost before use"
    return sim_or_qpu, kind, headroom, cost, fit, note


def annotate_rows(rows):
    out = []
    for r in rows:
        s, k, h, c, fit, note = classify(r)
        rr = dict(r)
        rr.update({"sim_or_qpu": s, "backend_kind": k, "qubit_headroom": h,
                   "cost_basis": c, "qrc_fit": fit, "note": note})
        out.append(rr)
    return out


def _read_raw(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))

def _write_annot(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=ANNOT_COLS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in ANNOT_COLS})
    import os
    os.replace(tmp, path)


def summarize(rows):
    """Print the ranked decision summary: headline sims, demo QPUs, what to avoid."""
    head = [r for r in rows if r["qrc_fit"].startswith("HEADLINE-SIM")]
    demo = [r for r in rows if r["qrc_fit"].startswith("DEMO-QPU")]
    avoid = [r for r in rows if r["qrc_fit"].startswith("AVOID")]
    off = [r for r in rows if r["qrc_fit"].startswith("OFFLINE")]

    head.sort(key=lambda r: (r["cost_basis"] != "free", -_inum(r["num_qubits"])))
    demo.sort(key=lambda r: _fnum(r.get("perShot")))

    log("-" * 78)
    log(f"SUMMARY  (local density wall = {LOCAL_WALL} qubits; headroom is vs this):")
    log(f"  HEADLINE SIMS (exact, above the local wall -> the d=2-vs-d=4 scaling study):", 1)
    for r in head:
        log(f"    {r['device_id']:<34} {_inum(r['num_qubits']):>3}q  {r['backend_kind']:<12} "
            f"{r['cost_basis']:<10} (+{r['qubit_headroom']} over local)", 1)
    if not head:
        log("    (none online)", 1)
    log(f"  DEMO QPUS (real hardware for the 'ran on a QPU' story, cheapest first):", 1)
    for r in demo:
        log(f"    {r['device_id']:<34} {_inum(r['num_qubits']):>3}q  {r['backend_kind']:<14} "
            f"{r['cost_basis']}", 1)
    if not head and not demo:
        log("    (none online)", 1)
    log(f"  AVOID: {', '.join(r['device_id'] for r in avoid) or '(none)'}", 1)
    log(f"  OFFLINE now: {', '.join(r['device_id'] for r in off) or '(none)'}", 1)
    log("-" * 78)
    return {"headline": head, "demo": demo, "avoid": avoid, "offline": off}


def _write_xai(rows, ranked, source):
    free_head = [r for r in ranked["headline"] if r["cost_basis"] == "free"]
    lines = [
        "=" * 92,
        "EXPLAINABLE-AI REPORT  --  qbraid_inventory.py (decision-ready cloud device inventory)",
        f"run at : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"source : {source}",
        "=" * 92, "",
        "0. WHAT THIS IS",
        "   An annotated list of qBraid-reachable devices, scored for the QRC project. Each device",
        f"   gets a backend kind, qubit headroom over the local ~{LOCAL_WALL}q wall, cost basis, and a",
        "   QRC-fit verdict, so the cloud plan is in the file.", "",
        "1. COUNTS",
        f"   devices total     : {len(rows)}",
        f"   HEADLINE sims     : {len(ranked['headline'])}  (free: {len(free_head)})",
        f"   DEMO QPUs         : {len(ranked['demo'])}",
        f"   AVOID             : {len(ranked['avoid'])}",
        f"   OFFLINE now       : {len(ranked['offline'])}", "",
        "2. HOW TO READ qrc_fit",
        "   HEADLINE-SIM : exact simulator above the local wall -> run the d=2-vs-d=4 efficiency",
        "                  study at qubit counts local cannot reach. '(free)' = zero credit cost.",
        "   DEMO-QPU     : real hardware cheap enough for one small faithful demonstration.",
        "   local-equiv  : density sim, same paradigm as local, little headroom.",
        "   AVOID        : analog (paradigm mismatch) or prohibitively expensive.", "",
        "3. RECOMMENDED USE OF CREDITS",
        "   Spend nothing on the free HEADLINE sims (run the scaling study there first). Use a few",
        "   credits only for (a) a higher-qubit statevector sim if you exceed the free ceiling, and",
        "   (b) ONE cheap DEMO-QPU run. Do NOT run QRC on cloud until the readout is fixed -- a broken",
        "   readout returns persistence-level QLIKE on every device, wasting credits.", "",
        "4. CAVEAT",
        "   `refresh` reads live qBraid metadata; pricing/fields can vary by SDK version. If a column",
        "   looks off, re-run `annotate` on your own raw export -- the annotation logic is the same.",
    ]
    XAI_TXT.write_text("\n".join(lines), encoding="utf-8")
    log(f"wrote {XAI_TXT}", 1)


# ---------------------------------------------------------------------------
#  REFRESH  (live qBraid query -- best-effort; annotate is the reliable path)
# ---------------------------------------------------------------------------
def cmd_refresh():
    log("=" * 78); log(f"qBraid INVENTORY REFRESH  v{__version__}"); log("=" * 78)
    try:
        from qbraid.runtime import QbraidProvider
    except Exception as e:
        log(f"[ERROR] qBraid SDK not importable ({e}).", 1)
        log("Install/auth it, or export your raw inventory and use:", 1)
        log("  python cloud_runs/inventory/qbraid_inventory.py annotate <raw.csv>", 1)
        return 1
    try:
        prov = QbraidProvider()
        devices = prov.get_devices()
    except Exception as e:
        log(f"[ERROR] could not list devices ({e}). Check QBRAID_API_KEY / credits.", 1)
        return 1

    rows = []
    for d in devices:
        try:
            p = getattr(d, "profile", {}) or {}
            pr = getattr(d, "pricing", None) or p.get("pricing", {}) or {}
            def g(*keys, src=p, default=""):
                for k in keys:
                    v = src.get(k) if hasattr(src, "get") else getattr(src, k, None)
                    if v not in (None, ""):
                        return v
                return default
            rows.append({
                "device_id": getattr(d, "id", g("device_id", "id")),
                "name": g("device_name", "name"),
                "type": g("device_type", "type"),
                "num_qubits": g("num_qubits", "qubits"),
                "status": str(d.status()) if hasattr(d, "status") else g("status"),
                "queue_depth": (d.queue_depth() if hasattr(d, "queue_depth") else g("queue_depth")),
                "provider": g("provider_name", "provider"),
                "perTask": g("perTask", src=pr), "perShot": g("perShot", src=pr),
                "perMinute": g("perMinute", src=pr), "free": g("free", "is_free"),
                "target_program_type": g("program_spec", "target_program_type"),
            })
        except Exception as e:
            log(f"[warn] skipped a device ({e})", 1)
    if not rows:
        log("[ERROR] no devices returned.", 1); return 1

    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(RAW_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=RAW_COLS, extrasaction="ignore")
        w.writeheader(); [w.writerow({c: r.get(c, "") for c in RAW_COLS}) for r in rows]
    log(f"wrote raw inventory ({len(rows)} devices): {RAW_CSV}", 1)
    return _finish_annotate(rows, source=f"live qBraid query ({len(rows)} devices)")


def cmd_annotate(raw_path):
    log("=" * 78); log(f"qBraid INVENTORY ANNOTATE  v{__version__}   source={raw_path}"); log("=" * 78)
    rows = _read_raw(raw_path)
    log(f"read {len(rows)} devices from {raw_path}", 1)
    return _finish_annotate(rows, source=str(raw_path))


def _finish_annotate(rows, source):
    annot = annotate_rows(rows)
    _write_annot(annot, ANNOT_CSV)
    log(f"wrote annotated inventory: {ANNOT_CSV}", 1)
    ranked = summarize(annot)
    _write_xai(annot, ranked, source)
    log("=" * 78)
    log("OUTPUTS WRITTEN -- verify each exists:")
    for p in ([RAW_CSV] if RAW_CSV.exists() and source.startswith("live") else []) + [ANNOT_CSV, XAI_TXT]:
        log(f"  {p}", 1)
    log("=" * 78)
    return 0


# ---------------------------------------------------------------------------
#  SELFTEST  (annotation logic on a synthetic inventory)
# ---------------------------------------------------------------------------
def _selftest():
    sample = [
        {"device_id": "qbraid:qbraid:sim:qir-sv", "name": "QIR", "type": "SIM", "num_qubits": "30",
         "status": "ONLINE", "provider": "qbraid", "perMinute": "0", "perShot": "0", "perTask": "0", "free": "True"},
        {"device_id": "aws:aws:sim:sv1", "name": "SV1", "type": "SIM", "num_qubits": "34",
         "status": "ONLINE", "provider": "aws", "perMinute": "7.5", "perShot": "0", "perTask": "0", "free": "False"},
        {"device_id": "aws:aws:sim:dm1", "name": "DM1", "type": "SIM", "num_qubits": "17",
         "status": "ONLINE", "provider": "aws", "perMinute": "7.5", "perShot": "0", "perTask": "0", "free": "False"},
        {"device_id": "aws:iqm:qpu:garnet", "name": "Garnet", "type": "QPU", "num_qubits": "20",
         "status": "ONLINE", "provider": "iqm", "perMinute": "0", "perShot": "0.145", "perTask": "30", "free": "False"},
        {"device_id": "rigetti:rigetti:qpu:cepheus", "name": "Cepheus", "type": "QPU", "num_qubits": "107",
         "status": "ONLINE", "provider": "rigetti", "perMinute": "12000", "perShot": "0", "perTask": "0", "free": "False"},
        {"device_id": "aws:quera:qpu:aquila", "name": "Aquila", "type": "QPU", "num_qubits": "256",
         "status": "ONLINE", "provider": "quera", "perMinute": "0", "perShot": "1.0", "perTask": "30", "free": "False"},
        {"device_id": "azure:quantinuum:sim:h2-1e", "name": "H2", "type": "SIM", "num_qubits": "56",
         "status": "OFFLINE", "provider": "quantinuum", "perMinute": "0", "perShot": "0", "perTask": "0", "free": "True"},
    ]
    a = {r["device_id"]: dict(zip(("s", "k", "h", "c", "fit", "note"), classify(r))) for r in sample}
    ok = True
    def ck(c, m):
        nonlocal ok; ok = ok and bool(c); print(f"  [{'PASS' if c else 'FAIL'}] {m}")
    ck(a["qbraid:qbraid:sim:qir-sv"]["fit"] == "HEADLINE-SIM (free)", "free 30q statevector -> HEADLINE-SIM (free)")
    ck(a["aws:aws:sim:sv1"]["fit"] == "HEADLINE-SIM", "paid 34q statevector -> HEADLINE-SIM")
    ck(a["aws:aws:sim:dm1"]["fit"] == "local-equiv", "17q density -> local-equiv")
    ck(a["aws:iqm:qpu:garnet"]["fit"] == "DEMO-QPU", "cheap-shot QPU -> DEMO-QPU")
    ck(a["rigetti:rigetti:qpu:cepheus"]["fit"] == "AVOID", "$12000/min -> AVOID")
    ck(a["aws:quera:qpu:aquila"]["fit"] == "AVOID", "neutral-atom analog -> AVOID")
    ck(a["azure:quantinuum:sim:h2-1e"]["fit"].startswith("OFFLINE"), "offline device -> OFFLINE")
    ck(a["qbraid:qbraid:sim:qir-sv"]["h"] == 18, "headroom = num_qubits - 12")
    print("=" * 60); print("  SELFTEST:", "ALL PASS" if ok else "FAILURES")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description="qBraid device inventory: refresh (live) + annotate (decisions).")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("refresh", help="query qBraid live, write raw + annotated CSV")
    an = sub.add_parser("annotate", help="annotate an existing raw inventory CSV")
    an.add_argument("raw", help="path to a raw inventory CSV")
    ap.add_argument("--selftest", action="store_true", help="annotation-logic self-test")
    args = ap.parse_args()
    if args.selftest:
        return _selftest()
    if args.cmd == "refresh":
        return cmd_refresh()
    if args.cmd == "annotate":
        return cmd_annotate(args.raw)
    ap.print_help(); return 0


if __name__ == "__main__":
    sys.exit(main())
