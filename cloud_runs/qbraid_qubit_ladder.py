#!/usr/bin/env python3
"""
cloud_runs/qbraid_qubit_ladder.py
=================================
QUBIT SCALING on the FREE qBraid qir-sv statevector sim. Runs the locked daily-stream reservoir at
each Q in the ladder, scores the REAL cloud monthly QLIKE, and builds the QLIKE-vs-Q curve -- the
core scaling result: does a bigger reservoir forecast better?

Thin orchestrator: loops Q and calls cloud_qrc.daily_qlike (the machinery behind the Q6 cloud headline
0.1799), which builds the daily-stream features ON the device, scores them through the identical
readout+boost, checkpoints every circuit, and logs to the registry. Free (qir-sv: $0). Resilient:
each rung is recorded to a ledger; --resume skips finished rungs and re-runs only missing circuits.

ANCHORING (single source of truth = config_baseline_db.SCALING_LADDER). If the installed config
predates SCALING_LADDER, this runner falls back to a built-in default (and says so) so it still runs --
but update config to keep one source of truth.

version: 1.1.2
CHANGELOG
  1.1.4  (2026-06-26) Lever C (K=2000 default, <= qir-sv cap, no shard) + Lever B (pass max_inflight
         to daily_qlike async path; new --inflight, default 3). Streams per-circuit results.
  1.1.3  (2026-06-26) Pass faithful=False to daily_qlike (skips the all-months local reference that
         hangs at Q>=12); detect a pre-1.1.21 cloud_qrc and warn instead of hanging silently.
  1.1.2  (2026-06-26) --q now takes a comma-separated list (--q 12,16,20). Tolerate an older config
         that lacks SCALING_LADDER via a built-in fallback (with a clear warning). Preflight checks:
         qir-sv 30-qubit cap, duplicate/sorted sizes, friendly auth-failure message. Better structure.
  1.1.1  (2026-06-26) initial: ladder loop over cloud_qrc.daily_qlike on qir-sv; per-Q ledger; curve.

ONE-LINE RUN (free; submits the ladder in order; rungs land as they finish):
  python cloud_runs/qbraid_qubit_ladder.py
PICK SIZES (comma-separated, no spaces):
  python cloud_runs/qbraid_qubit_ladder.py --q 12,16
RESUME (skip finished rungs, finish partial ones):
  python cloud_runs/qbraid_qubit_ladder.py --resume
FASTER ROUGH PASS (fewer shots):
  python cloud_runs/qbraid_qubit_ladder.py --K 2000
"""
from __future__ import annotations

import sys
import time
import json
import argparse
import inspect
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in ("config", "reservoir", "experiments", "cloud_runs"):
    sys.path.insert(0, str(ROOT / p))
sys.path.insert(0, str(HERE))
import config_baseline_db as CB          # noqa: E402
import cloud_qrc as CQ                   # noqa: E402  (daily_qlike = real cloud QLIKE machinery)

import warnings as _warnings
import logging as _logging
_warnings.filterwarnings("ignore")
for _n in ("qbraid", "qiskit", "botocore", "urllib3"):
    _logging.getLogger(_n).setLevel(_logging.ERROR)

__version__ = "1.1.4"

# --- ladder from config; fall back gracefully if the installed config predates SCALING_LADDER -------
_DEFAULT_LADDER = {
    "device_id": "qbraid:qbraid:sim:qir-sv",   # FREE, 30q statevector
    "sizes":     [12, 16, 20, 24, 28],
    "d":         2,
    "K":         2000,                          # Lever C: <= qir-sv cap -> one job/circuit
    "max_inflight": 3,                          # Lever B: jobs in flight (= free-tier concurrency)
    "anchor":    {"Q": 6, "qlike": 0.1763},
}
SL = getattr(CB, "SCALING_LADDER", None)
_USING_FALLBACK = SL is None
if _USING_FALLBACK:
    SL = _DEFAULT_LADDER

DEVICE   = SL["device_id"]
D        = SL["d"]
G        = CB.G_DEFAULT
TAU      = 0.30
L        = 22
HAR, ESN = 0.3209, 0.3080
QIR_CAP  = 30                                    # qir-sv qubit ceiling
LEDGER   = CB.LOGS_DIR / f"ladder_{CB.device_tag(DEVICE)}.jsonl"


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


def parse_sizes(text: str):
    """'--q 12,16,20' (or '12, 16') -> [12, 16, 20], de-duplicated, ascending."""
    vals = []
    for tok in str(text).replace(" ", "").split(","):
        if tok:
            vals.append(int(tok))
    return sorted(set(vals))


def ledger_load():
    out = {}
    if LEDGER.exists():
        for line in LEDGER.read_text().splitlines():
            try:
                r = json.loads(line); out[int(r["Q"])] = r
            except Exception:
                pass
    return out


def ledger_add(Q, qlike, status):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps({"Q": Q, "qlike": qlike, "status": status, "ts": CB._utcnow()}) + "\n")


def vs_bars(ql):
    vh, ve = (ql - HAR) / HAR * 100, (ql - ESN) / ESN * 100
    where = "beats both HAR+ESN" if ql < ESN else "beats HAR" if ql < HAR else "above the bars"
    return f"vs HAR {vh:+.1f}%   vs ESN {ve:+.1f}%   ({where})"


def main():
    ap = argparse.ArgumentParser(description="qBraid qir-sv qubit-scaling ladder (free)")
    ap.add_argument("--q", type=parse_sizes, default=None,
                    help="comma-separated sizes, e.g. --q 12,16,20 (default: the config ladder)")
    ap.add_argument("--K", type=int, default=SL["K"], help="shots/circuit (2000 = qir-sv cap, no shard)")
    ap.add_argument("--inflight", type=int, default=SL.get("max_inflight", 3),
                    help="Lever B: jobs in flight (= free-tier concurrency; raise only if queue allows)")
    ap.add_argument("--resume", action="store_true", help="skip finished rungs; finish partial ones")
    ap.add_argument("--force", action="store_true", help="re-run rungs even if the ledger has them")
    a = ap.parse_args()

    sizes = a.q if a.q else list(SL["sizes"])
    over_cap = [q for q in sizes if q > QIR_CAP]
    sizes = [q for q in sizes if q <= QIR_CAP]

    t0 = time.time()
    log("=" * 88)
    log(f"QUBIT SCALING LADDER  v{__version__}   device={CB.device_tag(DEVICE)}   K={a.K}")
    log("=" * 88)
    if _USING_FALLBACK:
        log("NOTE: installed config has no SCALING_LADDER -> using built-in default. Update "
            "config_baseline_db.py (>=1.1.12) to keep one source of truth.", 1)
    if over_cap:
        log(f"NOTE: dropping {over_cap} -- above the qir-sv {QIR_CAP}-qubit cap.", 1)
    log(f"  cell d={D} g={G} tau={TAU} L={L}  (locked daily-stream winner, scale Q only)")
    log(f"  ladder Q={sizes}   anchor Q{SL['anchor']['Q']}={SL['anchor']['qlike']}   "
        f"bars: HAR {HAR}  ESN {ESN}  (lower=better)")
    log(f"  Lever C: K={a.K} shots (<= qir-sv 2000 cap -> 1 job/circuit, no shard). "
        f"Lever B: async, {a.inflight} job(s) in flight, streaming results.")
    log(f"  XAI> each rung builds the daily-stream features ON qir-sv and scores the SAME readout that "
        f"gave the Q6 cloud headline. QLIKE-vs-Q is the scaling result. Free; checkpointed per circuit.", 0)
    if not sizes:
        log("No valid sizes to run. Exiting.", 1); return

    done = ledger_load()
    curve = {SL["anchor"]["Q"]: SL["anchor"]["qlike"]}
    for Q in sizes:
        if Q in done and done[Q].get("status") == "ran" and not a.force:
            curve[Q] = done[Q]["qlike"]
            log(f"Q={Q}: already done QLIKE={done[Q]['qlike']:.4f} -- skipping (--force to redo)", 1)
            continue
        log(f"Q={Q}: submitting daily-stream to {CB.device_tag(DEVICE)} (free; checkpointed)...", 1)
        kw = dict(device_id=DEVICE, d=D, Q=Q, g=G, tau=TAU, L=L, K=a.K,
                  full=True, smoke=False, resume=a.resume, script_file=__file__)
        if "max_inflight" in inspect.signature(CQ.daily_qlike).parameters:
            kw["max_inflight"] = a.inflight   # Lever B async path (else falls back to thread pool)
        if "faithful" in inspect.signature(CQ.daily_qlike).parameters:
            kw["faithful"] = False            # scaling: skip the all-months local reference (infeasible at Q>=12)
        else:
            log("  WARN: cloud_qrc.py is pre-1.1.21 (no 'faithful' flag) -> it will compute a local "
                "reference for EVERY month, which hangs at Q>=12. Update cloud_qrc.py to 1.1.21.", 2)
        try:
            res = CQ.daily_qlike(**kw)
        except Exception as e:
            msg = str(e)
            if "authenticate" in msg.lower() or "credential" in msg.lower():
                log("  AUTH error -> run on your machine with qBraid creds active. Stopping.", 2); return
            log(f"  Q={Q} ERROR: {type(e).__name__}: {msg[:140]}", 2)
            ledger_add(Q, None, f"error:{type(e).__name__}"); continue

        ql = res.get("cloud_colDSB") if isinstance(res, dict) else None
        st = res.get("status") if isinstance(res, dict) else "unknown"
        if ql is not None:
            curve[Q] = ql
            ledger_add(Q, ql, "ran")
            log(f"  Q={Q}: QLIKE={ql:.4f}   {vs_bars(ql)}", 2)
        else:
            ledger_add(Q, None, st or "no_metric")
            log(f"  Q={Q}: no QLIKE (status={st}) -- partial/incomplete; --resume to continue", 2)

    log("=" * 88)
    log("QLIKE-vs-Q CURVE (monthly daily-stream, qir-sv):", 0)
    for Q in sorted(curve):
        log(f"   Q={Q:>2}: {curve[Q]:.4f}{'  (anchor)' if Q == SL['anchor']['Q'] else ''}", 1)
    ran = [q for q in sorted(curve) if q != SL["anchor"]["Q"]]
    if len(ran) >= 2:
        trend = "improves with size" if curve[ran[-1]] < curve[ran[0]] else "flattens/worsens with size"
        log(f"  XAI> across the ladder the forecast {trend} -> the scaling story for the paper.", 1)
    log(f"DONE in {time.time()-t0:.1f}s  (free; ledger {LEDGER.name}; per-rung rows in logs_summary.csv)", 0)


if __name__ == "__main__":
    main()
