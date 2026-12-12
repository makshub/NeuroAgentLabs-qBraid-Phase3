#!/usr/bin/env python3
"""
cloud_runs/ladder_run.py  (File 2)
==================================
ONE rung of the qubit-scaling ladder, run by hand, smallest first. Two modes on one file:

  --probe   : TIME the first --n-probe daily-stream forecasts and PROJECT the full run. No scoring,
              no registry write. Writes one row to logs/ladder_probe.csv (via CB.log_probe_row) so a
              both-sims comparison is saved, not just printed. Use this to pick the sim per (d, Q).

  (default) : RUN the full rung end-to-end -- real cloud daily-stream QLIKE over all ~775 months,
              checkpointed + resumable -- then append one row to the registry logs/scaling_ladder.csv
              (via CB.log_ladder_row) and print the ladder so far.

Both modes are thin wrappers over cloud_qrc.daily_qlike (the machinery behind the Q6 headline), so the
circuits, async submission (Lever B), and shot handling (Lever C) are identical to everything else.

DATA: data/processed/sp500_clean_v3.npz (prepped daily S&P). LOCKED CELL: g=1.5, tau=0.3, L=22; we
scale (d, Q) only. d = qudit dimension, Q = #qudits, qubits = Q*ceil(log2(d)) (d2Q6=6, d4Q3=6).

version: 1.1.1
CHANGELOG
  1.1.1  (2026-06-26) initial: --probe (time+project, writes ladder_probe.csv) and run (full QLIKE,
         writes scaling_ladder.csv). One rung per invocation; --resume/--force; prints the ladder.

ONE-LINE RUNS (one rung at a time, smallest first):
  probe both sims at d2 Q6, then compare logs/ladder_probe.csv and pick:
    python cloud_runs/ladder_run.py --device ionq:ionq:sim:simulator --d 2 --q 6 --probe
    python cloud_runs/ladder_run.py --device qbraid:qbraid:sim:qir-sv --d 2 --q 6 --probe
  run the chosen rung for real (resumable):
    python cloud_runs/ladder_run.py --device ionq:ionq:sim:simulator --d 2 --q 6 --resume
  next rung only after this one is sane:
    python cloud_runs/ladder_run.py --device ionq:ionq:sim:simulator --d 2 --q 8 --resume
  richer-encoding track (d4 Q3 = 6 qubits):
    python cloud_runs/ladder_run.py --device ionq:ionq:sim:simulator --d 4 --q 3 --probe
"""
from __future__ import annotations

import sys
import time
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in ("config", "reservoir", "experiments", "cloud_runs"):
    sys.path.insert(0, str(ROOT / p))
sys.path.insert(0, str(HERE))
import config_baseline_db as CB          # noqa: E402
import cloud_qrc as CQ                   # noqa: E402

import warnings as _warnings
import logging as _logging
_warnings.filterwarnings("ignore")
for _n in ("qbraid", "qiskit", "botocore", "urllib3"):
    _logging.getLogger(_n).setLevel(_logging.ERROR)

__version__ = "1.1.1"

SL       = getattr(CB, "SCALING_LADDER", {"K": 2000, "max_inflight": 3})
IONQ_SIM = "ionq:ionq:sim:simulator"
HAR, ESN = CB.DEFAULT_WALL["HAR-RV"][0], CB.DEFAULT_WALL["ESN"][0]


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="one qubit-ladder rung: --probe (time) or run (score)")
    ap.add_argument("--device", default=IONQ_SIM, help="device id (default ionq:ionq:sim:simulator)")
    ap.add_argument("--d", type=int, default=2, help="qudit dimension (2 -> 1 qubit/qudit, 4 -> 2)")
    ap.add_argument("--q", type=int, required=True, help="number of qudits (one rung; smallest first)")
    ap.add_argument("--K", type=int, default=SL.get("K", 2000), help="shots/circuit (<=2000 = no shard)")
    ap.add_argument("--inflight", type=int, default=SL.get("max_inflight", 3),
                    help="Lever B: jobs in flight (= free-tier concurrency)")
    ap.add_argument("--probe", action="store_true", help="time+project only (writes ladder_probe.csv)")
    ap.add_argument("--n-probe", dest="n_probe", type=int, default=6, help="forecasts to time in --probe")
    ap.add_argument("--resume", action="store_true", help="reuse checkpoints; run only missing months")
    ap.add_argument("--force", action="store_true", help="re-run / overwrite the registry row")
    a = ap.parse_args()

    qubits = CB.qubits_for(a.d, a.q)
    mode = "PROBE (time+project)" if a.probe else "RUN (full QLIKE)"
    log("=" * 86)
    log(f"LADDER RUN  v{__version__}   {mode}   device={CB.device_tag(a.device)}")
    log("=" * 86)
    log(f"  d={a.d} Q={a.q} -> {qubits} qubits | g=1.5 tau=0.3 L=22 | K={a.K} inflight={a.inflight}")
    log(f"  bars: HAR {HAR}  ESN {ESN}  (lower=better)")

    common = dict(device_id=a.device, d=a.d, Q=a.q, g=CB.G_DEFAULT, tau=0.30, L=22, K=a.K,
                  max_inflight=a.inflight, script_file=__file__)
    t0 = time.time()
    try:
        if a.probe:
            res = CQ.daily_qlike(full=True, smoke=False, probe_n=a.n_probe, **common)
        else:
            res = CQ.daily_qlike(full=True, smoke=False, resume=a.resume, **common)
    except Exception as e:
        msg = str(e)
        if "authenticate" in msg.lower() or "credential" in msg.lower():
            log("  AUTH error -> run on your machine with qBraid creds. Stopping.", 1); return
        log(f"  ERROR: {type(e).__name__}: {msg[:160]}", 1); return

    if not isinstance(res, dict):
        log("  no result returned.", 1); return

    # ---- PROBE: record the timing projection ----
    if a.probe:
        if res.get("probe"):
            row = CB.log_probe_row(a.device, a.d, a.q, a.n_probe, a.K, a.inflight,
                                   res["per_forecast_s"], res["proj_full_min"])
            log("-" * 86)
            log(f"  PROBE saved -> logs/ladder_probe.csv", 0)
            log(f"  d{a.d} Q{a.q} ({qubits}q) on {CB.device_tag(a.device)}: "
                f"{row['s_per_forecast']}s/forecast -> full ~{row['proj_full_min']:.0f} min "
                f"({row['proj_full_h']:.1f} h)", 1)
            others = [r for r in CB.read_probe() if str(r["d"]) == str(a.d) and str(r["Q"]) == str(a.q)]
            if len(others) > 1:
                log("  same (d,Q) measured on:", 1)
                for r in others:
                    log(f"    {r['device']:>10}: {r['s_per_forecast']:>7}s/forecast  "
                        f"-> {float(r['proj_full_h']):>5.1f} h", 2)
        else:
            log(f"  probe did not return timing (status={res.get('status')}).", 1)
        log(f"DONE in {time.time()-t0:.0f}s (probe; nothing scored).", 0)
        return

    # ---- RUN: record the QLIKE into the registry ----
    wall = time.time() - t0
    ql = res.get("cloud_colDSB")
    status = res.get("status", "ran")
    nm = res.get("n_months", "")
    tag = f"{CB.device_tag(a.device)}_d{a.d}Q{a.q}L22_K{a.K}"
    if ql is None:
        log(f"  no QLIKE (status={status}); not writing a registry row. "
            f"{'Use --resume to finish missing months.' if status=='partial_incomplete' else ''}", 1)
        log(f"DONE in {wall:.0f}s.", 0); return

    CB.log_ladder_row(a.device, a.d, a.q, a.K, n_months=nm, qlike=ql, wall_s=wall,
                      status=("ran" if status == "ran" else status), tag=tag,
                      inflight=a.inflight, force=a.force)
    vh, ve = (ql - HAR) / HAR * 100, (ql - ESN) / ESN * 100
    where = "beats both HAR+ESN" if ql < ESN else "beats HAR" if ql < HAR else "ABOVE the bars"
    log("-" * 86)
    log(f"  QLIKE = {ql:.4f}   vs HAR {vh:+.1f}%   vs ESN {ve:+.1f}%   ({where})", 0)
    log(f"  recorded -> logs/scaling_ladder.csv   (wall {wall/60:.1f} min, {nm} months)", 1)
    # print the ladder so far
    rows = [r for r in CB.read_ladder() if r.get("qlike") not in ("", "None", None)]
    if rows:
        log("  LADDER so far:", 1)
        log(f"    {'device':>10} {'d':>2} {'Q':>3} {'qubits':>6} {'QLIKE':>7} {'vsHAR%':>7}", 2)
        for r in rows:
            log(f"    {r['device']:>10} {r['d']:>2} {r['Q']:>3} {r['qubits']:>6} "
                f"{float(r['qlike']):>7.4f} {r['vs_HAR_pct']:>7}", 2)
    log(f"DONE in {wall:.0f}s.", 0)


if __name__ == "__main__":
    main()
