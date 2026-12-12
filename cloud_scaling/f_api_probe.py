#!/usr/bin/env python
"""
FULL PATH: C:/Users/milan/code/neuroagent_qrc/cloud_scaling/f_api_probe.py

f_api_probe.py -- submit the REAL reset-free reservoir circuit through the qBraid Quantum Jobs API and
report whether the chosen cloud simulator actually runs it. Each month is one official, traceable job in
the qBraid Console. This is a TEST-FIRST diagnostic: run it on ONE month before any full 220-month ladder,
so we learn empirically whether a given API backend (qir-sv / sv1) can handle our entanglement at Q20/25 --
qBraid's guidance is contradictory (qir-sv is sparse and may die on our all-to-all Trotter circuit), so we
measure instead of assume.

It decodes with the shot-correlator (no exact reference, no (F, 2^Q) matrix), so it is safe at Q20/25 where
the local exact build would need 6.25 GiB. It reuses the hardened cloud_qrc._run_shots (poll-to-terminal,
fail-fast on FAILED, retry the fetch on the COMPLETED-counts-propagation race).

version 1.1.1
changelog:
  1.1.1 (2026-07-03) first cut: N real reset-free circuits via device.run (API) with robust poll; prints
                     payload size + CX count + per-month verdict; final CAN-RUN / CANNOT-RUN summary.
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
import f_cloud_check as FC                        # noqa: E402  (reset_free_qasm)

__version__ = "1.1.2"   # 2026-07-05: submit via shared TC._run_shots (was cloud_qrc._run_shots)
log = TC.log

try:                                                  # self-register on import (inventory never stale)
    CB.register(__file__, __version__, "API-submission diagnostic: can a cloud sim run our real Q20/25?")
except Exception:
    pass


def _cx_count(qasm: str) -> int:
    return sum(1 for ln in qasm.splitlines() if ln.strip().startswith("cx "))


def main():
    ap = argparse.ArgumentParser(description="qBraid API submission diagnostic for the real reservoir circuit")
    ap.add_argument("--device", default="qbraid:qbraid:sim:qir-sv",
                    help="qbraid:qbraid:sim:qir-sv (free) | aws:aws:sim:sv1 (paid) | ionq:ionq:sim:simulator")
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--q", type=int, default=20, help="qubits at d=2 (Q20=20, Q25=25)")
    ap.add_argument("--g", type=float, default=getattr(CB, "G_DEFAULT", 1.5))
    ap.add_argument("--tau", type=float, default=0.30)
    ap.add_argument("--L", type=int, default=22)
    ap.add_argument("--inj-scale", dest="inj_scale", type=float, default=0.44)
    ap.add_argument("--K", type=int, default=256, help="shots (small for a cheap probe)")
    ap.add_argument("--n-months", dest="n_months", type=int, default=1, help="how many real circuits to submit")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    a = ap.parse_args()

    started = time.time(); run_id = CB.new_run_id()
    qubits = CB.qubits_for(a.d, a.q)
    dev_tag = CB.device_tag(a.device)
    log("=" * 92)
    log(f"F API PROBE  v{__version__}   device={dev_tag}  d={a.d} Q={a.q} ({qubits}q)  K={a.K}  n_months={a.n_months}")
    log("=" * 92)
    log("  XAI> submits the REAL reset-free circuit as an official qBraid API job and checks it returns "
        "usable counts. Verdict CAN-RUN means this backend can produce our Q-rung on the cloud queue; "
        "CANNOT-RUN (FAILED/timeout) means it can't at this size -> use the GPU workspace.", 1)

    # data + the real month angles (same as the pipeline)
    try:
        prep = TC.prep_once(a.v3_npz)
    except Exception as e:
        log(f"  prep error: {type(e).__name__}: {str(e)[:160]} -- is data/processed present?", 1); return
    me_all = [int(x) for x in prep["month_end"] if int(x) >= a.L]
    if not me_all:
        log("  no valid months (need month_end >= L).", 1); return
    mes = me_all[-a.n_months:]
    log(f"  prep ready: T={prep['T']} months; probing {len(mes)} real month(s)", 1)

    # load the device (raises clearly if creds/device unavailable)
    try:
        device, cap = TC.load_device(a.device)
    except Exception as e:
        log(f"  device load FAILED: {type(e).__name__}: {str(e)[:160]}", 1)
        log("  (check qBraid credentials / device id; run `qbraid devices` to list.)", 1); return
    log(f"  device loaded: id={getattr(device, 'id', a.device)}  shot_cap={cap}", 1)

    ok, fail = 0, 0
    for i, me in enumerate(mes):
        angles = TC._angles(prep, me, a.L, a.inj_scale)
        qasm = FC.reset_free_qasm(a.d, a.q, a.g, a.tau, angles)
        cx = _cx_count(qasm); payload_mb = len(qasm) / 1e6
        item = f"apiprobe_{dev_tag}_d{a.d}Q{a.q}K{a.K}m{me}"
        log(f"  [month {i + 1}/{len(mes)} me={me}] circuit: {cx} CX gates, payload {payload_mb:.2f} MB "
            f"-> submitting to the API...", 1)
        CB.log_job(str(_HERE), run_id, a.device, item, "submitted", shots=a.K)
        t0 = time.time()
        try:
            counts = TC._run_shots(device, qasm, a.K, cap)     # shared submit + poll + fetch (real reason on fail)
            wall = time.time() - t0
            f = np.asarray(TC.shot_correlators(counts, a.d, a.q, False, False), float)   # native decode
            F_exp = a.q * (a.d - 1) + a.q * (a.q - 1) // 2
            good = np.all(np.isfinite(f)) and f.shape[0] == F_exp and len(counts) > 0
            CB.log_job(str(_HERE), run_id, a.device, item, "returned", wall_s=round(wall, 1), shots=a.K)
            log(f"       COMPLETED in {wall:.1f}s | distinct bitstrings={len(counts)} | "
                f"features F={f.shape[0]} (exp {F_exp}) finite={np.all(np.isfinite(f))} -> "
                f"{'OK' if good else 'DECODE CHECK'}", 1)
            ok += 1 if good else 0
            fail += 0 if good else 1
        except Exception as e:
            wall = time.time() - t0
            CB.log_job(str(_HERE), run_id, a.device, item, "failed", wall_s=round(wall, 1),
                       shots=a.K, error=str(e)[:200])
            log(f"       FAILED after {wall:.1f}s: {type(e).__name__}: {str(e)[:140]}", 1)
            fail += 1

    verdict = "CAN-RUN" if (ok > 0 and fail == 0) else ("PARTIAL" if ok > 0 else "CANNOT-RUN")
    log("=" * 92)
    log(f"  VERDICT [{dev_tag} Q{a.q}] = {verdict}   ({ok} ok / {fail} failed of {len(mes)})", 0)
    if verdict == "CAN-RUN":
        log(f"  -> this API backend runs our real Q{a.q}. Next: the full ladder via "
            f"`f_qir_ladder.py --full-cloud --q {a.q} --device {a.device}`.", 0)
    elif verdict == "CANNOT-RUN":
        log(f"  -> this API backend cannot run our Q{a.q} at this size. Use the GPU workspace "
            "(local:aer:gpu) per how_to_qpu.txt.", 0)
    TC.run_summary(str(_HERE), run_id, a.device, started, num_qubits=qubits, d=a.d, Q=a.q, K=a.K,
                   n_submitted=len(mes), n_returned=ok, status=verdict.lower().replace("-", "_"),
                   notes=f"API probe {len(mes)}mo x {a.K}sh -> {ok} ok / {fail} fail")

    # plain-language XAI companion
    try:
        from xai_report import write_xai
        write_xai(_HERE, {
            "what": "Submits the real reset-free reservoir circuit through the qBraid Quantum Jobs API and "
                    "checks it returns usable counts, to learn if a cloud sim can run our Q20/25.",
            "device": a.device, "Q": a.q, "K": a.K, "n_months": len(mes),
            "verdict": verdict, "ok": ok, "failed": fail,
            "interpretation": "CAN-RUN: run the full ladder on this backend. CANNOT-RUN: the managed sim "
                              "can't handle our entanglement at this size -> GPU workspace (local:aer:gpu).",
        })
    except Exception:
        pass


if __name__ == "__main__":
    main()
