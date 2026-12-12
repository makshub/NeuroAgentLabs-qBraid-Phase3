#!/usr/bin/env python3
"""
lock_n15.py -- lock the ESP-valid operating point for the 15-qubit demonstration.
Probes only the PROMISING (g, tau) points (from the N=12 result g=2.0 and g=1.4/tau=0.45)
at N=15 with the B2 statevector engine, saving each result incrementally so a
disconnect cannot lose progress (re-run to resume).

Run on the 8-vCPU box:  python lock_n15.py        (~3-5 min, resumable)
Writes lock_n15_xai.txt
"""
import sys, json, time
from pathlib import Path
import numpy as np
_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT)); sys.path.insert(0, str(_ROOT / "config"))
from reservoir.sv_engine import SVEngineB2, SVParams
try:
    from xai_report import write_xai
except Exception:
    write_xai = None

N, NI, NM = 15, 5, 10
POINTS = [(2.0, 0.25), (1.4, 0.45), (1.7, 0.35)]   # promising from the N=12 probe
KESP, DRIVE = 150, 120
SAVE = "lock_n15_results.json"


def main():
    done = {}
    if Path(SAVE).exists():
        done = {tuple(r["gt"]): r["md"] for r in json.loads(Path(SAVE).read_text())}
        print(f"resuming; {len(done)} point(s) already done")
    rows = []
    print("=" * 56); print(f"N=15 ESP lock (input={NI}, memory={NM}), Kesp={KESP}")
    print(f"  {'g':>4} {'tau':>5} {'ESPmaxdiff':>11}  valid?")
    for g, tau in POINTS:
        if (g, tau) in done:
            md = done[(g, tau)]
        else:
            t0 = time.time()
            eng = SVEngineB2(SVParams(NI, NM, J=1.0, h=g, tau=tau, trotter_steps=2,
                                      washout=40, K=KESP))
            md = eng.esp_maxdiff(drive_len=DRIVE, Kesp=KESP)
            done[(g, tau)] = md
            Path(SAVE).write_text(json.dumps([{"gt": list(k), "md": v} for k, v in done.items()]))
            print(f"  {g:>4.1f} {tau:>5.2f} {md:>11.3f}  {'VALID' if md<0.10 else 'invalid'}"
                  f"   ({time.time()-t0:.0f}s)")
            rows.append((g, tau, md)); continue
        print(f"  {g:>4.1f} {tau:>5.2f} {md:>11.3f}  {'VALID' if md<0.10 else 'invalid'}  (cached)")
        rows.append((g, tau, md))

    valids = [(g, t, m) for g, t, m in rows if m < 0.10]
    best = min(rows, key=lambda r: r[2])
    if valids:
        sowhat = (f"15-qubit operating point LOCKED: g={best[0]}, tau={best[1]} gives ESP "
                  f"max-diff {best[2]:.3f} (<0.10) at N=15 (input={NI}, memory={NM}). The reservoir "
                  f"has valid fading memory at the brief's largest required size, on CPU via B2.")
    else:
        sowhat = (f"No ESP-valid point at N=15 in the probed set (best {best[2]:.3f} at "
                  f"g={best[0]},tau={best[1]}); raise g toward 2.5 or lower memory qubits.")
    print(f"\n[lock_n15] SO WHAT: {sowhat}")

    if write_xai is not None:
        write_xai(
            script_file=str(Path(__file__)),
            title="15-qubit ESP operating-point lock (B2 statevector)",
            headline=sowhat,
            practical_use=("The brief requires demonstrating across qubit counts 5/10/15. The density "
                           "engine cannot reach 15; this locks an ESP-valid B2 statevector reservoir "
                           "at N=15 so the 15-qubit demonstration uses physics with real fading memory."),
            quantum_advantage={"claim": "valid echo-state property at N=15 on CPU.",
                               "evidence": f"best ESP max-diff {best[2]:.3f} at g={best[0]}, tau={best[1]}.",
                               "verdict": "locked" if valids else "needs stronger field / fewer memory qubits"},
            purpose="Find an ESP-valid (g, tau) for the 15-qubit reservoir.",
            inputs={"N": N, "input qubits": NI, "memory qubits": NM, "Kesp": KESP, "drive_len": DRIVE,
                    "points": POINTS},
            method=["For each promising (g, tau): B2-averaged features from |0..0> vs |1..1> under the "
                    "same drive; max post-washout divergence (<0.10 = valid). Saved incrementally."],
            outputs={SAVE: "per-point ESP results (resume)", "lock_n15_xai.txt": "this file"},
            results_table="  g    tau   ESPmaxdiff  valid\n" +
                          "\n".join(f"  {g:<4.1f} {t:<5.2f} {m:<11.3f} {'VALID' if m<0.10 else 'no'}"
                                    for g, t, m in rows),
            interpretation=[sowhat,
                            "ESP weakens with qubit count, so N=15 needs a stronger field (higher g) "
                            "or longer step (higher tau) than the small-N reservoirs."],
            caveats=["B2 features carry 1/sqrt(K) noise; the ESP probe uses Kesp trajectories.",
                     "input/memory split chosen for the demo; T1 science stays on the density engine."])
        print("[lock_n15] wrote lock_n15_xai.txt")


if __name__ == "__main__":
    main()
