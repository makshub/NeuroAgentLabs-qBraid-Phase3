#!/usr/bin/env python3
"""
experiments/ibmkingston_freecheck.py  --  IBM Kingston QPU tier (qBraid).
Device: ibm:ibm:qpu:kingston  (156-qubit Heron r2, superconducting, REAL hardware, qiskit format).
DYNAMIC PAID cost (per-second QPU time) + real queue waits. This is the strongest paper tier
(actual quantum hardware), but every submission costs -- keep runs TINY (seed-check = ~4 jobs).
Submits qiskit-circuit objects (not qasm3) since the device declares qiskit format.

RUN (seed discovery -- the intended low-cost use, ~4 jobs):
  python experiments/ibmkingston_freecheck.py --seedcheck

CHANGELOG
  1.1.1  initial thin wrapper over cloud_qrc for ibm:ibm:qpu:kingston (real QPU; qiskit fmt; cost+queue warning).
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloud_qrc

__version__ = "1.1.1"
DEVICE = "ibm:ibm:qpu:kingston"      # real QPU -- DYNAMIC PAID, real queue

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="IBM Kingston QPU seed discovery (REAL hardware, paid)")
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--cells", type=int, default=6, help="Q (total qudits); D = d^Q")
    ap.add_argument("--g", type=float, default=1.5)
    ap.add_argument("--tau", type=float, default=0.35)
    ap.add_argument("--K", type=int, default=600, help="shots")
    ap.add_argument("--seedcheck", action="store_true", help="seed-reproducibility discovery (~4 jobs)")
    ap.add_argument("--timeout", type=int, default=3600, help="per-job wait seconds (QPU queue can be long)")
    ap.add_argument("--yes", action="store_true", help="skip the paid-QPU confirmation prompt")
    a = ap.parse_args()

    print("[!!] ibm:ibm:qpu:kingston is a REAL QPU with DYNAMIC per-second cost and real queue waits.")
    print(f"     This run submits {'~4 jobs (seed-check)' if a.seedcheck else 'jobs'}; each costs QPU time.")
    if not a.yes:
        if input("     proceed on real hardware and spend credits? [y/N] ").strip().lower() not in ("y", "yes"):
            print("     aborted."); sys.exit(0)

    if not a.seedcheck:
        print("     Only --seedcheck is wired for Kingston right now (keeps cost tiny). Add --seedcheck.")
        sys.exit(0)
    sys.exit(cloud_qrc.seed_check(DEVICE, d=a.d, Q=a.cells, g=a.g, tau=a.tau, K=a.K,
                                  fmt="qiskit", timeout=a.timeout))
