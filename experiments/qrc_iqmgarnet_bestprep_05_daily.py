#!/usr/bin/env python3
"""
experiments/qrc_iqmgarnet_bestprep_05_daily.py -- DAILY-STREAM faithfulness check on aws:iqm:qpu:garnet.
Device: aws:iqm:qpu:garnet (PAID QPU, 20q, dynamic-circuit reset). The reset-FIDELITY demo on real hardware (~$59 for n=1 task x 200 shots: $30 task + $29 shots). PROJECT-ONLY unless --confirm-spend; prints/records cost.

Reuses cloud_qrc.daily_free_check: builds the SAME trailing-L-day reservoir as qrc_bestprep_05_daily
(the cell that scored ColDSB=0.1758), runs it on this device, and compares the month-end features to
the LOCAL engine -- confirming the daily-stream result reproduces FAITHFULLY here. Writes a row to
cloud_runs/cloud_runs_log.csv. Defaults match the winning local cell (d=2 Q=6 g=1.5 tau=0.3 L=22).

RUN:
  python experiments/qrc_iqmgarnet_bestprep_05_daily.py --d 2 --cells 6 --g 1.5 --tau 0.3 --L 22 --K 200 --n 1 --confirm-spend

CHANGELOG
  1.1.2  default --n 1 (ONE task = $30; each AWS QPU task is billed per circuit) + cost print.
  1.1.1  initial thin wrapper over cloud_qrc.daily_free_check for aws:iqm:qpu:garnet.
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloud_qrc

__version__ = "1.1.2"
DEVICE = "aws:iqm:qpu:garnet"
PAID = True

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Daily-stream faithfulness check on aws:iqm:qpu:garnet")
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--cells", type=int, default=6, help="Q (total qudits); D=d^Q")
    ap.add_argument("--g", type=float, default=1.5)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--L", type=int, default=22, help="trailing daily-window length (steps)")
    ap.add_argument("--K", type=int, default=200, help="shots (== trajectories)")
    ap.add_argument("--n", type=int, default=1, help="forecasts = TASKS; each AWS QPU task is $30 -- keep at 1")
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    ap.add_argument("--confirm-spend", dest="confirm_spend", action="store_true",
                    help="REQUIRED on a paid device to actually submit")
    a = ap.parse_args()
    # COST: AWS QPUs bill ONE TASK PER CIRCUIT. n forecasts = n tasks = n x $30 fixed,
    # plus n x K shots x $0.145 marginal. Keep --n 1 for a single $30 task + iterations.
    if a.confirm_spend:
        print(f"[cost] {a.n} task(s) x $30 = ${a.n*30} fixed + {a.n*a.K} shots x $0.145 = "
              f"${a.n*a.K*0.145:.2f} -> ~${a.n*30 + a.n*a.K*0.145:.2f} total")
    # AWS QPUs bill ONE TASK PER CIRCUIT ($30 each on Garnet) + per-shot. Keep n small (default 1 task).
    est = a.n * 30 + a.n * a.K * 0.145
    print(f"[cost] Garnet: {a.n} task(s) x $30 + {a.n*a.K} shots x $0.145 = ~${est:.2f} (each task is $30; iterations/shots add on top).")

    cloud_qrc.daily_free_check(DEVICE, d=a.d, Q=a.cells, g=a.g, tau=a.tau, L=a.L, K=a.K,
                              n_forecasts=a.n, v3_npz=a.v3_npz, paid=PAID, confirm_spend=a.confirm_spend)
