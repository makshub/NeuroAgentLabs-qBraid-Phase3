#!/usr/bin/env python3
"""
experiments/qrc_awssv1_bestprep_05_daily.py -- DAILY-STREAM faithfulness check on aws:aws:sim:sv1.
Device: aws:aws:sim:sv1 (PAID per-minute, 34q). EXPECTED to REJECT our mid-circuit reset (dense statevector; dynamic circuits unsupported on on-demand sims) -- this run documents that. PROJECT-ONLY unless --confirm-spend.

Reuses cloud_qrc.daily_free_check: builds the SAME trailing-L-day reservoir as qrc_bestprep_05_daily
(the cell that scored ColDSB=0.1758), runs it on this device, and compares the month-end features to
the LOCAL engine -- confirming the daily-stream result reproduces FAITHFULLY here. Writes a row to
cloud_runs/cloud_runs_log.csv. Defaults match the winning local cell (d=2 Q=6 g=1.5 tau=0.3 L=22).

RUN:
  python experiments/qrc_awssv1_bestprep_05_daily.py --d 2 --cells 6 --g 1.5 --tau 0.3 --L 22 --K 600 --n 6 --confirm-spend

CHANGELOG
  1.1.1  initial thin wrapper over cloud_qrc.daily_free_check for aws:aws:sim:sv1.
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloud_qrc

__version__ = "1.1.1"
DEVICE = "aws:aws:sim:sv1"
PAID = True

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Daily-stream faithfulness check on aws:aws:sim:sv1")
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--cells", type=int, default=6, help="Q (total qudits); D=d^Q")
    ap.add_argument("--g", type=float, default=1.5)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--L", type=int, default=22, help="trailing daily-window length (steps)")
    ap.add_argument("--K", type=int, default=600, help="shots (== trajectories)")
    ap.add_argument("--n", type=int, default=6, help="forecasts to check")
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    ap.add_argument("--confirm-spend", dest="confirm_spend", action="store_true",
                    help="REQUIRED on a paid device to actually submit")
    a = ap.parse_args()

    cloud_qrc.daily_free_check(DEVICE, d=a.d, Q=a.cells, g=a.g, tau=a.tau, L=a.L, K=a.K,
                              n_forecasts=a.n, v3_npz=a.v3_npz, paid=PAID, confirm_spend=a.confirm_spend)
