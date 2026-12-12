#!/usr/bin/env python3
"""
experiments/qrc_qbraidqir_bestprep_05_daily.py -- DAILY-STREAM faithfulness check on qbraid:qbraid:sim:qir-sv.
Device: qbraid:qbraid:sim:qir-sv (FREE, 30q, reset-capable). The cloud workhorse (~140s/circuit at L=22). Spends NO credits.

Reuses cloud_qrc.daily_free_check: builds the SAME trailing-L-day reservoir as qrc_bestprep_05_daily
(the cell that scored ColDSB=0.1758), runs it on this device, and compares the month-end features to
the LOCAL engine -- confirming the daily-stream result reproduces FAITHFULLY here. Writes a row to
cloud_runs/cloud_runs_log.csv. Defaults match the winning local cell (d=2 Q=6 g=1.5 tau=0.3 L=22).

RUN:
  python experiments/qrc_qbraidqir_bestprep_05_daily.py --d 2 --cells 6 --g 1.5 --tau 0.3 --L 22 --K 600 --n 6
  python experiments/qrc_qbraidqir_bestprep_05_daily.py --smoke           # REAL cloud QLIKE, reduced window
  python experiments/qrc_qbraidqir_bestprep_05_daily.py --full            # REAL cloud QLIKE, all months

CHANGELOG
  1.1.3  add --threads (concurrent submission; full run ~ceil(N/threads)x faster).
  1.1.2  add --smoke / --full -> cloud_qrc.daily_qlike (REAL cloud QLIKE vs Li 0.2198);
         default (no flag) keeps the faithfulness check.
  1.1.1  initial thin wrapper over cloud_qrc.daily_free_check for qbraid:qbraid:sim:qir-sv.
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloud_qrc

__version__ = "1.1.3"
DEVICE = "qbraid:qbraid:sim:qir-sv"
PAID = False

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Daily-stream faithfulness check on qbraid:qbraid:sim:qir-sv")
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
    ap.add_argument("--smoke", action="store_true",
                    help="REAL cloud QLIKE on a reduced all-cloud window (quick end-to-end)")
    ap.add_argument("--full", action="store_true",
                    help="REAL cloud QLIKE on ALL scored months (the headline ~0.1758 run)")
    ap.add_argument("--smoke-train", dest="smoke_train", type=int, default=40,
                    help="train months in the smoke window")
    ap.add_argument("--smoke-test", dest="smoke_test", type=int, default=12,
                    help="test months in the smoke window")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=8, help="concurrent submission workers")
    a = ap.parse_args()

    if a.smoke or a.full:
        cloud_qrc.daily_qlike(DEVICE, d=a.d, Q=a.cells, g=a.g, tau=a.tau, L=a.L, K=a.K,
                              seed=a.seed, threads=a.threads, v3_npz=a.v3_npz, smoke=(not a.full),
                              smoke_train=a.smoke_train, smoke_test=a.smoke_test, full=a.full,
                              paid=PAID, confirm_spend=a.confirm_spend)
    else:
        cloud_qrc.daily_free_check(DEVICE, d=a.d, Q=a.cells, g=a.g, tau=a.tau, L=a.L, K=a.K,
                              n_forecasts=a.n, v3_npz=a.v3_npz, paid=PAID, confirm_spend=a.confirm_spend)
