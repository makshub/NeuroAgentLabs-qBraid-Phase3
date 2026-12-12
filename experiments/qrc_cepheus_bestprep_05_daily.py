#!/usr/bin/env python3
"""
experiments/qrc_cepheus_bestprep_05_daily.py -- DAILY-STREAM check on aws:rigetti:qpu:cepheus-1-108q.

*** EXPECTED BROKEN -- read before spending. ***
Cepheus (Rigetti, superconducting, 107q) already FAILED the MONTHLY reset reservoir: mean|cloud-local|
= 0.711 (verdict BROKEN), diagnosed as mid-circuit reset INFIDELITY on superconducting hardware (see
cloud_runs/cloud_runs_log.csv). The daily-stream circuit has L=22-44 mid-circuit resets per forecast
versus 3 for the monthly circuit, so the reset infidelity COMPOUNDS -- expected to break worse, not
better. Recommendation: do NOT spend credits here for a result; run only to DOCUMENT the negative, and
only if the IQM Garnet path is unavailable.

Reuses cloud_qrc.daily_free_check (same windows as qrc_bestprep_05_daily, compared to the local engine).
PROJECT-ONLY unless --confirm-spend. Writes a row to cloud_runs/cloud_runs_log.csv.
COST: AWS QPUs bill ONE TASK PER CIRCUIT. --n 1 = one $30 task + K shots x $0.0425 marginal.

RUN:
  python experiments/qrc_cepheus_bestprep_05_daily.py                    # project-only (no spend)
  python experiments/qrc_cepheus_bestprep_05_daily.py --confirm-spend --n 1 --K 200   # document the negative

CHANGELOG
  1.1.1  initial thin wrapper over cloud_qrc.daily_free_check for aws:rigetti:qpu:cepheus-1-108q
         (expected BROKEN: compounded reset infidelity); one-task default, cost print.
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloud_qrc

__version__ = "1.1.1"
DEVICE = "aws:rigetti:qpu:cepheus-1-108q"
PAID = True

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Daily-stream check on Cepheus (EXPECTED BROKEN)")
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--cells", type=int, default=6, help="Q (total qudits); D=d^Q")
    ap.add_argument("--g", type=float, default=1.5)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--L", type=int, default=22, help="trailing daily-window length (steps)")
    ap.add_argument("--K", type=int, default=200, help="shots (== trajectories)")
    ap.add_argument("--n", type=int, default=1, help="forecasts=circuits=TASKS; default 1 (each task $30)")
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    ap.add_argument("--confirm-spend", dest="confirm_spend", action="store_true",
                    help="REQUIRED to actually submit (this device is expected to break)")
    a = ap.parse_args()
    print("[warning] Cepheus failed the MONTHLY reset (0.711, BROKEN); the daily circuit has L "
          "resets, so this is expected to break WORSE. Run only to document the negative.")
    if a.confirm_spend:
        print(f"[cost] {a.n} task(s) x $30 = ${a.n*30} fixed + {a.n*a.K} shots x $0.0425 = "
              f"${a.n*a.K*0.0425:.2f} -> ~${a.n*30 + a.n*a.K*0.0425:.2f} total")
    cloud_qrc.daily_free_check(DEVICE, d=a.d, Q=a.cells, g=a.g, tau=a.tau, L=a.L, K=a.K,
                              n_forecasts=a.n, v3_npz=a.v3_npz, paid=PAID, confirm_spend=a.confirm_spend)
