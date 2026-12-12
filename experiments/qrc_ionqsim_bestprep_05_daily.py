#!/usr/bin/env python3
"""
experiments/qrc_ionqsim_bestprep_05_daily.py -- DAILY-STREAM cloud run on ionq:ionq:sim:simulator.
Device: ionq:ionq:sim:simulator (FREE, 29q, honours mid-circuit reset). ~30x slower than qir-sv, so
a --full run is long (hours) -- but it is now RESILIENT: every circuit is checkpointed the moment it
returns, transient network errors are retried then skipped (never mistaken for a device limitation),
partial results are scored by default, and --resume re-runs ONLY the months that are still missing.
Spends NO credits.

Logs (via config_baseline_db, the single source of truth):
  one row per run  -> logs/logs_summary.csv
  one row per job  -> logs/log_qrc_ionqsim_bestprep_05_daily.csv   (submitted/returned/failed/retry)
  resume state     -> logs/checkpoints/<tag>/   (one file per returned circuit)

RUN:
  faithfulness check (quick, n small):
    python experiments/qrc_ionqsim_bestprep_05_daily.py --d 2 --cells 6 --g 1.5 --tau 0.3 --L 22 --K 600 --n 3
  REAL cloud QLIKE, reduced window (the 0.1684 smoke):
    python experiments/qrc_ionqsim_bestprep_05_daily.py --smoke --threads 8
  REAL cloud QLIKE, ALL months (the full IonQ number; resilient + checkpointed):
    python experiments/qrc_ionqsim_bestprep_05_daily.py --full --threads 8
  re-run ONLY the months that failed last time (after a --full that hit some timeouts):
    python experiments/qrc_ionqsim_bestprep_05_daily.py --full --resume --threads 8

CHANGELOG
  1.1.4  use config_baseline_db logging + checkpoints. Pass script_file (so the per-job ledger is
         named after THIS script), and expose --resume / --no-partial / --retries. Quieter console
         (qiskit/qbraid deprecation spam is suppressed in cloud_qrc). Logs now land in logs/.
  1.1.3  add --threads (concurrent submission; full run ~ceil(N/threads)x faster).
  1.1.2  add --smoke / --full -> cloud_qrc.daily_qlike (REAL cloud QLIKE vs Li 0.2198).
  1.1.1  initial thin wrapper over cloud_qrc.daily_free_check for ionq:ionq:sim:simulator.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloud_qrc                                                  # noqa: E402

__version__ = "1.1.4"
DEVICE = "ionq:ionq:sim:simulator"
PAID = False

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Daily-stream cloud run on ionq:ionq:sim:simulator (resilient)")
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--cells", type=int, default=6, help="Q (total qudits); D=d^Q")
    ap.add_argument("--g", type=float, default=1.5)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--L", type=int, default=22, help="trailing daily-window length (steps)")
    ap.add_argument("--K", type=int, default=600, help="shots (== trajectories)")
    ap.add_argument("--n", type=int, default=3, help="forecasts to check (faithfulness mode only)")
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    ap.add_argument("--confirm-spend", dest="confirm_spend", action="store_true",
                    help="REQUIRED on a paid device to actually submit")
    ap.add_argument("--smoke", action="store_true", help="REAL cloud QLIKE on a reduced all-cloud window")
    ap.add_argument("--full", action="store_true", help="REAL cloud QLIKE on ALL scored months")
    ap.add_argument("--smoke-train", dest="smoke_train", type=int, default=40)
    ap.add_argument("--smoke-test", dest="smoke_test", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=8, help="concurrent submission workers")
    ap.add_argument("--resume", action="store_true",
                    help="re-use checkpointed circuits; run ONLY the months still missing")
    ap.add_argument("--no-partial", dest="no_partial", action="store_true",
                    help="do NOT score a headline unless every month returned (default: score partial)")
    ap.add_argument("--retries", type=int, default=2, help="in-run retries for transient network errors")
    a = ap.parse_args()

    if a.smoke or a.full:
        cloud_qrc.daily_qlike(DEVICE, d=a.d, Q=a.cells, g=a.g, tau=a.tau, L=a.L, K=a.K,
                              seed=a.seed, threads=a.threads, v3_npz=a.v3_npz, smoke=(not a.full),
                              smoke_train=a.smoke_train, smoke_test=a.smoke_test, full=a.full,
                              paid=PAID, confirm_spend=a.confirm_spend,
                              script_file=__file__, resume=a.resume, partial=(not a.no_partial),
                              retries=a.retries)
    else:
        cloud_qrc.daily_free_check(DEVICE, d=a.d, Q=a.cells, g=a.g, tau=a.tau, L=a.L, K=a.K,
                                   n_forecasts=a.n, v3_npz=a.v3_npz, paid=PAID, confirm_spend=a.confirm_spend)
