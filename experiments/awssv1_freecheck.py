#!/usr/bin/env python3
"""
experiments/awssv1_freecheck.py  --  AWS SV1 state-vector simulator tier (qBraid).
Device: aws:aws:sim:sv1 (34 qubits). NOT FREE -- ~7.5 credits/minute of execution. Use a SMALL
--n for a low-cost faithfulness/timing check before any full run. Shares all logic with cloud_qrc.py.

RUN (low-cost check, ~6 forecasts):
  python experiments/awssv1_freecheck.py --d 4 --cells 6 --g 1.5 --tau 0.35 --K 600 --n 6

CHANGELOG
  1.1.1  initial thin wrapper over cloud_qrc for device aws:aws:sim:sv1 (paid tier; cost warning).
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloud_qrc

__version__ = "1.1.2"
DEVICE = "aws:aws:sim:sv1"      # AWS SV1 -- PAID (~7.5 credits/min)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="AWS SV1 check (PAID tier ~7.5 credits/min)")
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--cells", type=int, default=6, help="Q (total qudits); D = d^Q")
    ap.add_argument("--g", type=float, default=1.5)
    ap.add_argument("--tau", type=float, default=0.35)
    ap.add_argument("--K", type=int, default=600, help="shots (== trajectories)")
    ap.add_argument("--n", type=int, default=6, help="forecasts (keep SMALL: SV1 is paid)")
    ap.add_argument("--batch", action="store_true")
    ap.add_argument("--chunk", type=int, default=1)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--full", action="store_true", help="FULL checkpointed QLIKE campaign (COSTS credits!)")
    ap.add_argument("--as-batch", dest="as_batch", action="store_true", default=False)
    ap.add_argument("--seedcheck", action="store_true", help="seed-reproducibility discovery (2-4 submits)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--yes", action="store_true", help="skip the paid-tier confirmation prompt")
    a = ap.parse_args()

    print(f"[!] aws:aws:sim:sv1 is a PAID device (~7.5 credits/min). This run = "
          f"{'FULL ~775 forecasts' if a.full else f'{a.n} forecasts'}.")
    if not a.yes:
        if input("    proceed and spend credits? [y/N] ").strip().lower() not in ("y", "yes"):
            print("    aborted."); sys.exit(0)

    if a.seedcheck:
        sys.exit(cloud_qrc.seed_check(DEVICE, d=a.d, Q=a.cells, g=a.g, tau=a.tau, K=a.K))
    if a.full:
        sys.exit(cloud_qrc.full_run(DEVICE, d=a.d, Q=a.cells, g=a.g, tau=a.tau, K=a.K,
                                    chunk=a.chunk if a.chunk and a.chunk > 1 else 10,
                                    n_forecasts=(a.n if a.n and a.n > 0 else None),
                                    as_batch=a.as_batch, force=a.force))
    if a.batch:
        sys.exit(cloud_qrc.batch_check(DEVICE, d=a.d, Q=a.cells, g=a.g, tau=a.tau, K=a.K,
                                       n_forecasts=(a.n if a.n and a.n > 0 else 6),
                                       chunk=a.chunk, threads=a.threads))
    sys.exit(cloud_qrc.free_check(DEVICE, d=a.d, Q=a.cells, g=a.g, tau=a.tau, K=a.K,
                                  n_forecasts=(a.n if a.n and a.n > 0 else 6)))
