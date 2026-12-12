#!/usr/bin/env python3
"""
experiments/ionq_freecheck.py  --  tiny FREE apples-to-apples check on the IonQ ideal sim.
Device: ionq:ionq:sim:simulator (FREE, 29 qubits, noiseless). Spends NO credits. Independent
cross-check tier: confirms the circuit reservoir matches the LOCAL engine on a second provider,
measures shot noise + per-forecast wall-time, projects the full run. Shares logic with cloud_qrc.py.

RUN:
  python experiments/ionq_freecheck.py --d 4 --cells 6 --g 1.5 --tau 0.35 --K 600 --n 6

CHANGELOG
  1.1.4  add --full (-> cloud_qrc.full_run) + --as-batch/--no-batch/--force.
  1.1.3  add --threads (concurrent submission).
  1.1.2  add --batch (-> cloud_qrc.batch_check) + --chunk.
  1.1.1  initial thin wrapper over cloud_qrc.free_check for device ionq:ionq:sim:simulator.
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloud_qrc

__version__ = "1.1.6"
DEVICE = "ionq:ionq:sim:simulator"       # FREE IonQ ideal (noiseless) state-vector simulator

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Free apples-to-apples check on the IonQ ideal sim")
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--cells", type=int, default=6, help="Q (total qudits); D = d^Q")
    ap.add_argument("--g", type=float, default=1.5)
    ap.add_argument("--tau", type=float, default=0.35)
    ap.add_argument("--K", type=int, default=600, help="shots (== trajectories)")
    ap.add_argument("--n", type=int, default=0, help="limit forecasts (0=all for --full; 6 default for checks)")
    ap.add_argument("--batch", action="store_true", help="use BATCHED submission (device.run on a list)")
    ap.add_argument("--chunk", type=int, default=1, help="circuits per device.run (default 1)")
    ap.add_argument("--threads", type=int, default=8, help="concurrent submission threads")
    ap.add_argument("--full", action="store_true", help="FULL checkpointed QLIKE campaign (one operating point)")
    ap.add_argument("--as-batch", dest="as_batch", action="store_true", default=False, help="try single batched job (unsupported on qBraid sims)")
    ap.add_argument("--no-batch", dest="as_batch", action="store_false", help="separate job per circuit")
    ap.add_argument("--seedcheck", action="store_true", help="seed-reproducibility discovery (2-4 submits)")
    ap.add_argument("--force", action="store_true", help="ignore checkpoint and recompute")
    a = ap.parse_args()
    if a.seedcheck:
        sys.exit(cloud_qrc.seed_check(DEVICE, d=a.d, Q=a.cells, g=a.g, tau=a.tau, K=a.K))
    if a.full:
        sys.exit(cloud_qrc.full_run(DEVICE, d=a.d, Q=a.cells, g=a.g, tau=a.tau, K=a.K,
                                    chunk=a.chunk if a.chunk and a.chunk > 1 else 10,
                                    n_forecasts=(a.n if a.n and a.n > 0 else None),
                                    as_batch=a.as_batch, force=a.force))
    if a.batch:
        sys.exit(cloud_qrc.batch_check(DEVICE, d=a.d, Q=a.cells, g=a.g, tau=a.tau, K=a.K,
                                       n_forecasts=(a.n if a.n and a.n > 0 else 24), chunk=a.chunk, threads=a.threads))
    sys.exit(cloud_qrc.free_check(DEVICE, d=a.d, Q=a.cells, g=a.g, tau=a.tau, K=a.K,
                                 n_forecasts=(a.n if a.n and a.n > 0 else 6)))
