#!/usr/bin/env python3
"""
experiments/qbraidqir_scale_probe.py -- STEP 1 of the qbraidqir cloud-scaling plan.
Times the DAILY-STREAM circuit at d=2 Q in {6,9,12} and d=4 Q=6 on qbraid:qbraid:sim:qir-sv, confirms
each builds + runs (the 12-qubit cells d2Q12 and d4Q6 are INFEASIBLE locally), and projects the full
run wall under --threads concurrency. FREE (qir-sv); spends NO credits. Writes nothing permanent.

RUN:
  python experiments/qbraidqir_scale_probe.py --n 3 --threads 8

CHANGELOG
  1.1.1  initial timing/build probe across (d,Q) on qir-sv for the scaling plan.
"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cloud_qrc

__version__ = "1.1.1"
DEVICE = "qbraid:qbraid:sim:qir-sv"
CONFIGS = [(2, 6), (2, 9), (2, 12), (4, 6)]   # (d,Q); D=64,512,4096,4096; d2Q12 & d4Q6 are cloud-only

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Daily-stream timing/build probe across (d,Q) on qir-sv")
    ap.add_argument("--g", type=float, default=1.5)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--L", type=int, default=22)
    ap.add_argument("--K", type=int, default=600)
    ap.add_argument("--n", type=int, default=3, help="circuits to time per (d,Q)")
    ap.add_argument("--threads", type=int, default=8, help="for the full-run projection")
    ap.add_argument("--full-months", dest="full_months", type=int, default=730,
                    help="scored months, for the full-run wall projection")
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    a = ap.parse_args()
    cloud_qrc.scale_probe(DEVICE, CONFIGS, g=a.g, tau=a.tau, L=a.L, K=a.K, n_time=a.n,
                          threads=a.threads, full_months=a.full_months, v3_npz=a.v3_npz)
