#!/usr/bin/env python3
"""
experiments/f_qbraidqir_check.py  (Track F fidelity -- qBraid qir-sv wrapper)
============================================================================
Thin wrapper: pins the device to the free qBraid qir-sv simulator and calls the shared fidelity engine
in f_cloud_check.run_fidelity(). All logic lives there; this file only fixes the device.

NOTE ON SHOT CAP: qir-sv enforces a hard ~2000-shot cap per job. The shared engine's _run_shots
shards any K above the cap into ceil(K/2000) jobs and sums the counts, so a K of 8000 becomes 4x2000
under the hood -- correct, just more jobs. For a quick check, 500,2000 is the natural pair here.

version: 1.1.1
CHANGELOG
  1.1.1  (2026-06-28) initial: device = qbraid:qbraid:sim:qir-sv; reuses f_cloud_check engine; notes cap.

ONE-LINE RUNS:
  python experiments/f_qbraidqir_check.py --d 4 --q 4 --inj-scale 0.44 --K 500,2000 --n-months 3
  offline faithfulness (no creds):
  python experiments/f_qbraidqir_check.py --d 4 --q 4 --inj-scale 0.44 --local-only
"""
from __future__ import annotations
import sys
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in ("config", "reservoir", "experiments", "cloud_runs", "."):
    sys.path.insert(0, str(ROOT / p))

import config_baseline_db as CB         # noqa: E402
import f_cloud_check as FC              # noqa: E402

__version__ = "1.1.1"
DEVICE = "qbraid:qbraid:sim:qir-sv"


def main():
    ap = argparse.ArgumentParser(description="Track F fidelity on the free qBraid qir-sv simulator")
    FC.add_common_args(ap)
    a = ap.parse_args()
    FC.run_fidelity(a.d, a.q, a.inj_scale, a.g, a.tau, a.L, DEVICE, a.K, a.n_months, a.local_only, a.v3_npz)
    try:
        CB.register(__file__, __version__, "Track F fidelity wrapper (qBraid qir-sv, 2000-shot cap); reuses f_cloud_check engine")
    except Exception:
        pass


if __name__ == "__main__":
    main()
