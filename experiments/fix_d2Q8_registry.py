#!/usr/bin/env python3
"""
experiments/fix_d2Q8_registry.py
==========================================
ONE-TIME FIX, not a re-run: the 8-seed d=2/Q=8 result was computed and verified TWICE
(logs/d_ladder_run.jsonl, 2026-07-14 and 2026-07-15, identical QLIKE=0.1774, CI [0.1759,0.1788])
but scaling_ladder.csv still shows the stale single-seed value (0.1808) -- the registry write was
silently skipped because CB.log_ladder_row dedupes on (device, d, Q, K), which already had a row
from the original June 28 single-seed run, and d_ladder_run.py's default call doesn't force an
overwrite. This writes the CORRECT, already-computed value with force=True. No feature build, no
scoring, no new compute -- takes under a second.

version: 1.0.0
CHANGELOG
  1.0.0  (2026-07-15) initial: registry-only fix for the d=2/Q=8 stale-row issue, using the
         already-verified (twice) 8-seed values straight from d_ladder_run.jsonl.

RUN:
  python experiments/fix_d2Q8_registry.py
"""
from __future__ import annotations
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in ("config", "experiments", "."):
    sys.path.insert(0, str(ROOT / p))

import config_baseline_db as CB  # noqa: E402

# values copied verbatim from logs/d_ladder_run.jsonl (2026-07-15T14:27:52 record) -- not
# recomputed, this script does not touch the feature build or scoring at all
QLIKE = 0.1774
CI_LO, CI_HI = 0.1759, 0.1788
N_MONTHS = 816
WALL_S = 28624.4
TAG = "local_d2Q8L22_K2000_s42_n8"

print(f"Writing verified result to scaling_ladder.csv with force=True (no recomputation):")
print(f"  device=local:qudit:engine  d=2  Q=8  K=2000  QLIKE={QLIKE}  CI=[{CI_LO},{CI_HI}]")

CB.log_ladder_row("local:qudit:engine", 2, 8, 2000, n_months=N_MONTHS, qlike=QLIKE,
                  wall_s=WALL_S, status="ran", tag=TAG, inflight="local", force=True)

print("Done. Verify with: grep 'd2Q8.*n8' logs/scaling_ladder.csv")
