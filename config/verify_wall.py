#!/usr/bin/env python3
"""
config/verify_wall.py  -- audit gate: does the paper's classical wall match the VERIFIED registry?
===================================================================================================
The paper's Table 1 numbers live in DEFAULT_WALL (a convenient asserted dict). The trustworthy source
is results_registry.csv, which each baseline script is supposed to WRITE via results_registry.record(...)
after re-running on the real data. This driver reads the wall claims from the single source
(DEFAULT_WALL) and checks every one against the registry, flagging anything not file-backed.

Run it before shipping any paper version. If a model prints "NOT in registry (unverified)", its baseline
has not recorded a verified number yet -- add a record(...) call to that baseline and re-run it.

version: 1.1.1
CHANGELOG
  1.1.1  (2026-06-28) initial: pull Table-1 claims from DEFAULT_WALL, run results_registry.check_paper;
         skip literature-only targets (n_test=0) which are not re-run baselines.

RUN:
  python config/verify_wall.py
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config_baseline_db as CB
import results_registry as R

__version__ = "1.1.1"


def paper_claims():
    """claims: model -> (qlike, n_test), read from the single source DEFAULT_WALL.
    Literature targets (n_test == 0, e.g. Li-QR2) are excluded -- they are cited, not re-run."""
    claims = {}
    for model, v in CB.DEFAULT_WALL.items():
        qlike, n_test = v[0], v[3]
        if n_test and n_test > 0:
            claims[model] = (qlike, n_test)
    return claims


def main():
    claims = paper_claims()
    print(f"verify_wall v{__version__}: checking {len(claims)} re-run baselines against the registry")
    print(f"  (literature-only targets excluded: "
          f"{[m for m,v in CB.DEFAULT_WALL.items() if not v[3]]})\n")
    rc = R.check_paper(claims)
    print("\nNote: an empty/partial registry means the baselines have not written verified numbers yet. "
          "Add results_registry.record(...) to each baseline (HAR, ESN, GARCH, LSTM, persistence, "
          "train-mean) and re-run them on the real data, then re-run this audit.")
    try:
        CB.register(__file__, __version__, "audit gate: paper wall (DEFAULT_WALL) vs verified results_registry")
    except Exception:
        pass
    return rc


if __name__ == "__main__":
    sys.exit(main())
