#!/usr/bin/env python3
"""
config/qrc_config.py  --  SHIM. Single source of truth is config/config_baseline_db.py.
version: 1.2.0
CHANGELOG
  1.2.0  (2026-06-25) Converted to a thin shim. Quantum/protocol params (WASHOUT, LAGS,
         RIDGE_ALPHAS, ISING, TAUS, n_poly_features, ...) now live in config_baseline_db.py;
         this re-exports them so every existing `import qrc_config as qcfg` keeps working.
  1.1.x  original standalone quantum/readout config (absorbed into the db).
"""
from config_baseline_db import *           # noqa: F401,F403
