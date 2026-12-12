#!/usr/bin/env python3
"""
config/data_config.py  --  SHIM. Single source of truth is config/config_baseline_db.py.
version: 1.2.0
CHANGELOG
  1.2.0  (2026-06-25) Converted to a thin shim. Paths/splits/seed now live in
         config_baseline_db.py; this re-exports them so every existing
         `import data_config as dcfg` keeps working unchanged (dcfg.SP500,
         dcfg.PROCESSED_DIR, dcfg.ensure_dirs, ...).
  1.1.x  original standalone dataset-paths/split config (absorbed into the db).
"""
from config_baseline_db import *           # noqa: F401,F403
