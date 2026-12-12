#!/usr/bin/env python3
"""
experiments/baselines.py  --  SHIM (duplicate of config/baselines.py; retire it).
version: 1.2.0
CHANGELOG
  1.2.0  (2026-06-25) Converted to a thin shim re-exporting the single source of truth
         (config/config_baseline_db.py). This file was a duplicate of config/baselines.py;
         both now point at the one authority so the ladder/anchors can never diverge.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "config"))
from config_baseline_db import *           # noqa: E402,F401,F403
