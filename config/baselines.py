#!/usr/bin/env python3
"""
config/baselines.py  --  SHIM. Single source of truth is config/config_baseline_db.py.
version: 1.2.0
CHANGELOG
  1.2.0  (2026-06-25) Converted to a thin shim. Ladder math (vs_pct, li_target, standing,
         render_ladder, ordered_ladder) + Li anchors now live in config_baseline_db.py;
         this re-exports them so every existing `import baselines as B` keeps working.
  1.1.x  original standalone ladder/anchors module (absorbed into the db).
"""
from config_baseline_db import *           # noqa: F401,F403
