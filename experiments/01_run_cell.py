#!/usr/bin/env python3
"""
experiments/01_run_cell.py
--------------------------
Run ONE scaling-study cell end-to-end (tau-select -> capacity -> task vs HAR),
writing data/processed/cell_L<L>_M<M>.json and experiments/xai/cell_L<L>_M<M>_xai.txt.

    python experiments/01_run_cell.py --lags 2 --memory 4
"""
from __future__ import annotations
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import scaling_lib as S   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lags", type=int, required=True)
    ap.add_argument("--memory", type=int, required=True)
    ap.add_argument("--cap_steps", type=int, default=1500)
    a = ap.parse_args()
    xai_dir = Path(__file__).resolve().parent / "xai"
    task = S.load_task()
    print(f"[cell] L={a.lags} M={a.memory} ...")
    r = S.run_cell(a.lags, a.memory, task, xai_dir, cap_steps=a.cap_steps)
    print(f"  tau={r['tau']} ESP={r['esp']:.3f} [{r['esp_tier']}]")
    if r["infeasible"]:
        print("  -> ESP-INFEASIBLE: no valid tau; task skipped (frontier result).")
        return
    t = r["task"]; st = t["standing"]
    print(f"  capacity: <Z> C2={r['capacity']['C2_z']:.2f}  <Z>+corr C2={r['capacity']['C2_corr']:.2f}")
    print(f"  QLIKE  poly={t['poly']['qlike']:.4f}  corr={t['corr']['qlike']:.4f}  "
          f"select={t['select']['qlike']:.4f} (k={t['select']['k']})")
    print(f"  primary (validation-chosen): {t['primary']} -> {t['primary_qlike']:.4f}")
    print(f"  vs HAR {st['vs_har_pct']:+.1f}%  | vs Li target {st['vs_li_pct']:+.1f}%  [{st['status']}]")
    print(f"  corr vs poly: {t['corr_vs_poly_pct']:+.1f}% "
          f"({'correlators helped' if t['corr_vs_poly_pct']>0.5 else 'correlators did not help'})")
    print(f"  [xai] experiments/xai/cell_L{a.lags}_M{a.memory}_xai.txt")


if __name__ == "__main__":
    main()
