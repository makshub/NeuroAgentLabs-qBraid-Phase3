#!/usr/bin/env python3
"""
experiments/dprobe.py
=====================
DISCOVERY PROBE for higher local dimension d (d=5 spin-2, d=6 spin-5/2, ...).

Before we build any d-ladder, this confirms three things at RUNTIME on the real machine, with NO
assumptions and NOTHING multi-hour:
  1. the qudit engine BUILDS at each d (no error from spin-s construction),
  2. it produces FINITE features on real angles (no NaN/Inf from large-spin operators),
  3. the per-forecast COST, projected to a full pass and an 8-seed campaign.

It runs a handful of forecasts per d (finite-check) + a short timing probe -- seconds, not minutes.
Output is a per-d verdict: SUPPORTED / BROKEN / SLOW. Only SUPPORTED d's are worth a sweep.

RUN
  python experiments/dprobe.py
  python experiments/dprobe.py --d-list 5,6 --Q 3 --g 1.5 --tau 0.3 --K 600

CHANGELOG
  1.1.1  initial: build + finite-check + timing for a d-list at fixed Q; per-d SUPPORTED/BROKEN/SLOW
         verdict with full-pass and 8-seed cost projection. Reuses make_engine/perforecast_features/
         time_cell + scaling_lib.load_task -- no reimplementation.
"""
from __future__ import annotations

__version__ = "1.1.1"

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "config"))
import qrc_config as qcfg                       # noqa: E402
import scaling_lib as S                         # noqa: E402
import perforecast_calibrate as PFC             # noqa: E402

DRIFT = 1.4


def _ts(): return time.strftime("%H:%M:%S")
def log(m="", i=0): print(f"[{_ts()}] {'  '*i}{m}", flush=True)
def xai(m, i=1): log(f"XAI> {m}", i)


def main():
    ap = argparse.ArgumentParser(description="Discovery probe for higher local dimension d.")
    ap.add_argument("--d-list", dest="d_list", default="5,6", help="comma list of qudit dims to probe")
    ap.add_argument("--Q", type=int, default=3, help="total qudits (fixed geometry for the probe)")
    ap.add_argument("--g", type=float, default=1.5)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--K", type=int, default=600)
    ap.add_argument("--lags", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-probe", dest="n_probe", type=int, default=5)
    ap.add_argument("--max-minutes", dest="max_minutes", type=float, default=30.0)
    a = ap.parse_args()
    d_list = [int(x) for x in a.d_list.split(",") if x.strip()]

    log("=" * 84); log(f"D-DISCOVERY PROBE  v{__version__}  (finite-check + cost; nothing multi-hour)")
    log("=" * 84)
    log(f"RUN CONFIG: d_list={d_list}  Q={a.Q}  g={a.g} tau={a.tau} K={a.K} lags={a.lags} "
        f"seed={a.seed}  n_probe={a.n_probe}", 0)
    xai("qudit of dimension d = spin s=(d-1)/2. d=5 -> spin-2 (integer), d=6 -> spin-5/2 (half-integer). "
        "We only check the engine BUILDS, gives FINITE features, and how much a forecast costs. If a d "
        "is BROKEN or SLOW we drop it before any sweep -- results decide, no assumptions.", 0)

    task = S.load_task()
    angles, y = task["angles"], task["y"]
    T = len(y); wash = qcfg.WASHOUT
    valid = (np.arange(T) >= wash) & np.isfinite(y)
    n_scored = int((task["train"] & valid).sum() + (task["test"] & valid).sum())
    probe_idx = list(np.where(valid)[0][:a.n_probe])
    log(f"  task: T={T}  scored(train+test)={n_scored}  probe on {len(probe_idx)} forecasts", 0)
    log("-" * 84)

    rows = []
    for d in d_list:
        dim = d ** a.Q
        s = (d - 1) / 2
        tag = f"d={d} (spin-{s:g}) Q={a.Q} D={dim}"
        # 1) BUILD
        try:
            eng, scale, _dim = PFC.make_engine("qudit", a.Q, a.g, a.tau, a.K, 1, d=d, seed=a.seed)
        except Exception as e:                                  # noqa: BLE001
            log(f"  {tag}: BUILD FAILED -> {type(e).__name__}: {e}", 1)
            rows.append({"d": d, "verdict": "BROKEN(build)", "err": str(e)}); continue
        # 2) FINITE-CHECK on real angles
        try:
            feats = PFC.perforecast_features(eng, angles, lags=a.lags, correlators=True,
                                             angle_scale=scale, idx=probe_idx)
            sub = feats[probe_idx]
            finite = bool(np.isfinite(sub).all())
            F = int(feats.shape[1])
            fmax = float(np.nanmax(np.abs(sub))) if sub.size else float("nan")
        except Exception as e:                                  # noqa: BLE001
            log(f"  {tag}: FEATURE RUN FAILED -> {type(e).__name__}: {e}", 1)
            rows.append({"d": d, "verdict": "BROKEN(run)", "err": str(e)}); continue
        # 3) TIMING
        tinfo = PFC.time_cell("qudit", a.Q, a.g, a.tau, a.n_probe, a.K, 1, d=d, scheme="qr1")
        spf = tinfo["spf"]
        proj_full = n_scored * spf * DRIFT / 60.0
        proj_8 = proj_full * 8
        if not finite:
            verdict = "BROKEN(nonfinite)"
        elif proj_full > a.max_minutes:
            verdict = "SLOW(>cap)"
        else:
            verdict = "SUPPORTED"
        rows.append({"d": d, "s": s, "D": dim, "F": F, "finite": finite, "fmax": fmax,
                     "spf": spf, "proj_full_min": round(proj_full, 2), "proj_8seed_min": round(proj_8, 1),
                     "verdict": verdict})
        log(f"  {tag}: F={F}  finite={finite}  max|feat|={fmax:.3g}  per-forecast={spf*1000:.1f} ms "
            f"-> full pass ~{proj_full:.2f} min, 8-seed ~{proj_8:.1f} min  -> {verdict}", 1)

    log("-" * 84)
    log("SUMMARY:")
    log(f"  {'d':>3} {'spin':>5} {'D':>6} {'F':>4} {'finite':>7} {'ms/fcast':>9} "
        f"{'full(min)':>10} {'8seed(min)':>11} {'verdict':>16}", 1)
    for r in rows:
        if "spf" not in r:
            log(f"  {r['d']:>3} {'?':>5} {'?':>6} {'?':>4} {'?':>7} {'?':>9} {'?':>10} {'?':>11} "
                f"{r['verdict']:>16}", 1)
            continue
        log(f"  {r['d']:>3} {r['s']:>5g} {r['D']:>6} {r['F']:>4} {str(r['finite']):>7} "
            f"{r['spf']*1000:>9.1f} {r['proj_full_min']:>10.2f} {r['proj_8seed_min']:>11.1f} "
            f"{r['verdict']:>16}", 1)
    ok = [r["d"] for r in rows if r.get("verdict") == "SUPPORTED"]
    log("-" * 84)
    if ok:
        log(f"  SUPPORTED d's (safe to sweep): {ok}", 1)
        xai("these d's build, give finite features, and fit under the time cap -- ready for the "
            "fixed-Q d-ladder. The d-sweep file will run only these (plus the d's we already have).", 1)
    else:
        log("  no probed d is SUPPORTED -- do NOT build the sweep until this is resolved.", 1)
    log("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
