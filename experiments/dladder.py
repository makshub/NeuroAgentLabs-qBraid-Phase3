#!/usr/bin/env python3
"""
experiments/dladder.py
======================
LOCAL-DIMENSION LADDER at FIXED geometry (Q held constant, d varied) -- the clean single-lever test
of "is local dimension d an efficiency / noise knob?". Distinct from dsweep.py, which fixes the
Hilbert dimension D and varies d; here Q is fixed so D = d^Q rides along as a CONSEQUENCE of d.

Default ladder (Q=3): d in {2,4,5,6,8} -> D in {8,64,125,216,512}.

Every cell reports the FULL 4-column diagnostic matrix (Hamhoum-proof), on honest full-test QLIKE:
    Col1 HAR-Alone | Col2 Reservoir(raw lags) | Col3 Reservoir(HAR-horizons, parallel) | Col4 HAR+QRC
At Q=3 the parallel Col3 reservoir is the minimal 0-memory single-step quantum kernel (all qudits
encode a horizon; the all-to-all coupling mixes them) -- still a valid Col3, just no hidden nodes.
That fact is printed per row so the table is never silently degenerate.

The HEADLINE read is Col2 (reservoir-alone, raw) vs d at fixed Q: monotonic-down = "bigger d extracts
more per site"; U-shaped = "there is an optimal local dimension"; flat = "d does not matter here".
NOTE: this is NOISELESS statevector simulation -> it measures REPRESENTATIONAL efficiency, not
hardware noise resilience. The "higher d reduces noise" thesis is a separate QPU question.

COST: each cell is TIMED first and projected; anything over --max-minutes is skipped (printed).
Single-seed by default (cheap shape-finding); --seeds 42-49 for the 8-seed confirmation later.

RUN
  python experiments/dladder.py
  python experiments/dladder.py --d-list 2,4,5,6,8 --Q 3 --g 1.5 --tau 0.3 --K 600
  (later) 8-seed confirm:  python experiments/dladder.py --d-list 4,5,6 --seeds 42-49

CHANGELOG
  1.1.1  initial: fixed-Q d-ladder, full 4-column matrix per cell (reuses dsweep.parallel_features +
         robust_readout.four_column), time-projection + --max-minutes gate, Col2-vs-d shape verdict,
         optional multi-seed (mean+/-95% CI), json+csv outputs, [HH:MM:SS]+XAI echo.
"""
from __future__ import annotations

__version__ = "1.1.1"

import argparse
import csv
import json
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
import robust_readout as RR                     # noqa: E402
import dsweep as DS                             # noqa: E402  (har_input_angles, parallel_features, HAR_NI)

DRIFT = 1.4
RUN_DIR = _HERE.parent / "runs"


def _ts(): return time.strftime("%H:%M:%S")
def log(m="", i=0): print(f"[{_ts()}] {'  '*i}{m}", flush=True)
def xai(m, i=1): log(f"XAI> {m}", i)


def parse_seeds(spec):
    """'42-49' -> [42..49]; '42,44' -> [42,44]; '42' -> [42]."""
    spec = str(spec).strip()
    if "-" in spec and "," not in spec:
        lo, hi = spec.split("-"); return list(range(int(lo), int(hi) + 1))
    return [int(x) for x in spec.split(",") if x.strip()]


def t_ci(vals):
    """mean + 95% half-width via Student-t (SEM). Returns (mean, half, n)."""
    v = np.asarray(vals, float); n = len(v)
    if n <= 1:
        return float(v.mean()), 0.0, n
    sem = v.std(ddof=1) / np.sqrt(n)
    tcrit = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447,
             8: 2.365, 9: 2.306, 16: 2.131}.get(n, 1.96)
    return float(v.mean()), float(tcrit * sem), n


def main():
    ap = argparse.ArgumentParser(description="Fixed-Q local-dimension ladder with the 4-column matrix.")
    ap.add_argument("--d-list", dest="d_list", default="2,4,5,6,8")
    ap.add_argument("--Q", type=int, default=3, help="fixed total qudits (geometry held constant)")
    ap.add_argument("--g", type=float, default=1.5)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--K", type=int, default=600)
    ap.add_argument("--lags", type=int, default=3)
    ap.add_argument("--seeds", default="42", help="'42' (single) or '42-49' (8-seed) or '42,44,46'")
    ap.add_argument("--max-minutes", dest="max_minutes", type=float, default=30.0)
    ap.add_argument("--n-probe", dest="n_probe", type=int, default=3)
    a = ap.parse_args()

    d_list = [int(x) for x in a.d_list.split(",") if x.strip()]
    seeds = parse_seeds(a.seeds)
    Q = a.Q; ks = [None, 8, 16, 24, 40]

    log("=" * 88); log(f"LOCAL-DIMENSION LADDER  v{__version__}  (fixed Q={Q}; full 4-column matrix)")
    log("=" * 88)
    log("RUN CONFIG -- Ctrl-C if wrong:", 0)
    log(f"  d_list={d_list}  Q={Q}  g={a.g} tau={a.tau} K={a.K} lags={a.lags}  seeds={seeds}", 1)
    log(f"  max_minutes={a.max_minutes} (per-config gate)  HAR_NI={DS.HAR_NI}  drift={DRIFT}x", 1)
    xai("Q is FIXED, d varies -> D=d^Q is a consequence of d, not the variable. Headline column is "
        "Col2 (reservoir raw, alone) vs d: does a larger local dimension extract more signal per site? "
        "Col3 (parallel HAR-horizon) at Q=3 is the 0-memory single-step kernel. NOISELESS sim: this is "
        "representational efficiency, not hardware noise resilience.", 1)

    task = S.load_task()
    angles, y, norm = task["angles"], task["y"], task["norm"]
    T = len(y); wash = qcfg.WASHOUT
    valid = (np.arange(T) >= wash) & np.isfinite(y)
    trm = task["train"] & valid
    tem = task["test"] & valid
    har = RR.har_features(y, lags=(1, 3, 12))
    har_in = DS.har_input_angles(angles, (1, 3, 12))
    scored = np.where(trm | tem)[0]
    n_scored = len(scored)
    log(f"  task: T={T}  train={int(trm.sum())}  test={int(tem.sum())}  HAR(locked)={task['har_qlike']:.4f} "
        f"persistence={task['baselines']['persistence']:.4f}", 1)
    log("-" * 88)

    rows = []
    for d in d_list:
        if Q < DS.HAR_NI and Q <= PFC.N_INPUT:
            log(f"  d={d} Q={Q}: Q too small for any reservoir -- skipped", 1); continue
        dim = d ** Q; s = (d - 1) / 2
        tag = f"d={d}(spin-{s:g}) Q={Q} D={dim}"
        # time-gate on the raw pass (the parallel single-step pass is cheaper)
        tinfo = PFC.time_cell("qudit", Q, a.g, a.tau, a.n_probe, a.K, 1, d=d, scheme="qr1")
        proj_min = n_scored * tinfo["spf"] * DRIFT / 60.0 * max(1, len(seeds))
        if proj_min > a.max_minutes:
            log(f"  {tag}: raw {tinfo['spf']:.2f}s/fcast -> ~{proj_min:.1f} min over {len(seeds)} seed(s) "
                f"> {a.max_minutes:.0f} cap -> SKIPPED", 1)
            rows.append({"d": d, "Q": Q, "D": dim, "status": "skipped_cost", "proj_min": round(proj_min, 1)})
            continue
        log(f"  {tag}: raw {tinfo['spf']:.2f}s/fcast -> ~{proj_min:.1f} min over {len(seeds)} seed(s) "
            f"-> running...", 1)

        per_seed = {"q_har": [], "q_res_raw": [], "q_res_har": [], "q_hybrid": []}
        last = None
        col3_zero_mem = (Q == DS.HAR_NI)
        for sd in seeds:
            raw_feats = PFC.scheme_features("qudit", Q, a.g, a.tau, a.K, 1, d, angles, a.lags, "qr1",
                                            idx=scored, seed=sd)
            par_feats = DS.parallel_features(d, Q, a.g, a.tau, a.K, sd, har_in, scored)
            fc = RR.four_column(raw_feats, par_feats, y, har, trm, tem, norm,
                                qcfg.RIDGE_ALPHAS, ks, n_folds=5)
            per_seed["q_har"].append(fc["q_har"]); per_seed["q_res_raw"].append(fc["q_res_raw"])
            per_seed["q_res_har"].append(fc["q_res_har"] if fc["q_res_har"] is not None else np.nan)
            per_seed["q_hybrid"].append(fc["q_hybrid"]); last = fc
        agg = {k: t_ci([x for x in v if np.isfinite(x)]) for k, v in per_seed.items()}
        row = {"d": d, "s": s, "Q": Q, "D": dim, "F": int(raw_feats.shape[1]),
               "col3_zero_mem": col3_zero_mem, "n_seeds": len(seeds),
               "q_har": round(agg["q_har"][0], 4), "q_har_ci": round(agg["q_har"][1], 4),
               "q_res_raw": round(agg["q_res_raw"][0], 4), "q_res_raw_ci": round(agg["q_res_raw"][1], 4),
               "q_res_har": round(agg["q_res_har"][0], 4), "q_res_har_ci": round(agg["q_res_har"][1], 4),
               "q_hybrid": round(agg["q_hybrid"][0], 4), "q_hybrid_ci": round(agg["q_hybrid"][1], 4),
               "verdict": last["verdict"], "mechanism": last["mechanism"], "status": "ran"}
        rows.append(row)
        ci = (lambda key: f"{row[key]:.4f}" + (f"+/-{row[key+'_ci']:.4f}" if len(seeds) > 1 else ""))
        kern = "  [Col3=0-mem kernel]" if col3_zero_mem else ""
        log(f"      HAR={ci('q_har')}  res(raw)={ci('q_res_raw')}  res(HARh)={ci('q_res_har')}  "
            f"HAR+QRC={ci('q_hybrid')}{kern}", 1)
        log(f"      VERDICT: {last['verdict']}", 1)
        log(f"      MECH   : {last['mechanism']}", 1)

    # summary + Col2-vs-d shape verdict
    log("-" * 88)
    log("SUMMARY (full-test QLIKE; lower=better; HAR-locked=%.4f ESN=0.3080 persistence=%.4f):"
        % (task["har_qlike"], task["baselines"]["persistence"]), 0)
    cih = "+/-CI" if len(seeds) > 1 else ""
    log(f"  {'d':>3} {'spin':>5} {'D':>6} {'HAR':>8} {'res(raw)'+cih:>9} {'res(HARh)':>10} "
        f"{'HAR+QRC':>8}", 1)
    ran = [r for r in rows if r.get("status") == "ran"]
    for r in rows:
        if r.get("status") != "ran":
            log(f"  {r['d']:>3} {'?':>5} {r['D']:>6}   (skipped: projected {r.get('proj_min','?')} min)", 1)
            continue
        log(f"  {r['d']:>3} {r['s']:>5g} {r['D']:>6} {r['q_har']:>8.4f} {r['q_res_raw']:>9.4f} "
            f"{r['q_res_har']:>10.4f} {r['q_hybrid']:>8.4f}"
            + ("  [Col3 0-mem]" if r["col3_zero_mem"] else ""), 1)
    log("-" * 88)
    if len(ran) >= 3:
        ds = [r["d"] for r in ran]; raw = [r["q_res_raw"] for r in ran]
        imin = int(np.argmin(raw))
        best_d = ds[imin]
        mono_down = all(raw[i] >= raw[i + 1] - 1e-6 for i in range(len(raw) - 1))
        mono_up = all(raw[i] <= raw[i + 1] + 1e-6 for i in range(len(raw) - 1))
        spread = max(raw) - min(raw)
        if spread < 0.01:
            shape = "FLAT: Col2 varies <0.01 across d -> local dimension is not a meaningful lever here."
        elif mono_down:
            shape = f"MONOTONIC-DOWN: Col2 improves as d grows -> bigger local dimension extracts more (best d={best_d})."
        elif 0 < imin < len(raw) - 1:
            shape = f"U-SHAPED: Col2 best at an interior d={best_d} -> there is an OPTIMAL local dimension."
        elif mono_up:
            shape = "MONOTONIC-UP: Col2 worsens as d grows -> higher d hurts extraction here."
        else:
            shape = f"NON-MONOTONIC: Col2 best at d={best_d} (no clean trend)."
        log(f"  Col2 (reservoir raw, alone) vs d:  " +
            "  ".join(f"d{r['d']}={r['q_res_raw']:.4f}" for r in ran), 1)
        log(f"  SHAPE: {shape}", 1)
        xai("this Col2-vs-d shape is the headline of the ladder. If single-seed, treat ~0.004 gaps as "
            "noise until 8-seed (--seeds 42-49) confirms; the interesting d's then get the CI treatment.", 1)
    else:
        log("  (need >=3 ran cells to call the d-shape)", 1)

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    jpath = RUN_DIR / f"dladder_{stamp}.json"
    cpath = RUN_DIR / f"dladder_{stamp}.csv"
    jpath.write_text(json.dumps({"config": vars(a), "seeds": seeds, "har_locked": task["har_qlike"],
                                 "persistence": task["baselines"]["persistence"], "rows": rows},
                                indent=2), encoding="utf-8")
    cols = ["d", "s", "Q", "D", "F", "n_seeds", "col3_zero_mem",
            "q_har", "q_har_ci", "q_res_raw", "q_res_raw_ci", "q_res_har", "q_res_har_ci",
            "q_hybrid", "q_hybrid_ci", "verdict", "mechanism", "status"]
    with open(cpath, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    log("=" * 88); log("OUTPUTS WRITTEN -- verify each exists:")
    log(f"  {jpath}", 1); log(f"  {cpath}", 1); log("=" * 88)
    return 0


if __name__ == "__main__":
    sys.exit(main())
