#!/usr/bin/env python3
"""
experiments/dsweep.py
=====================
Small-D efficiency sweep with the HAR-residual three-way readout, on HONEST full-test QLIKE
(no 64-month window proxy). For each matched Hilbert dimension D = d^Q it runs a full single-seed
per-forecast pass and reports three numbers:
    HAR-alone   |   reservoir-alone   |   HAR + reservoir-on-residual (boosting)
The reservoir earns its place ONLY if (HAR+res) < (HAR) out-of-sample -- the integrity test that
guards against "beating HAR" with classical features alone.

Reuses the validated pipeline: scaling_lib.load_task (data), perforecast_calibrate.scheme_features
(engine + per-forecast features) and .time_cell (timing), robust_readout.fit_har_residual (readout).

COST DISCIPLINE: every config is TIMED first (time_cell) and its full-pass wall-time PROJECTED;
any config projected over --max-minutes is SKIPPED (printed, not run). D=4096 (~o(1h)) is gated
behind --include-4096 AND still subject to the cap. Small D (16..512) is seconds-to-minutes.

Matched-D ladder (only Q > N_INPUT is valid, so Q>=3):
  D=16 : d2 Q4
  D=64 : d2 Q6 | d4 Q3
  D=128: d2 Q7
  D=256: d2 Q8 | d4 Q4
  D=512: d2 Q9 | d8 Q3
  D=4096(gated): d2 Q12 | d4 Q6 | d8 Q4

RUN
  small-D sweep (default, cheap):  python experiments/dsweep.py
  custom:    python experiments/dsweep.py --targets 16,64,256 --d-list 2,4 --g 1.5 --tau 0.3 --K 600
  include the 4096 ceiling (gated; only runs configs under --max-minutes):
             python experiments/dsweep.py --include-4096 --max-minutes 30

CHANGELOG
  1.1.3  parallel_features now allows n_memory=0 (Q==n_input): the minimal single-step quantum
         kernel, so the four-column matrix (incl. Col3) is available at Q=3 too. Guard -> Q>=n_input.
  1.1.2  add --four-col (P1 matrix): har_input_angles + parallel_features (n_input=3 single-step
         HAR-horizon injection, identical Hamiltonian to build_qudit) + robust_readout.four_column
         (Col1 HAR | Col2 res-raw | Col3 res-HARh | Col4 hybrid) + five-way verdict; Col3 auto-N/A
         where Q-3<1. 4-col summary + CSV schema; 3-col path unchanged when flag off.
  1.1.1  initial: matched-D enumeration, time-projection + --max-minutes gate, full-pass features
         via scheme_features, HAR-residual three-way readout, json+csv outputs, [HH:MM:SS]+XAI echo.
"""
from __future__ import annotations

__version__ = "1.1.3"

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
import perforecast_calibrate as PFC             # noqa: E402  (scheme_features, time_cell, N_INPUT)
import robust_readout as RR                     # noqa: E402
from qudit_engine import QuditReservoir, QuditParams   # noqa: E402  (parallel HAR-horizon injection)

HAR_NI = 3                                       # P1 parallel injection: one HAR horizon per input qudit

DRIFT = 1.4                                      # wall-time projections inflated like the calibrator
RUN_DIR = _HERE.parent / "runs"


def _ts(): return time.strftime("%H:%M:%S")
def log(m="", i=0): print(f"[{_ts()}] {'  '*i}{m}", flush=True)
def xai(m, i=1): log(f"XAI> {m}", i)


def enumerate_configs(targets, d_list):
    """Return [(D, d, Q)] for every d in d_list with integer Q = log_d(D) and Q > N_INPUT."""
    out = []
    for D in targets:
        for d in d_list:
            if d < 2:
                continue
            Q = round(np.log(D) / np.log(d))
            if d ** Q == D and Q > PFC.N_INPUT:
                out.append((D, d, Q))
    return out


def har_input_angles(angles, horizons=(1, 3, 12)):
    """P1 parallel injection input: for each t, the mean of the angle series over the last h months
    (h in horizons), using ONLY values at or before t -- same no-leak convention as the lag window.
    Returns (T, len(horizons)); column c is the HAR horizon-c drive for the reservoir's input qudit c."""
    angles = np.asarray(angles, float); T = len(angles)
    out = np.zeros((T, len(horizons)))
    for t in range(T):
        for c, h in enumerate(horizons):
            out[t, c] = angles[max(0, t - h + 1): t + 1].mean()
    return out


def parallel_features(d, Q, g, tau, K, seed, har_in, scored):
    """Column-3 features: build a qudit reservoir with n_input=HAR_NI (one input qudit per HAR
    horizon), inject all horizons in a SINGLE evolution step (no ESP washout), read out quantum
    features only. Identical Hamiltonian to build_qudit (J, h=g, trotter_steps=2) -- only n_input
    differs. Q-HAR_NI memory qudits; at Q==HAR_NI this is the minimal 0-memory single-step quantum
    kernel (all qudits encode a horizon, coupling mixes them). Returns (T, F), or None if Q<HAR_NI."""
    n_mem = Q - HAR_NI
    if n_mem < 0:
        return None
    p = QuditParams(n_input=HAR_NI, n_memory=n_mem, d=d, J=qcfg.ISING["J"], h=g, tau=tau,
                    trotter_steps=2, washout=qcfg.WASHOUT, K=K, seed=int(seed))
    eng = QuditReservoir(p)
    scale = 1.0 / np.pi                                       # qudit encode = Ry(x*pi), angles in [0,pi]
    probe = eng.run((har_in[scored[0]] * scale).reshape(1, HAR_NI),
                    init="zero", apply_washout=False, correlators=True)[-1]
    feats = np.zeros((har_in.shape[0], probe.shape[0]))
    for t in scored:
        feats[t] = eng.run((har_in[t] * scale).reshape(1, HAR_NI),
                           init="zero", apply_washout=False, correlators=True)[-1]
    return feats


def main():
    ap = argparse.ArgumentParser(description="Small-D efficiency sweep with HAR-residual three-way readout.")
    ap.add_argument("--targets", default="16,64,128,256,512", help="comma list of Hilbert dims D")
    ap.add_argument("--d-list", dest="d_list", default="2,4,8", help="comma list of qudit dims d")
    ap.add_argument("--g", type=float, default=1.5)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--K", type=int, default=600)
    ap.add_argument("--lags", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-minutes", dest="max_minutes", type=float, default=30.0,
                    help="skip any config whose projected full pass exceeds this")
    ap.add_argument("--include-4096", dest="include_4096", action="store_true",
                    help="add D=4096 to the ladder (still subject to --max-minutes)")
    ap.add_argument("--n-probe", dest="n_probe", type=int, default=3)
    ap.add_argument("--four-col", dest="four_col", action="store_true",
                    help="run the P1 four-column matrix (adds Col3: HAR-horizon parallel injection) "
                         "+ the five-way verdict, instead of the 3-column HAR-residual readout")
    a = ap.parse_args()

    targets = [int(x) for x in a.targets.split(",") if x.strip()]
    if a.include_4096 and 4096 not in targets:
        targets.append(4096)
    d_list = [int(x) for x in a.d_list.split(",") if x.strip()]

    log("=" * 84); log(f"SMALL-D EFFICIENCY SWEEP  v{__version__}  (HAR-residual three-way; full-test QLIKE)")
    log("=" * 84)
    log("RUN CONFIG -- Ctrl-C if wrong:", 0)
    log(f"  targets(D)={targets}  d_list={d_list}  g={a.g} tau={a.tau} K={a.K} lags={a.lags} "
        f"seed={a.seed}", 1)
    log(f"  max_minutes={a.max_minutes} (per-config gate)  N_INPUT={PFC.N_INPUT}  drift={DRIFT}x", 1)
    xai("each config is a matched Hilbert dim D=d^Q. We report HAR-alone vs reservoir-alone vs "
        "HAR+reservoir-on-residual. The reservoir only 'helps' if HAR+res beats HAR out-of-sample -- "
        "that is the honest test that the quantum part adds value over the classical HAR features.", 1)

    task = S.load_task()
    angles, y, norm = task["angles"], task["y"], task["norm"]
    T = len(y); wash = qcfg.WASHOUT
    valid = (np.arange(T) >= wash) & np.isfinite(y)
    trm = task["train"] & valid
    tem = task["test"] & valid
    har = RR.har_features(y, lags=(1, 3, 12))
    scored = np.where(trm | tem)[0]
    n_scored = len(scored)
    log(f"  task: T={T}  train={int(trm.sum())}  test={int(tem.sum())}  HAR(locked)={task['har_qlike']:.4f} "
        f"persistence={task['baselines']['persistence']:.4f}", 1)
    log("-" * 84)

    configs = enumerate_configs(targets, d_list)
    if not configs:
        log("[ERROR] no valid (D,d,Q) configs (need integer Q>N_INPUT). Check --targets/--d-list.", 1)
        return 1

    rows = []
    ks = [None, 8, 16, 24, 40]
    for (D, d, Q) in configs:
        # 1) TIME + PROJECT, then gate
        tinfo = PFC.time_cell("qudit", Q, a.g, a.tau, a.n_probe, a.K, 1, d=d, scheme="qr1")
        spf = tinfo["spf"]
        proj_min = n_scored * spf * DRIFT / 60.0
        tag = f"D={D:>5} d={d} Q={Q}"
        if proj_min > a.max_minutes:
            log(f"  {tag}: per-forecast {spf:.2f}s -> full pass ~{proj_min:.1f} min  > "
                f"{a.max_minutes:.0f} min cap  -> SKIPPED", 1)
            rows.append({"D": D, "d": d, "Q": Q, "proj_min": round(proj_min, 1), "status": "skipped_cost"})
            continue
        log(f"  {tag}: per-forecast {spf:.2f}s -> full pass ~{proj_min:.1f} min  -> running...", 1)

        # 2) full features on the scored positions only (train+test), then readout
        feats = PFC.scheme_features("qudit", Q, a.g, a.tau, a.K, 1, d, angles, a.lags, "qr1",
                                    idx=scored, seed=a.seed)
        if a.four_col:
            har_in = har_input_angles(angles, (1, 3, 12))
            par = parallel_features(d, Q, a.g, a.tau, a.K, a.seed, har_in, scored)
            fc = RR.four_column(feats, par, y, har, trm, tem, norm, qcfg.RIDGE_ALPHAS, ks, n_folds=5)
            col3 = "  N/A" if fc["q_res_har"] is None else f"{fc['q_res_har']:.4f}"
            rows.append({"D": D, "d": d, "Q": Q, "F": int(feats.shape[1]),
                         "q_har": fc["q_har"], "q_res_raw": fc["q_res_raw"],
                         "q_res_har": fc["q_res_har"], "q_hybrid": fc["q_hybrid"],
                         "hybrid_src": fc["hybrid_src"], "hybrid_helps": fc["hybrid_helps"],
                         "verdict": fc["verdict"], "mechanism": fc["mechanism"],
                         "proj_min": round(proj_min, 1), "status": "ran"})
            log(f"      HAR={fc['q_har']:.4f}  res(raw)={fc['q_res_raw']:.4f}  "
                f"res(HARh)={col3}  HAR+QRC={fc['q_hybrid']:.4f}", 1)
            log(f"      VERDICT: {fc['verdict']}", 1)
            log(f"      MECH   : {fc['mechanism']}", 1)
        else:
            three = RR.fit_har_residual(feats, y, har, trm, tem, norm, qcfg.RIDGE_ALPHAS, ks=ks, n_folds=5)
            rows.append({"D": D, "d": d, "Q": Q, "F": int(feats.shape[1]),
                         "q_har": three["q_har"], "q_res": three["q_res"], "q_har_res": three["q_har_res"],
                         "winner": three["winner"], "reservoir_helps": three["reservoir_helps"],
                         "proj_min": round(proj_min, 1), "status": "ran"})
            flag = "  <-- reservoir HELPS" if three["reservoir_helps"] else ""
            log(f"      HAR={three['q_har']:.4f}  reservoir={three['q_res']:.4f}  "
                f"HAR+res={three['q_har_res']:.4f}  winner={three['winner']}{flag}", 1)

    # 3) summary table + outputs
    log("-" * 84)
    log("SUMMARY  (full-test QLIKE; lower=better; HAR-locked=%.4f ESN=0.3080 persistence=%.4f):"
        % (task["har_qlike"], task["baselines"]["persistence"]), 0)
    if a.four_col:
        log(f"  {'D':>6} {'d':>2} {'Q':>2} {'HAR':>8} {'res(raw)':>9} {'res(HARh)':>10} "
            f"{'HAR+QRC':>8} {'helps':>6}", 1)
        for r in rows:
            if r["status"] != "ran":
                log(f"  {r['D']:>6} {r['d']:>2} {r['Q']:>2}   (skipped: projected {r['proj_min']} min)", 1)
                continue
            c3 = "   N/A" if r["q_res_har"] is None else f"{r['q_res_har']:>10.4f}"
            log(f"  {r['D']:>6} {r['d']:>2} {r['Q']:>2} {r['q_har']:>8.4f} {r['q_res_raw']:>9.4f} "
                f"{c3} {r['q_hybrid']:>8.4f} {str(r['hybrid_helps']):>6}", 1)
        log("-" * 84)
        genuine = [r for r in rows if r.get("status") == "ran" and "GENUINE" in r.get("verdict", "")]
        spoof = [r for r in rows if r.get("status") == "ran" and "SPOOFED" in r.get("verdict", "")]
        if genuine:
            log("  GENUINE quantum utility at: " +
                ", ".join(f"D={r['D']}(d{r['d']})" for r in genuine), 1)
            xai("hybrid beats HAR AND a reservoir-alone column is a real forecaster -- the honest "
                "signal to 8-seed confirm, then make the matched d-efficiency claim. Read the per-cell "
                "MECH line to say WHETHER raw lags or HAR-horizons drive it.", 1)
        if spoof:
            log("  SPOOFED (classical layer, no quantum claim) at: " +
                ", ".join(f"D={r['D']}(d{r['d']})" for r in spoof), 1)
        if not genuine and not spoof:
            log("  no cell cleared HAR with a competitive reservoir-alone -> NO_UTILITY everywhere.", 1)
            xai("the base reservoir does not add orthogonal value over HAR at these settings. Next "
                "levers (one at a time vs this same HAR floor): disorder Hamiltonian, virtual nodes.", 1)
    else:
        log(f"  {'D':>6} {'d':>2} {'Q':>2} {'HAR':>8} {'reservoir':>10} {'HAR+res':>9} {'winner':>8} {'helps':>6}", 1)
        for r in rows:
            if r["status"] != "ran":
                log(f"  {r['D']:>6} {r['d']:>2} {r['Q']:>2}   (skipped: projected {r['proj_min']} min)", 1)
                continue
            log(f"  {r['D']:>6} {r['d']:>2} {r['Q']:>2} {r['q_har']:>8.4f} {r['q_res']:>10.4f} "
                f"{r['q_har_res']:>9.4f} {r['winner']:>8} {str(r['reservoir_helps']):>6}", 1)
        helps = [r for r in rows if r.get("reservoir_helps")]
        log("-" * 84)
        if helps:
            log(f"  RESERVOIR BEATS HAR at: " +
                ", ".join(f"D={r['D']}(d{r['d']})" for r in helps), 1)
            xai("at these configs the quantum reservoir genuinely reduces HAR's out-of-sample error -- "
                "this is the honest signal to scale (more seeds, then the matched d=2-vs-d=4 efficiency "
                "claim). Where it does NOT help, the reservoir adds nothing over HAR there.", 1)
        else:
            log("  reservoir did not beat HAR at any tested D (HAR+res == HAR everywhere).", 1)
            xai("the reservoir is not adding extractable value over HAR at these settings. Next levers to "
                "test (one at a time): disorder Hamiltonian, virtual nodes, encoding -- each vs this same "
                "HAR floor.", 1)

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    jpath = RUN_DIR / f"dsweep_{stamp}.json"
    cpath = RUN_DIR / f"dsweep_{stamp}.csv"
    jpath.write_text(json.dumps({"config": vars(a), "har_locked": task["har_qlike"],
                                 "persistence": task["baselines"]["persistence"], "rows": rows},
                                indent=2), encoding="utf-8")
    if a.four_col:
        cols = ["D", "d", "Q", "F", "q_har", "q_res_raw", "q_res_har", "q_hybrid", "hybrid_src",
                "hybrid_helps", "verdict", "mechanism", "proj_min", "status"]
    else:
        cols = ["D", "d", "Q", "F", "q_har", "q_res", "q_har_res", "winner", "reservoir_helps",
                "proj_min", "status"]
    with open(cpath, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    log("=" * 84)
    log("OUTPUTS WRITTEN -- verify each exists:")
    log(f"  {jpath}", 1)
    log(f"  {cpath}", 1)
    log("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
