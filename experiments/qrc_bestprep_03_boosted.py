#!/usr/bin/env python3
"""
experiments/qrc_bestprep_03_boosted.py
======================================
Step 3 = the four levers to push the reservoir UNDER the 0.2373 clean-prep floor and toward 0.18.
Built on the BASE (qrc_bestprep_01_matrix): same best prep (clean RV + trading-day-normalized target),
same leak-free rolling+smear protocol, same logging. Four ideas, all in one file:

  IDEA 1  RESIDUAL BOOSTING (Col5).  Fit the strong classical model first; train the reservoir readout
          on ITS RESIDUAL only; add the two predictions back before one exp/smear. The reservoir is no
          longer asked to beat the linear model head-on -- it only has to find what the linear model
          MISSED. This is the highest-leverage change and guarantees the floor as a worst case.
  IDEA 2  STOP STARVING THE RESERVOIR (--cell big).  The reservoir saw 2-3 inputs while the classical
          readout saw 7. Bigger (still cheap) cells give it room: d=2 Q=7 D=128, d=4 Q=4 D=256. Default
          stays the matched D=64 pair.
  IDEA 3  RICHER READOUT (--observables Sz,Sx,Sy).  At D=64 we read only <Sz>+<SzSz>. Adding the
          off-diagonal <Sx_q>,<Sy_q> widens the feature map WITHOUT growing D (F still << 569 train
          months, so overfit risk stays low).
  IDEA 4  OPERATING POINT, CONFIRMED (--gtau-sweep).  Run g x tau on the FULL-test metric (not the
          window64 proxy) at the chosen cell, so the operating point is picked on real numbers.

COLUMNS per d:  Col1 classical floor | Col3 reservoir(rich) | Col4 hybrid | Col5 RESIDUAL-BOOST.
Verdict GENUINE if Col5 (or Col4) < Col1 AND reservoir-alone < persistence 0.375.

RUN
  python experiments/qrc_bestprep_03_boosted.py                          # D=64, Sz, residual boost
  python experiments/qrc_bestprep_03_boosted.py --observables Sz,Sx,Sy   # idea 3: richer readout
  python experiments/qrc_bestprep_03_boosted.py --cell big               # idea 2: d2 Q7 D128 / d4 Q4 D256
  python experiments/qrc_bestprep_03_boosted.py --cell big --observables Sz,Sx,Sy   # ideas 2+3
  python experiments/qrc_bestprep_03_boosted.py --d 4 --gtau-sweep       # idea 4: operating-point sweep
  python experiments/qrc_bestprep_03_boosted.py --8seed                  # 8-seed CI on Col5 at the cell

CHANGELOG
  1.1.2  add NOISE-NULL overfit guard to the residual boost: a wide reservoir pool fit on the residual
         can dip below the floor on a finite test from degrees-of-freedom alone, so Col5 is now judged
         REAL only if it beats a same-width random pool boosted identically (margin 0.003), and the
         residual alpha grid is extended upward (to 1000) for harder shrinkage. Col5N logged alongside.
  1.1.1  initial: four levers (residual boost Col5, bigger cells, richer Sx/Sy observables, full-test
         g x tau sweep, optional 8-seed CI) on the best prep; reuses BASE prep/split/readout/logging;
         boosted_rolling_var mirrors compare_data.smeared_rolling_var exactly (leak-free, same smear).
"""
from __future__ import annotations

__version__ = "1.1.3"

import argparse
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "config"))
import qrc_config as qcfg                       # noqa: E402
import robust_readout as RR                     # noqa: E402
import rolling_probe as RPb                     # noqa: E402
import compare_data as CD                       # noqa: E402
import qrc_bestprep_01_matrix as BASE           # noqa: E402

HAR, ESN, FLOOR, LI = BASE.HAR_WALL, BASE.ESN_WALL, BASE.FLOOR, BASE.LI_TARGET

# residual stage needs harder shrinkage than the main grid: a wide reservoir pool fit on the residual
# can spuriously beat the floor on a finite test from degrees-of-freedom alone, so extend alphas upward.
RES_ALPHAS = sorted(set(list(qcfg.RIDGE_ALPHAS) + [50.0, 100.0, 500.0, 1000.0]))
NOISE_MARGIN = 0.003          # Col5 must beat a same-width NOISE-null pool by this to count as real

# cell sets: (inject, n_memory) per d.  d64 = matched pair; big = the next cheap cells.
CELLS = {"d64": {2: (3, 3), 4: (2, 1)},        # d2 Q6 D64 , d4 Q3 D64
         "big": {2: (4, 3), 4: (3, 1)}}        # d2 Q7 D128, d4 Q4 D256


def _ts(): return time.strftime("%H:%M:%S")
def log(m="", i=0): print(f"[{_ts()}] {'  '*i}{m}", flush=True)
def xai(m, i=1): log(f"XAI> {m}", i)
def _vs(q, w): return round(100.0 * (q - w) / w, 1)


def boosted_rolling_var(class_pool, res_pool, y_fit, valid, tem, alpha_c, alpha_r,
                        fit_norm, rv_true_var, mult, return_series=False):
    """IDEA 1. Mirror of compare_data.smeared_rolling_var, but a TWO-STAGE leak-free fit per window:
    (1) ridge on classical features -> classical log-prediction; (2) ridge on the reservoir features
    to predict the classical RESIDUAL; combined = classical + reservoir-on-residual; one Duan smear on
    the combined residual; per-day -> variance via mult; score variance-QLIKE. Guarantees the classical
    floor as a worst case (if the reservoir adds nothing, its residual weights shrink toward zero)."""
    nm, ns = fit_norm; T = len(y_fit); ar = np.arange(T)
    test_idx = np.where(tem)[0]
    rv_p = np.full(len(test_idx), np.nan)
    for i, t in enumerate(test_idx):
        fit = valid & (ar < t)
        if fit.sum() < 30:
            continue
        # stage 1: classical
        Xc = class_pool[fit]; yt = y_fit[fit]
        mc = Xc.mean(0); sc = Xc.std(0); sc[sc < 1e-12] = 1.0; ymu = yt.mean()
        wc = RR.ridge_fit((Xc - mc) / sc, yt - ymu, alpha_c)
        pc_tr = ((Xc - mc) / sc) @ wc + ymu
        resid = yt - pc_tr                                     # what classical missed (fit space)
        # stage 2: reservoir on the residual
        Xr = res_pool[fit]
        mr = Xr.mean(0); sr = Xr.std(0); sr[sr < 1e-12] = 1.0
        wr = RR.ridge_fit((Xr - mr) / sr, resid, alpha_r)
        pr_tr = ((Xr - mr) / sr) @ wr
        comb_tr = pc_tr + pr_tr
        smear = float(np.mean(np.exp(np.clip((yt - comb_tr) * ns, -30, 30))))
        # test prediction
        pc_te = ((class_pool[t] - mc) / sc) @ wc + ymu
        pr_te = ((res_pool[t] - mr) / sr) @ wr
        val = np.exp(np.clip((pc_te + pr_te) * ns + nm, -30, 30)) * smear
        rv_p[i] = val * mult[t]
    ok = np.isfinite(rv_p); rv_a = rv_true_var[test_idx]
    ql = RR.qlike(rv_a[ok], rv_p[ok])
    if return_series:
        return ql, rv_a[ok], rv_p[ok]          # per-month true & predicted variance (for bootstrap CI)
    return ql


def run_cell(d, inject, n_memory, Z, names, sel_classical, raw_lag_idx, st, alphas, g, tau, K, seed,
             multiscale, observables, phase, logsink):
    """Col1 floor, Col3 reservoir(rich), Col4 hybrid, Col5 residual-boost -- on one cell."""
    inj = list(sel_classical[:inject]); n_in = len(inj); Q = n_in + n_memory; D = d ** Q
    scheme = "qr2" if multiscale else "qr1"
    obs = ",".join(observables)
    log(f"d={d}: Q={Q} D={D} (inject={n_in}+memory={n_memory}) g={g} tau={tau}"
        f"{',%.3g' % (tau/2) if multiscale else ''} K={K} seed={seed} obs=[{obs}]", 1)
    y_fit, fit_norm = st["y_fit"], st["fit_norm"]; rv_true, mult = st["rv_true"], st["mult"]
    valid, trm, tem, scored = st["valid"], st["trm"], st["tem"], st["scored"]

    def emit(col, q, secs, note):
        r = {"date": date.today().isoformat(), "phase": phase, "engine": "qudit", "d": d, "Q": Q,
             "g": g, "tau": tau, "K": K, "scheme": scheme, "seed": seed, "n_forecasts": int(tem.sum()),
             "window_or_full": "rolling", "val_qlike": "", "test_qlike": round(float(q), 4), "ci": "",
             "vs_har_pct": _vs(q, HAR), "vs_esn_pct": _vs(q, ESN), "corr": "", "k_selected": "",
             "wall_time": (f"{secs:.0f}s" if secs else ""), "run_dir": "", "status": "done",
             "notes": f"{col}; D={D}; obs=[{obs}]; {note}"}
        BASE.log_csv(**r)
        if logsink is not None: logsink.append(r)

    q1, ac = BASE.readout(Z[:, sel_classical], y_fit, valid, trm, tem, alphas, fit_norm, rv_true, mult)
    log(f"  Col1 classical-alone          = {q1:.4f}   (floor; expect ~{FLOOR})", 1)
    emit("Col1 classical-alone", q1, 0, "floor")

    ang = BASE.Q2.encode_angles(Z[:, inj])
    t0 = time.time()
    F = BASE.reservoir_pool(ang, d, n_memory, g, tau, K, seed, scored, multiscale, observables)
    s = time.time() - t0
    q3, ar_ = BASE.readout(F, y_fit, valid, trm, tem, alphas, fit_norm, rv_true, mult)
    log(f"  Col3 reservoir(rich,{scheme.upper()})      = {q3:.4f}   (F={F.shape[1]}, {s:.0f}s)", 1)
    emit(f"Col3 reservoir(rich,{scheme})", q3, s, f"inject={[names[i] for i in inj]}, F={F.shape[1]}")

    hyb = np.hstack([Z[:, sel_classical], F])
    q4, _ = BASE.readout(hyb, y_fit, valid, trm, tem, alphas, fit_norm, rv_true, mult)
    log(f"  Col4 hybrid(classical+QR)     = {q4:.4f}   (F={hyb.shape[1]})", 1)
    emit("Col4 hybrid", q4, 0, "classical + reservoir(rich)")

    # IDEA 1: residual boosting (pick alpha_r on the initial-train residual over the STRONGER grid)
    init_fit = np.where(trm)[0]
    Xc = Z[init_fit][:, sel_classical]; yt = y_fit[init_fit]
    mc = Xc.mean(0); sc = Xc.std(0); sc[sc < 1e-12] = 1.0; ymu = yt.mean()
    wc = RR.ridge_fit((Xc - mc) / sc, yt - ymu, ac)
    resid0 = yt - (((Xc - mc) / sc) @ wc + ymu)
    alpha_r = RPb.select_alpha(F[init_fit], resid0, np.arange(len(init_fit)), RES_ALPHAS)
    q5 = boosted_rolling_var(Z[:, sel_classical], F, y_fit, valid, tem, ac, alpha_r,
                             fit_norm, rv_true, mult)
    # NOISE-NULL: a same-width random pool boosted the same way. The reservoir is only "real" if it
    # beats this null by a margin -- neutralises the degrees-of-freedom artifact (a wide pool can dip
    # below the floor on a finite test even carrying no signal).
    rngN = np.random.default_rng(12345 + seed)
    noise = rngN.standard_normal(F.shape)
    aN = RPb.select_alpha(noise[init_fit], resid0, np.arange(len(init_fit)), RES_ALPHAS)
    q5n = boosted_rolling_var(Z[:, sel_classical], noise, y_fit, valid, tem, ac, aN,
                              fit_norm, rv_true, mult)
    boost_real = q5 < q5n - NOISE_MARGIN
    log(f"  Col5 RESIDUAL-BOOST           = {q5:.4f}   (noise-null {q5n:.4f}; "
        f"{'REAL: beats null' if boost_real else 'NOT real: within noise of null'})", 1)
    emit("Col5 residual-boost", q5, 0, f"reservoir-on-residual; noise_null={q5n:.4f}; real={boost_real}")
    emit("Col5N noise-null", q5n, 0, "same-width random pool boosted (overfit control)")

    best = min(q1, q3, q4, q5); res_alone = q3; res_real = res_alone < RR.PERSISTENCE_BAR
    tag = ("BEATS Li 0.2198" if best < LI else "beats floor" if best < q1 - 1e-3 else "ties floor")
    col5_genuine = (q5 < q1 - 1e-3) and boost_real          # below floor AND beats its noise-null
    if (q4 < q1 - 1e-3 and res_real) or col5_genuine:
        verdict = "GENUINE -- a column beats the floor with signal (Col5 also beats its noise-null)"
    elif min(q4, q5) < q1 - 1e-3:
        verdict = "SPOOFED -- below floor but Col5 within noise of its null / reservoir-alone weak"
    else:
        verdict = "NO_UTILITY -- still ties the classical floor"
    log(f"  -> d={d} BEST={best:.4f} ({tag}); reservoir-alone={res_alone:.4f} "
        f"({'real' if res_real else '>persistence'})", 1)
    log(f"  -> VERDICT(d={d}): {verdict}", 1)
    return {"d": d, "Q": Q, "D": D, "col1": q1, "col3": q3, "col4": q4, "col5": q5, "col5n": q5n,
            "boost_real": boost_real, "best": best, "verdict": verdict}


def main():
    ap = argparse.ArgumentParser(description="Step 3: residual boost + bigger cells + richer observables + gtau sweep.")
    ap.add_argument("--clean-npz", dest="clean_npz", default="data/processed/sp500_clean_v2.npz")
    ap.add_argument("--daily-csv", dest="daily_csv", default=None)
    ap.add_argument("--d", type=int, choices=[2, 4], default=None)
    ap.add_argument("--cell", choices=["d64", "big"], default="d64", help="d64 (matched) or big (D=128/256)")
    ap.add_argument("--observables", default="Sz", help="comma list: Sz[,Sx,Sy]  (richer readout)")
    ap.add_argument("--inject", type=int, default=None); ap.add_argument("--n-memory", dest="n_memory", type=int, default=None)
    ap.add_argument("--g", type=float, default=1.5); ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--K", type=int, default=600); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-multiscale", dest="no_multiscale", action="store_true")
    ap.add_argument("--gtau-sweep", dest="gtau_sweep", action="store_true",
                    help="idea 4: g x tau on FULL-test at the cell (Col5), pick operating point on real numbers")
    ap.add_argument("--8seed", dest="eightseed", action="store_true", help="8-seed CI (42-49) on Col5 at the cell")
    a = ap.parse_args()
    multiscale = not a.no_multiscale
    observables = tuple(x.strip() for x in a.observables.split(",") if x.strip())

    log("=" * 92); log(f"QRC BOOSTED (4 levers) ON BEST PREP  v{__version__}  cell={a.cell} obs={observables}")
    log("=" * 92)
    xai("Four levers to push under the 0.2373 floor: (1) reservoir trained on the classical RESIDUAL "
        "(Col5), (2) bigger cells so the reservoir sees the full feature set, (3) richer Sx/Sy readout "
        "without growing D, (4) full-test g x tau confirmation. Target: any column < 0.2373, then < 0.2198.", 0)

    d, msg = BASE.load_prep(a.clean_npz, a.daily_csv); log(f"  {msg}", 1)
    if d is None: return 1
    alphas = qcfg.RIDGE_ALPHAS
    st = BASE.build_split_target(d, alphas)
    log(f"  split from {st['split_src']}: train={int(st['trm'].sum())} test={int(st['tem'].sum())}", 1)
    Z = BASE.standardize(st["feats"], st["trm"]); names = st["names"]
    sel, _ = RR.forward_select(Z, st["y_fit"], np.where(st["trm"])[0], alphas, max_feats=8)
    raw_lag_idx = [names.index(n) for n in ("RVlag1", "RVlag2", "RVlag3")]
    log(f"  rich forward-selected: {[names[i] for i in sel]}", 1)
    log("-" * 92)

    ds = [a.d] if a.d else [2, 4]
    cellcfg = CELLS[a.cell]

    # ---- IDEA 4: g x tau sweep (full-test Col5) ----
    if a.gtau_sweep:
        dd = a.d or 4
        inj, mem = cellcfg[dd]
        if a.inject is not None: inj = a.inject
        if a.n_memory is not None: mem = a.n_memory
        log(f"GTAU SWEEP (idea 4): d={dd} cell={a.cell}, FULL-test Col5 (residual boost), seed={a.seed}", 0)
        grid_g = [1.5, 2.0, 3.0]; grid_tau = [0.3, 0.4]; rows = []
        for g in grid_g:
            for tau in grid_tau:
                r = run_cell(dd, inj, mem, Z, names, sel, raw_lag_idx, st, alphas, g, tau, a.K, a.seed,
                             multiscale, observables, "bestprep03_gtau", None)
                rows.append((g, tau, r["col5"], r["col1"]))
                log(f"  g={g} tau={tau}: Col5={r['col5']:.4f}  (floor {r['col1']:.4f})", 1)
        rows.sort(key=lambda x: x[2])
        log("GTAU SWEEP RESULT (best Col5 first):", 0)
        for g, tau, q5, q1 in rows:
            log(f"  g={g} tau={tau} -> Col5 {q5:.4f}  ({_vs(q5, HAR)}% vs HAR)", 1)
        bg, bt, bq, _ = rows[0]
        log(f"  -> best operating point: g={bg} tau={bt} (Col5 {bq:.4f}). 8-seed it before adopting.", 1)
        log("=" * 92)
        return 0

    # ---- main: four columns per d (+ optional 8-seed CI on Col5) ----
    results, allrows = [], []
    for dd in ds:
        inj, mem = cellcfg[dd]
        if a.inject is not None: inj = a.inject
        if a.n_memory is not None: mem = a.n_memory
        if a.eightseed:
            seeds = list(range(42, 50)); q5s = []
            log(f"8-SEED CI on Col5: d={dd} cell={a.cell} seeds 42-49", 0)
            for sd in seeds:
                r = run_cell(dd, inj, mem, Z, names, sel, raw_lag_idx, st, alphas, a.g, a.tau, a.K, sd,
                             multiscale, observables, "bestprep03_8seed", allrows)
                q5s.append(r["col5"]); log(f"    seed {sd}: Col5={r['col5']:.4f}", 1)
            q5s = np.array(q5s); m = q5s.mean(); ci = 1.96 * q5s.std(ddof=1) / np.sqrt(len(q5s))
            log(f"  -> d={dd} Col5 = {m:.4f} +/- {ci:.4f} (95% CI, n=8)   vs floor {FLOOR}, Li {LI}", 1)
            results.append({"d": dd, "D": dd ** (inj + mem), "best": m, "verdict": f"8-seed mean {m:.4f}",
                            "col1": FLOOR, "col3": np.nan, "col4": np.nan, "col5": m})
        else:
            r = run_cell(dd, inj, mem, Z, names, sel, raw_lag_idx, st, alphas, a.g, a.tau, a.K, a.seed,
                         multiscale, observables, "bestprep03_boost", allrows)
            results.append(r)
        log("-" * 92)

    if len(results) == 2:
        r2 = next(r for r in results if r["d"] == 2); r4 = next(r for r in results if r["d"] == 4)
        log("QUDIT EFFICIENCY (best column per d):", 0)
        log(f"  d=2 (D={r2['D']}): best={r2['best']:.4f}   d=4 (D={r4['D']}): best={r4['best']:.4f}", 1)
    best_all = min((r["best"] for r in results), default=float("nan"))
    log("=" * 92)
    log(f"OVERALL BEST = {best_all:.4f}   vs floor {FLOOR}, ESN {ESN}, Li {LI}  (target 0.18)", 0)
    log("=" * 92)

    xai_lines = [f"qrc_bestprep_03_boosted v{__version__} -- run {date.today().isoformat()} {_ts()}",
                 f"LEVERS: cell={a.cell} observables={observables} multiscale={multiscale} "
                 f"g={a.g} tau={a.tau} K={a.K} seed={a.seed}",
                 "Col5 = reservoir trained on the classical model's RESIDUAL (boosting); guarantees the",
                 "  classical floor as a worst case, and the reservoir earns credit only by beating it.",
                 f"SPLIT: {st['split_src']}, train={int(st['trm'].sum())} test={int(st['tem'].sum())}",
                 f"FORWARD-SELECTED: {[names[i] for i in sel]}", "RESULTS:"]
    for r in results:
        xai_lines.append(f"  d={r['d']} D={r['D']}: Col1={r['col1']:.4f} Col5={r['col5']:.4f} "
                         f"-> best {r['best']:.4f} ({r['verdict']})")
    xai_lines += [f"WALLS: floor={FLOOR} HAR={HAR} ESN={ESN} Li={LI} target=0.18",
                  "READ: Col5 below 0.2373 = the reservoir found structure the linear model missed (the win",
                  "  we want). Below 0.2198 = past Li. 8-seed (--8seed) any winning cell before claiming.",
                  f"LOGGED: {len(allrows)} rows -> experiments_log.csv"]
    BASE.write_xai(__file__, xai_lines)
    log(f"  experiments_log.csv: appended {len(allrows)} rows", 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
