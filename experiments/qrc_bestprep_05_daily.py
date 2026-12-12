#!/usr/bin/env python3
"""
experiments/qrc_bestprep_05_daily.py
====================================
Lever #1 -- the DAILY-STREAM RESERVOIR. The ensemble result showed monthly RV->RV is essentially
linear (ColE worse than the floor), so feature-richness on 3 MONTHLY lags cannot add the missing
~0.04. This feeds the reservoir the DAILY path instead: for each forecast month, the trailing L
trading days' SIGNED returns (v3 daily_ret) are injected step-by-step (per-step reset = fading memory
over DAYS), and a month-end measurement feeds the same robust readout + residual-boost + noise-null.
The reservoir's edge is memory across the recent path -- exactly what monthly aggregation throws away.

Built on BASE (qrc_bestprep_01) + step-3 boost/noise-null + step-4 ensemble helpers, on v3
(sp500_clean_v3.npz, which adds daily_ret). Target unchanged: next-month RV, rolling, Duan-smeared.

THE DECISIVE COLUMN is ColDS (daily-stream alone): if it drops BELOW the 0.2373 floor, the reservoir
found intra-month structure the monthly model cannot see -- the real path to 0.21 -> 0.18. If it ties
the floor, even the daily path is near-linear at this horizon (an honest, publishable negative).

COLUMNS per (d, L, R) cell:
  Col1    classical-alone        the floor (must reproduce ~0.2373 -- harness check)
  ColDS   daily-stream-alone     reservoir on the daily path -> linear readout  (THE key number)
  ColDSB  daily-stream boost     reservoir trained on the classical residual (headline)
  ColN    noise-null             same-width random pool, boosted identically
  Verdict GENUINE only if ColDSB < floor AND ColDSB < ColN - margin AND ColDS < persistence 0.375.

GRID (locked from the daily-stream timing probe; single-reservoir scout is minutes-range):
  default scout: d in {2,4} x L in {22,44}, R=1 (single), g=1.5, seed 42  (~26 min)
  --R N (ensemble, random couplings), --g-sweep {1.0,1.5,2.0}, --8seed (gated; prints projected wall)

RUN
  python experiments/qrc_bestprep_05_daily.py                          # scout (R=1, L in {22,44}, d in {2,4})
  python experiments/qrc_bestprep_05_daily.py --d 2 --windows 44       # one cell
  python experiments/qrc_bestprep_05_daily.py --d 2 --windows 44 --g-sweep
  python experiments/qrc_bestprep_05_daily.py --d 2 --windows 44 --R 5      # ensemble of daily members
  python experiments/qrc_bestprep_05_daily.py --d 2 --windows 44 --R 5 --8seed   # CI (gated)
  python experiments/qrc_bestprep_05_daily.py --resume                 # skip finished (d,L,R,seed) units

CHANGELOG
  1.1.3  fix OVERALL summary: omit "best ColDS" when ColDS not tracked (8-seed path) instead of
         printing the 9.0000 sentinel.
  1.1.2  extract score_daily_columns(Z,sel,st,alphas,Fd,months,seed) from run_cell so the LOCAL
         run and the CLOUD QLIKE (cloud_qrc.daily_qlike) share identical readout+boost+noise-null.
  1.1.1  initial: daily-stream reservoir on v3 (trailing-L-day signed-return injection); Col1/ColDS/
         ColDSB/ColN + verdict; optional random-coupling ensemble (reuses step-4); residual-boost +
         noise-null (step-3); per-run artifacts + JSONL ledger (--resume/--force); experiments_log rows.
"""
from __future__ import annotations

__version__ = "1.1.4"

import argparse
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "config"))
sys.path.insert(0, str(_HERE.parent / "reservoir"))
import qrc_config as qcfg                       # noqa: E402
import robust_readout as RR                     # noqa: E402
import rolling_probe as RPb                     # noqa: E402
import qr2_rolling as Q2                         # noqa: E402  (encode_angles)
import qrc_bestprep_01_matrix as BASE           # noqa: E402
import qrc_bestprep_03_boosted as B3            # noqa: E402  (boosted_rolling_var, RES_ALPHAS, NOISE_MARGIN)
import qrc_bestprep_04_ensemble as B4           # noqa: E402  (member_seeds, ledger_*, write_run_dir, RUNS_DIR)

HAR, ESN, FLOOR, LI = BASE.HAR_WALL, BASE.ESN_WALL, BASE.FLOOR, BASE.LI_TARGET
CELL = {2: 6, 4: 3}                              # Q for D=64 (d=2 Q6, d=4 Q3)
N_INPUT = qcfg.N_INPUT
RUNS_DIR = B4.RUNS_DIR


def _ts(): return time.strftime("%H:%M:%S")
def log(m="", i=0): print(f"[{_ts()}] {'  '*i}{m}", flush=True)
def xai(m, i=1): log(f"XAI> {m}", i)
def _vs(q, w): return round(100.0 * (q - w) / w, 1)


def load_daily(npz_path):
    """v3 npz -> flat signed daily returns + per-month end indices (leak-free month boundaries)."""
    z = np.load(npz_path, allow_pickle=True)
    if "daily_ret" not in z.files:
        return None, None, None, "npz has no daily_ret -- rebuild: prep_data.py --v3"
    dr = z["daily_ret"]; nd = z["n_days"].astype(int); T = dr.shape[0]
    flat, month_end = [], np.zeros(T, dtype=int)
    for t in range(T):
        row = dr[t][np.isfinite(dr[t])]
        flat.extend(row.tolist()); month_end[t] = len(flat)
    return np.asarray(flat, float), month_end, T, f"v3 daily stream: {T} months, {len(flat)} daily returns"


def daily_member(flat_std, month_end, T, d, n_memory, g, tau, K, seed, L, coupling_disorder, coupling_seed):
    """One daily-stream reservoir -> (T, F) month-end features. Row t from the trailing-L-day window
    ending at month t (leak-free). Months without L history (month_end<L) stay zero -> excluded by mask."""
    from qudit_engine import QuditReservoir, QuditParams
    p = QuditParams(n_input=N_INPUT, n_memory=n_memory, d=d, J=qcfg.ISING["J"], h=g, tau=tau,
                    trotter_steps=2, washout=qcfg.WASHOUT, K=K, seed=int(seed),
                    coupling_disorder=coupling_disorder, coupling_seed=coupling_seed)
    eng = QuditReservoir(p); scale = 1.0 / np.pi

    def window(t):
        me = month_end[t]
        a = Q2.encode_angles(flat_std[me - L:me]).reshape(L, 1)
        return np.repeat(a, N_INPUT, axis=1) * scale            # (L, n_input) redundant scalar encode

    months = [t for t in range(T) if month_end[t] >= L]
    F = eng.run(window(months[0]), init="zero", apply_washout=False, correlators=True)[-1].shape[0]
    feats = np.zeros((T, F))
    for t in months:
        feats[t] = eng.run(window(t), init="zero", apply_washout=False, correlators=True)[-1]
    return feats, np.array(months)


def daily_features(flat_std, month_end, T, d, n_memory, g, tau, K, seed, L, R):
    """R daily members (random couplings if R>1) concatenated. R=1 -> single uniform-coupling reservoir."""
    if R == 1:
        F, months = daily_member(flat_std, month_end, T, d, n_memory, g, tau, K, seed, L,
                                  coupling_disorder=False, coupling_seed=None)
        return F, months
    blocks, months = [], None
    for cs in B4.member_seeds(seed, R):
        Fm, months = daily_member(flat_std, month_end, T, d, n_memory, g, tau, K, seed, L,
                                   coupling_disorder=True, coupling_seed=cs)
        blocks.append(Fm)
    return np.hstack(blocks), months


def score_daily_columns(Z, sel, st, alphas, Fd, months, seed, return_series=False):
    """Given a daily feature matrix Fd (T,F) and the months it covers, compute Col1/ColDS/ColDSB/ColN
    with the SAME readout + residual-boost + noise-null. Shared by the LOCAL run_cell and the CLOUD
    QLIKE (cloud_qrc.daily_qlike), so local and cloud are apples-to-apples by construction."""
    y_fit, fit_norm = st["y_fit"], st["fit_norm"]; rv_true, mult = st["rv_true"], st["mult"]
    valid, trm, tem = st["valid"], st["trm"], st["tem"]
    T = Z.shape[0]
    has = np.zeros(T, bool); has[np.asarray(months, int)] = True
    v = valid & has; trv = trm & has; tev = tem & has
    q1, ac = BASE.readout(Z[:, sel], y_fit, valid, trm, tem, alphas, fit_norm, rv_true, mult)
    qDS, _ = BASE.readout(Fd, y_fit, v, trv, tev, alphas, fit_norm, rv_true, mult)
    init = np.where(trv)[0]
    Xc = Z[init][:, sel]; yt = y_fit[init]
    mc = Xc.mean(0); sc = Xc.std(0); sc[sc < 1e-12] = 1.0; ymu = yt.mean()
    wc = RR.ridge_fit((Xc - mc) / sc, yt - ymu, ac); resid0 = yt - (((Xc - mc) / sc) @ wc + ymu)
    aD = RPb.select_alpha(Fd[init], resid0, np.arange(len(init)), B3.RES_ALPHAS)
    if return_series:
        qDSB, dsb_true, dsb_pred = B3.boosted_rolling_var(Z[:, sel], Fd, y_fit, v, tev, ac, aD,
                                                          fit_norm, rv_true, mult, return_series=True)
    else:
        qDSB = B3.boosted_rolling_var(Z[:, sel], Fd, y_fit, v, tev, ac, aD, fit_norm, rv_true, mult)
        dsb_true = dsb_pred = None
    noise = np.random.default_rng(909 + seed).standard_normal(Fd.shape)
    aN = RPb.select_alpha(noise[init], resid0, np.arange(len(init)), B3.RES_ALPHAS)
    qN = B3.boosted_rolling_var(Z[:, sel], noise, y_fit, v, tev, ac, aN, fit_norm, rv_true, mult)
    return {"col1": q1, "colDS": qDS, "colDSB": qDSB, "colN": qN,
            "boost_real": bool(qDSB < qN - B3.NOISE_MARGIN), "ac": ac,
            "n_train": int(trv.sum()), "n_test": int(tev.sum()), "F": int(Fd.shape[1]),
            "colDSB_true": dsb_true, "colDSB_pred": dsb_pred}


def run_cell(d, L, R, Z, names, sel, st, alphas, flat_std, month_end, T, g, tau, K, seed, logsink):
    """One (d, L, R) daily-stream cell: Col1 / ColDS / ColDSB / ColN + verdict, logged + artifacts."""
    Q = CELL[d]; n_memory = Q - N_INPUT; D = d ** Q
    cell_tag = f"bestprep05_d{d}_L{L}_R{R}_seed{seed}"
    log(f"d={d} L={L} R={R}: Q={Q} D={D} (n_input={N_INPUT}+mem={n_memory}) g={g} tau={tau} K={K} seed={seed}", 1)

    def emit(col, q, secs, note):
        r = {"date": date.today().isoformat(), "phase": "bestprep05_daily", "engine": "qudit-daily",
             "d": d, "Q": Q, "g": g, "tau": tau, "K": K, "scheme": f"daily-L{L}-R{R}", "seed": seed,
             "n_forecasts": int(st["tem"].sum()), "window_or_full": "rolling", "val_qlike": "",
             "test_qlike": round(float(q), 4), "ci": "", "vs_har_pct": _vs(q, HAR),
             "vs_esn_pct": _vs(q, ESN), "corr": "", "k_selected": f"L={L},R={R}",
             "wall_time": (f"{secs:.0f}s" if secs else ""), "run_dir": cell_tag, "status": "done",
             "notes": f"{col}; D={D}; {note}"}
        BASE.log_csv(**r)
        if logsink is not None:
            logsink.append(r)

    t0 = time.time()
    Fd, months = daily_features(flat_std, month_end, T, d, n_memory, g, tau, K, seed, L, R)
    secs = time.time() - t0
    sc = score_daily_columns(Z, sel, st, alphas, Fd, months, seed)
    q1, qDS, qDSB, qN = sc["col1"], sc["colDS"], sc["colDSB"], sc["colN"]
    log(f"  Col1 classical-alone          = {q1:.4f}   (floor; expect ~{FLOOR})", 1)
    emit("Col1 classical-alone", q1, 0, "floor")
    below = "BELOW floor -- intra-month SIGNAL!" if qDS < FLOOR - 1e-3 else "ties/above floor"
    log(f"  ColDS daily-stream-alone      = {qDS:.4f}   (F={sc['F']}, {secs:.0f}s) -> {below}", 1)
    emit("ColDS daily-stream-alone", qDS, secs, f"F={sc['F']}; {below}")
    log(f"  ColDSB daily-stream BOOST     = {qDSB:.4f}   (noise-null {qN:.4f}; "
        f"{'REAL: beats null' if sc['boost_real'] else 'NOT real: within noise of null'})", 1)
    emit("ColDSB daily-stream-boost", qDSB, 0, f"noise_null={qN:.4f}; real={sc['boost_real']}")
    emit("ColN noise-null", qN, 0, "same-width random pool boosted")

    best = min(q1, qDS, qDSB); ds_real = qDS < RR.PERSISTENCE_BAR
    genuine = (qDSB < q1 - 1e-3) and sc["boost_real"] and ds_real
    tag = ("BEATS Li 0.2198" if best < LI else "beats floor" if best < q1 - 1e-3 else "ties floor")
    verdict = ("GENUINE -- daily stream beats the floor with signal (and its noise-null)" if genuine
               else "PARTIAL -- below floor but within noise of null" if qDSB < q1 - 1e-3
               else "NO_UTILITY -- daily stream still ties the classical floor")
    log(f"  -> d={d} L={L} R={R} BEST={best:.4f} ({tag}); ColDS={qDS:.4f} "
        f"({'real' if ds_real else '>persistence'})", 1)
    log(f"  -> VERDICT: {verdict}", 1)

    payload = {"d": d, "L": L, "R": R, "Q": Q, "D": D, "g": g, "tau": tau, "K": K, "seed": seed,
               "F": sc["F"], "col1": q1, "colDS": qDS, "colDSB": qDSB, "colN": qN,
               "boost_real": sc["boost_real"], "best": best, "verdict": verdict,
               "floor": FLOOR, "har": HAR, "esn": ESN, "li": LI}
    B4.write_run_dir(RUNS_DIR / cell_tag, payload,
                     [("Col1 floor", q1), ("ColDS daily", qDS), ("ColDSB boost", qDSB), ("ColN null", qN)])
    return payload


def main():
    ap = argparse.ArgumentParser(description="Daily-stream reservoir on v3 (lever #1).")
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    ap.add_argument("--daily-csv", dest="daily_csv", default=None)
    ap.add_argument("--d", type=int, choices=[2, 4], default=None)
    ap.add_argument("--windows", default="22,44", help="trailing daily-window lengths L")
    ap.add_argument("--R", type=int, default=1, help="ensemble size (1=single reservoir; >1 random couplings)")
    ap.add_argument("--g", type=float, default=1.5); ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--K", type=int, default=600); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--g-sweep", dest="g_sweep", action="store_true", help="sweep g in {1.0,1.5,2.0}")
    ap.add_argument("--8seed", dest="eightseed", action="store_true", help="seeds 42-49 on ColDSB (gated)")
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    windows = [int(x) for x in a.windows.split(",") if x.strip()]
    gs = [1.0, 1.5, 2.0] if a.g_sweep else [a.g]

    log("=" * 92); log(f"QRC DAILY-STREAM RESERVOIR (lever #1)  v{__version__}  "
                        f"windows={windows} R={a.R} {'g-sweep' if a.g_sweep else f'g={a.g}'}")
    log("=" * 92)
    xai("Feeds the reservoir the DAILY path (trailing L days, signed returns, per-step reset) instead "
        "of 3 monthly lags. ColDS below 0.2373 = intra-month signal the monthly model cannot see. "
        "Then boost + noise-null, then 8-seed. This is the reservoir's natural home.", 0)

    # data: monthly (BASE) + daily stream (v3)
    d, msg = BASE.load_prep(a.v3_npz, a.daily_csv); log(f"  {msg}", 1)
    if d is None: return 1
    alphas = qcfg.RIDGE_ALPHAS
    st = BASE.build_split_target(d, alphas)
    Z = BASE.standardize(st["feats"], st["trm"]); names = st["names"]
    sel, _ = RR.forward_select(Z, st["y_fit"], np.where(st["trm"])[0], alphas, max_feats=8)
    flat, month_end, T, dmsg = load_daily(a.v3_npz); log(f"  {dmsg}", 1)
    if flat is None:
        log("  Build v3 first: python experiments/prep_data.py --daily-csv <csv> --write --v3", 1); return 1
    train_cut = month_end[min(int(st["trm"].sum()) + qcfg.WASHOUT, T - 1)]
    mu = float(flat[:train_cut].mean()); sd = float(flat[:train_cut].std()) or 1.0
    flat_std = (flat - mu) / sd
    log(f"  daily returns standardized on train (mu={mu:.4f}, sd={sd:.4f}); split train={int(st['trm'].sum())} "
        f"test={int(st['tem'].sum())}", 1)

    ds = [a.d] if a.d else [2, 4]
    Rs = [a.R]
    ledger = RUNS_DIR / "bestprep05_ledger.jsonl"; allrows, results = [], []

    # wall-time courtesy note for the heavier opt-in combos
    if a.eightseed or a.R > 1 or len(windows) * len(ds) * len(gs) > 4:
        log("  NOTE: ensemble/8-seed/g-sweep combos are heavier -- see the timing probe; single-seed "
            "single-reservoir scout is ~26 min. 8-seed is ~8x.", 1)
    log("-" * 92)

    for dd in ds:
        for L in windows:
            for g in gs:
                if a.eightseed:
                    seeds = list(range(42, 50)); q5 = []
                    log(f"8-SEED CI on ColDSB: d={dd} L={L} R={a.R} g={g} seeds 42-49 (gated)", 0)
                    for sd_ in seeds:
                        key = f"d{dd}_L{L}_R{a.R}_g{g}_seed{sd_}"
                        if a.resume and not a.force and B4.ledger_done(ledger, key):
                            log(f"  [resume] skip {key}", 1); continue
                        p = run_cell(dd, L, a.R, Z, names, sel, st, alphas, flat_std, month_end, T,
                                     g, a.tau, a.K, sd_, allrows)
                        q5.append(p["colDSB"]); B4.ledger_append(ledger, {"key": key, "colDSB": p["colDSB"]})
                    if q5:
                        q5 = np.array(q5); m = q5.mean()
                        ci = 1.96 * q5.std(ddof=1) / np.sqrt(len(q5)) if len(q5) > 1 else 0.0
                        log(f"  -> d={dd} L={L} R={a.R} g={g} ColDSB = {m:.4f} +/- {ci:.4f} "
                            f"(95% CI, n={len(q5)})  vs floor {FLOOR}, Li {LI}", 1)
                        results.append({"d": dd, "L": L, "R": a.R, "g": g, "D": dd ** CELL[dd],
                                        "colDSB": m, "best": m, "verdict": f"8-seed {m:.4f}"})
                else:
                    key = f"d{dd}_L{L}_R{a.R}_g{g}_seed{a.seed}"
                    if a.resume and not a.force and B4.ledger_done(ledger, key):
                        log(f"[resume] skip {key}", 0); continue
                    p = run_cell(dd, L, a.R, Z, names, sel, st, alphas, flat_std, month_end, T,
                                 g, a.tau, a.K, a.seed, allrows)
                    p["L"] = L; p["g"] = g
                    B4.ledger_append(ledger, {"key": key, "colDS": p["colDS"], "colDSB": p["colDSB"]})
                    results.append(p)
                log("-" * 92)

    if results:
        log("DAILY-STREAM SUMMARY (sorted by ColDSB):", 0)
        for r in sorted(results, key=lambda x: x.get("colDSB", x["best"])):
            ds_s = f" ColDS={r['colDS']:.4f}" if "colDS" in r else ""
            log(f"  d={r['d']} L={r['L']} R={r['R']} g={r.get('g','-')} D={r['D']}: "
                f"ColDSB={r.get('colDSB', r['best']):.4f}{ds_s}  ({_vs(r.get('colDSB', r['best']), HAR)}% vs HAR)", 1)
        ds_vals = [r["colDS"] for r in results if "colDS" in r]
        best_ds = min(ds_vals) if ds_vals else None
        best_all = min(r.get("colDSB", r["best"]) for r in results)
        log("=" * 92)
        ds_txt = f"best ColDS (daily-alone) = {best_ds:.4f}; " if best_ds is not None else ""
        log(f"OVERALL: {ds_txt}best ColDSB (boost) = {best_all:.4f}   "
            f"vs floor {FLOOR}, ESN {ESN}, Li {LI}  (target 0.18)", 0)
        if best_ds is not None and best_ds < FLOOR - 1e-3:
            log("  -> DAILY STREAM BEAT THE FLOOR ALONE. Intra-month signal is real. g-sweep + ensemble "
                "the winner, then 8-seed. This is the path to 0.21 -> 0.18.", 1)
        elif best_all < FLOOR - 1e-3:
            log("  -> Daily-stream boost dips below floor. Confirm vs noise-null + g-sweep, then 8-seed.", 1)
        else:
            log("  -> Daily stream ties the floor. Try larger L / g-sweep / ensemble; if still flat, the "
                "honest lever is #2/#3 readout (realized measures + macro). A rigorous negative either way.", 1)
        log("=" * 92)

    xai_lines = [f"qrc_bestprep_05_daily v{__version__} -- run {date.today().isoformat()} {_ts()}",
                 "WHAT: daily-stream reservoir. Trailing-L-day signed returns injected step-by-step",
                 "  (per-step reset) into the reservoir; month-end features -> boost + noise-null.",
                 f"GRID: d={ds} windows={windows} R={a.R} g={gs} seed={a.seed} on v3 daily_ret", "RESULTS:"]
    for r in results:
        xai_lines.append(f"  d={r['d']} L={r.get('L','?')} R={r['R']} g={r.get('g','?')}: "
                         f"ColDS={r.get('colDS','?')} ColDSB={r.get('colDSB', r['best']):.4f} -> {r.get('verdict','')}")
    xai_lines += [f"WALLS: floor={FLOOR} HAR={HAR} ESN={ESN} Li={LI} target=0.18",
                  "READ: ColDS below 0.2373 = the reservoir extracted intra-month structure the monthly",
                  "  model cannot; that is the signal worth ensembling + 8-seeding. Else an honest negative.",
                  f"ARTIFACTS: runs/bestprep05_*; ledger {ledger.name}; experiments_log.csv phase=bestprep05_daily"]
    BASE.write_xai(__file__, xai_lines)
    log(f"  experiments_log.csv: appended {len(allrows)} rows; artifacts under {RUNS_DIR}", 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
