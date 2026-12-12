#!/usr/bin/env python3
"""
experiments/qrc_bestprep_matrix.py
==================================
THE payoff experiment. Put the qudit reservoir on the WINNING data preparation discovered this
session -- clean daily-built realized variance + trading-day-normalized target (the classical
floor of 0.2373) -- and ask whether the reservoir's nonlinear map can push under that floor, and
under Li's 0.2198. Everything we designed before is here:

  * FOUR-COLUMN ANTI-SPOOFING MATRIX (per local dimension d):
      Col1  classical-alone     rich features -> fwd-select -> smeared rolling   (= the ~0.2373 floor)
      Col2  reservoir(raw lags)  RV lags injected into the reservoir
      Col3  reservoir(rich)      fwd-selected rich features injected, MULTI-SCALE QR2 (tau, tau/2)
      Col4  hybrid               classical features + reservoir features
    Verdict: GENUINE (Col3/Col4 < Col1 AND reservoir-alone < persistence 0.375) / SPOOFED / NO_UTILITY.
  * QUDIT EFFICIENCY: runs d=2 and d=4 (the confirmed efficient range) so the local-dimension edge
    -- the part Li cannot claim, they are qubit-only -- is tested on the best prep, not on RV-only.
  * BEST-KNOWN PARAMETERS as defaults: g=1.5, tau=0.3 (multi-scale tau/2=0.15), K=600, seed=42.
  * BEST PREP: clean RV + per-trading-day-normalized target, smeared (Duan) rolling readout.

All columns scored on the SAME variance-QLIKE with the trading-day conversion (forecast per-day
variance, multiply back by the calendar-known day count). Col1 should reproduce ~0.2373 -- a built-in
consistency check that the harness matches compare_data before the reservoir is trusted.

START SMALL: defaults keep D modest (d=2 -> D=256; d=4 -> D=4096). Scale with --inject / --n-memory.
NO network (uses the daily CSV). Reservoir cost is per-forecast; see the printed projection.

RUN
  python experiments/qrc_bestprep_matrix.py --daily-csv data\\raw\\spx_daily.csv            # d=2 and d=4
  python experiments/qrc_bestprep_matrix.py --daily-csv data\\raw\\spx_daily.csv --d 2       # just d=2 (fast)
  python experiments/qrc_bestprep_matrix.py --daily-csv data\\raw\\spx_daily.csv --no-multiscale

CHANGELOG
  1.1.1  initial: four-column anti-spoofing matrix on the best prep (clean RV + per-day-normalized
         target + smeared rolling); d=2 vs d=4 qudit comparison; multi-scale QR2 injection on Col3;
         best-known params as defaults; Col1 consistency check vs compare_data's 0.2373.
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
import robust_readout as RR                     # noqa: E402
import rolling_probe as RPb                     # noqa: E402
import prep_data as PD                          # noqa: E402
import compare_data as CD                       # noqa: E402  (build_feats, smeared_rolling_var, lag)
import qr2_rolling as Q2                         # noqa: E402  (encode_angles, reservoir_features)


def _ts(): return time.strftime("%H:%M:%S")
def log(m="", i=0): print(f"[{_ts()}] {'  '*i}{m}", flush=True)
def xai(m, i=1): log(f"XAI> {m}", i)


def load_clean_npz(path):
    """Load the canonical clean data artifact (sp500_clean_v2.npz). Returns the same dict shape as
    prep_data.build_monthly so the rest of the pipeline is unchanged."""
    z = np.load(path, allow_pickle=True)
    d = {k: z[k] for k in z.files}
    if "dates" in d:                                       # stored as date strings; keep as-is (unused downstream)
        d["dates"] = list(d["dates"])
    return d


# d -> (inject, n_memory) keeping the Hilbert dimension modest for a small first pass
SMALL_CFG = {2: (5, 3), 4: (4, 2)}              # d=2: Q=8 D=256 ; d=4: Q=6 D=4096


def standardize(M, trm):
    mu = np.nanmean(M[trm], 0); sd = np.nanstd(M[trm], 0)
    sd[~np.isfinite(sd) | (sd < 1e-12)] = 1.0
    Z = (M - mu) / sd; Z[~np.isfinite(Z)] = 0.0
    return Z


def readout(pool, y_fit, valid, trm, tem, alphas, fit_norm, rv_true, mult):
    """blocked-CV alpha on the initial train, then smeared rolling (per-day -> variance via mult)."""
    al = RPb.select_alpha(pool, y_fit, np.where(trm)[0], alphas)
    q = CD.smeared_rolling_var(pool, y_fit, valid, tem, al, fit_norm, rv_true, square=False, mult=mult)
    return q, al


def reservoir_pool(ang, d, n_memory, g, tau, K, seed, scored, multiscale):
    """Single- or multi-scale (tau, tau/2) reservoir features for injected angles `ang`."""
    F = Q2.reservoir_features(ang, d, n_memory, g, tau, K, seed, scored)
    if multiscale:
        Fh = Q2.reservoir_features(ang, d, n_memory, g, tau / 2.0, K, seed, scored)
        return np.hstack([F, Fh])
    return F


def run_d(d, inject, n_memory, feats_all, names_all, sel_rich, raw_lag_idx, y_fit, fit_norm,
          rv_true, mult, valid, trm, tem, scored, alphas, g, tau, K, seed, multiscale):
    Q = inject + n_memory; D = d ** Q
    log(f"d={d}: Q={Q} D={D} (inject={inject}+memory={n_memory}) g={g} tau={tau}"
        f"{',%.3g' % (tau/2) if multiscale else ''} K={K}", 1)
    if D > 70000:
        log(f"  [skip d={d}] D={D} too large for a small pass; lower --inject/--n-memory.", 1)
        return None

    # Col1 classical-alone (the floor) -- forward-selected rich features, smeared rolling
    q1, _ = readout(feats_all[:, sel_rich], y_fit, valid, trm, tem, alphas, fit_norm, rv_true, mult)
    log(f"  Col1 classical-alone          = {q1:.4f}   (floor; expect ~0.2373)", 1)

    # Col2 reservoir(raw RV lags)
    ang_raw = Q2.encode_angles(feats_all[:, raw_lag_idx])
    t0 = time.time()
    F2 = reservoir_pool(ang_raw, d, n_memory, g, tau, K, seed, scored, multiscale)
    q2, _ = readout(F2, y_fit, valid, trm, tem, alphas, fit_norm, rv_true, mult)
    log(f"  Col2 reservoir(raw lags)      = {q2:.4f}   (F={F2.shape[1]}, {time.time()-t0:.0f}s)", 1)

    # Col3 reservoir(rich, multi-scale QR2)
    inj_idx = sel_rich[:inject]
    ang_rich = Q2.encode_angles(feats_all[:, inj_idx])
    t0 = time.time()
    F3 = reservoir_pool(ang_rich, d, n_memory, g, tau, K, seed, scored, multiscale)
    q3, _ = readout(F3, y_fit, valid, trm, tem, alphas, fit_norm, rv_true, mult)
    log(f"  Col3 reservoir(rich,{'QR2' if multiscale else 'QR1'})      = {q3:.4f}   "
        f"(inject={[names_all[i] for i in inj_idx]}, F={F3.shape[1]}, {time.time()-t0:.0f}s)", 1)

    # Col4 hybrid classical + reservoir(rich)
    hyb = np.hstack([feats_all[:, sel_rich], F3])
    q4, _ = readout(hyb, y_fit, valid, trm, tem, alphas, fit_norm, rv_true, mult)
    log(f"  Col4 hybrid(classical+QR)     = {q4:.4f}   (F={hyb.shape[1]})", 1)

    # verdict
    best = min(q1, q2, q3, q4); res_alone = min(q2, q3)
    res_real = res_alone < RR.PERSISTENCE_BAR
    tag = ("BEATS Li 0.2198" if best < 0.2198 else "beats classical floor" if best < q1 - 1e-3
           else "no gain over floor")
    if min(q3, q4) < q1 - 1e-3 and res_real:
        verdict = "GENUINE -- reservoir adds value over the classical floor and reservoir-alone is real"
    elif min(q3, q4) < q1 - 1e-3:
        verdict = "SPOOFED -- hybrid beats floor but reservoir-alone is weak (classical layer carries it)"
    else:
        verdict = "NO_UTILITY -- reservoir does not beat the classical floor here"
    log(f"  -> d={d} BEST={best:.4f} ({tag}); reservoir-alone={res_alone:.4f} "
        f"({'real' if res_real else '> persistence'})", 1)
    log(f"  -> VERDICT(d={d}): {verdict}", 1)
    return {"d": d, "Q": Q, "D": D, "col1": q1, "col2": q2, "col3": q3, "col4": q4, "best": best}


def main():
    ap = argparse.ArgumentParser(description="Reservoir four-column matrix on the best prep (d=2 vs d=4).")
    ap.add_argument("--clean-npz", dest="clean_npz", default="data/processed/sp500_clean_v2.npz",
                    help="canonical clean data artifact (default); CSV rebuild only if this is missing")
    ap.add_argument("--daily-csv", dest="daily_csv", default=None,
                    help="fallback: rebuild the clean series from this daily file if the npz is absent")
    ap.add_argument("--d", type=int, choices=[2, 4], default=None, help="single d; default runs both 2 and 4")
    ap.add_argument("--inject", type=int, default=None); ap.add_argument("--n-memory", dest="n_memory", type=int, default=None)
    ap.add_argument("--g", type=float, default=1.5); ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--K", type=int, default=600); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-multiscale", dest="no_multiscale", action="store_true")
    a = ap.parse_args()
    multiscale = not a.no_multiscale

    log("=" * 90); log(f"QRC FOUR-COLUMN MATRIX ON BEST PREP  v{__version__}")
    log("=" * 90)
    xai("qudit reservoir on the winning prep (clean RV + trading-day-normalized target, classical "
        "floor 0.2373). Four-column anti-spoofing matrix per d; d=2 vs d=4 qudit efficiency; multi-"
        "scale QR2 on Col3. Target: Col3/Col4 < 0.2373 (beat floor), < 0.2198 (beat Li).", 0)

    # ---- best prep: load the canonical clean artifact (npz); rebuild from CSV only if absent ----
    npz_path = Path(a.clean_npz)
    if npz_path.exists():
        d = load_clean_npz(npz_path)
        log(f"  loaded clean data: {npz_path}  (fields: {len(d)} arrays, 816 months)", 1)
    elif a.daily_csv:
        d = PD.build_monthly(a.daily_csv)
        log(f"  [npz not found at {npz_path}] rebuilt clean series from {a.daily_csv}", 1)
    else:
        log(f"  [ERROR] {npz_path} not found and no --daily-csv fallback given. Run prep_data --write --v2 first.", 1)
        return 1
    T = len(d["dates"]); ar = np.arange(T); wash = qcfg.WASHOUT
    valid = (ar >= wash) & np.isfinite(d["log_rv_var"]) & np.isfinite(d["rv_per_day"])
    alphas = qcfg.RIDGE_ALPHAS
    try:
        import scaling_lib as S
        task = S.load_task(); base = (ar >= wash) & np.isfinite(task["y"])
        trm = task["train"] & base; tem = task["test"] & base
        log(f"  split from load_task: train={int(trm.sum())} test={int(tem.sum())}", 1)
    except Exception as e:                                  # noqa: BLE001
        split = wash + 569
        trm = valid & (ar < split); tem = valid & (ar >= split) & (ar < split + 206)
        log(f"  [load_task unavailable: {type(e).__name__}] reconstructed split "
            f"train={int(trm.sum())} test={int(tem.sum())}", 1)
    scored = np.where(trm | tem)[0]
    rv_true = d["rv_var"]; mult = d["n_days"]

    feats, names = CD.build_feats(d["log_rv_var"], d["rvq"], d["rva"], d["ret"], d["absret"])
    Z = standardize(feats, trm)
    # per-day-normalized target (the 0.2373 winner)
    y_raw = np.log(d["rv_per_day"])
    nm = float(np.nanmean(y_raw[trm])); ns = float(np.nanstd(y_raw[trm]) or 1.0)
    y_fit = (y_raw - nm) / ns; fit_norm = (nm, ns)
    # forward-select the rich set once (shared); raw RV lags are RVlag1..3
    sel_rich, _ = RR.forward_select(Z, y_fit, np.where(trm)[0], alphas, max_feats=8)
    raw_lag_idx = [names.index(n) for n in ("RVlag1", "RVlag2", "RVlag3")]
    log(f"  rich forward-selected: {[names[i] for i in sel_rich]}", 1)
    log("-" * 90)

    ds = [a.d] if a.d else [2, 4]
    results = []
    for dd in ds:
        inj, mem = SMALL_CFG[dd]
        if a.inject is not None: inj = a.inject
        if a.n_memory is not None: mem = a.n_memory
        r = run_d(dd, inj, mem, Z, names, sel_rich, raw_lag_idx, y_fit, fit_norm, rv_true, mult,
                  valid, trm, tem, scored, alphas, a.g, a.tau, a.K, a.seed, multiscale)
        if r: results.append(r)
        log("-" * 90)

    # qudit efficiency summary
    if len(results) == 2:
        r2 = next(r for r in results if r["d"] == 2); r4 = next(r for r in results if r["d"] == 4)
        log("QUDIT EFFICIENCY (best column per d):", 0)
        log(f"  d=2 (D={r2['D']}): best={r2['best']:.4f}   d=4 (D={r4['D']}): best={r4['best']:.4f}", 1)
        if r4["best"] < r2["best"] - 1e-3:
            log("  -> d=4 ququarts beat d=2 qubits on the best prep -- the local-dimension edge is real here.", 1)
        elif abs(r4["best"] - r2["best"]) <= 1e-3:
            log("  -> d=2 and d=4 are at parity (within seed noise); efficiency claim needs 8-seed CI.", 1)
        else:
            log("  -> d=2 holds here; the qudit edge does not appear on this prep/config (report honestly).", 1)
    best_all = min((r["best"] for r in results), default=float("nan"))
    log("=" * 90)
    log(f"OVERALL BEST = {best_all:.4f}   vs floor 0.2373, ESN 0.3080, Li 0.2198", 0)
    log("  Next: 8-seed CI (42-49) on any column that beats the floor before claiming it.", 1)
    log("=" * 90)
    return 0


if __name__ == "__main__":
    sys.exit(main())
