#!/usr/bin/env python3
"""
experiments/qrc_bestprep_01_matrix.py
=====================================
THE payoff experiment, step 1. Qudit reservoir on the WINNING data prep (clean daily-built realized
variance + trading-day-normalized target, classical floor 0.2373). Four-column anti-spoofing matrix
per local dimension d, at the historically-best SMALL cells (matched iso-D = 64) so it runs in
seconds per forecast and never chokes the machine.

  Col1  classical-alone     fwd-selected rich features -> smeared rolling   (= the ~0.2373 floor)
  Col2  reservoir(raw lags)  RV lags injected (matched input count to Col3)
  Col3  reservoir(rich,QR2)  fwd-selected rich features injected, MULTI-SCALE (tau, tau/2)
  Col4  hybrid               classical features + reservoir features
  Verdict: GENUINE (Col3/Col4 < Col1 AND reservoir-alone < persistence 0.375) / SPOOFED / NO_UTILITY.

CELLS (matched iso-D = 64; the cells that historically gave our best pure-QRC numbers):
  d=2  Q=6  D=64   (inject 3 rich + 3 memory)
  d=4  Q=3  D=64   (inject 2 rich + 1 memory)
Larger cells reachable via flags: d=2 Q=7 D=128 (--inject 4 --n-memory 3), d=4 Q=4 D=256
(--inject 3 --n-memory 1). D>4096 is gated behind --allow-big so an accidental D=4096 can never
silently choke the machine again.

BASE for step 2 (qrc_bestprep_02_rcx_multi.py): exports load_prep, build_split_target, standardize,
readout, reservoir_pool, run_d, and the experiments_log.csv writer (log_csv).

RUN
  python experiments/qrc_bestprep_01_matrix.py                  # d=2 and d=4, D=64, fast
  python experiments/qrc_bestprep_01_matrix.py --d 2            # just d=2
  python experiments/qrc_bestprep_01_matrix.py --d 2 --inject 4 --n-memory 3   # d=2 Q=7 D=128
  python experiments/qrc_bestprep_01_matrix.py --no-multiscale

CHANGELOG
  1.2.3  reservoir_pool threads coupling_disorder/coupling_seed to the engine (default off ->
         unchanged) so step 4 can build spatial-multiplexing ensemble members.
  1.2.2  reservoir_pool gains observables=(...) passthrough (default ('Sz',) -> unchanged) so step 3
         can request richer transverse observables. No behaviour change to step 1.
  1.2.1  INSTRUMENTED. Every column now auto-appends a row to experiments_log.csv (the logging that
         was missing since the bestprep files were added on 2026-06-24, the cause of the frozen log),
         and a plain-language companion _xai.txt is written. Col2 now injects a count of raw RV lags
         MATCHED to Col3's input count, so Col2 and Col3 share the same Q (clean comparison). run_d
         gains phase + logsink kwargs. d=2 split set to (inject 3 + memory 3) so Col2/Col3 both inject 3.
  1.2.0  cells corrected to the matched iso-D=64 pair (d2 Q6, d4 Q3); run_d takes inject_idx as a list
         so step 2 can force a macro channel; --allow-big gate added; load_prep/build_split_target
         factored out for reuse. (The erroneous d4 Q6 D4096 default of v1.1.x is gone.)
  1.1.1  initial (superseded): four-column matrix; WRONG cells (d4 Q6 D4096 default); no logging.
"""
from __future__ import annotations

__version__ = "1.2.3"

import argparse
import csv as _csv
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "config"))
import qrc_config as qcfg                       # noqa: E402
import robust_readout as RR                     # noqa: E402  (forward_select, PERSISTENCE_BAR)
import rolling_probe as RPb                     # noqa: E402  (select_alpha)
import compare_data as CD                       # noqa: E402  (build_feats, smeared_rolling_var)
import qr2_rolling as Q2                         # noqa: E402  (encode_angles, reservoir_features)

HAR_WALL = 0.3209
ESN_WALL = 0.3080
FLOOR = 0.2373
LI_TARGET = 0.2198

# d -> (inject, n_memory) at the matched iso-D = 64 cells (historically-best small cells)
SMALL_CFG = {2: (3, 3), 4: (2, 1)}             # d=2: Q=6 D=64 ; d=4: Q=3 D=64

LOG_CSV = Path(__file__).resolve().parents[1] / "experiments_log.csv"
_LOG_COLS = ["date", "phase", "engine", "d", "Q", "g", "tau", "K", "scheme", "seed",
             "n_forecasts", "window_or_full", "val_qlike", "test_qlike", "ci", "vs_har_pct",
             "vs_esn_pct", "corr", "k_selected", "wall_time", "run_dir", "status", "notes"]


def _ts(): return time.strftime("%H:%M:%S")
def log(m="", i=0): print(f"[{_ts()}] {'  '*i}{m}", flush=True)
def xai(m, i=1): log(f"XAI> {m}", i)


def log_csv(**row):
    """Append one run-row to experiments_log.csv (23-col schema). Never raises into the run."""
    try:
        newfile = not LOG_CSV.exists()
        with open(LOG_CSV, "a", newline="", encoding="utf-8") as fh:
            w = _csv.DictWriter(fh, fieldnames=_LOG_COLS, extrasaction="ignore")
            if newfile:
                w.writeheader()
            w.writerow({c: row.get(c, "") for c in _LOG_COLS})
    except Exception as e:                                  # noqa: BLE001
        log(f"[warn] could not append to experiments_log.csv: {e}", 1)


def write_xai(script_path, lines):
    try:
        out = Path(script_path).with_name(Path(script_path).stem + "_xai.txt")
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        log(f"  wrote XAI companion: {out}", 1)
    except Exception as e:                                  # noqa: BLE001
        log(f"[warn] could not write XAI companion: {e}", 1)


def load_clean_npz(path):
    z = np.load(path, allow_pickle=True)
    d = {k: z[k] for k in z.files}
    if "dates" in d:
        d["dates"] = list(d["dates"])
    return d


def load_prep(clean_npz, daily_csv):
    """npz first (canonical); CSV rebuild only if the npz is absent. Returns (d_dict|None, message)."""
    p = Path(clean_npz)
    if p.exists():
        return load_clean_npz(p), f"loaded clean data: {p}"
    if daily_csv:
        import prep_data as PD
        return PD.build_monthly(daily_csv), f"[npz absent] rebuilt clean series from {daily_csv}"
    return None, f"[ERROR] {p} not found and no --daily-csv. Run prep_data --write --v2 first."


def standardize(M, trm):
    mu = np.nanmean(M[trm], 0); sd = np.nanstd(M[trm], 0)
    sd[~np.isfinite(sd) | (sd < 1e-12)] = 1.0
    Z = (M - mu) / sd; Z[~np.isfinite(Z)] = 0.0
    return Z


def build_split_target(d, alphas):
    """Train/test masks, per-trading-day-normalized fit target (the 0.2373 winner), rich features."""
    T = len(d["dates"]); ar = np.arange(T); wash = qcfg.WASHOUT
    valid = (ar >= wash) & np.isfinite(d["log_rv_var"]) & np.isfinite(d["rv_per_day"])
    try:
        import scaling_lib as S
        task = S.load_task(); base = (ar >= wash) & np.isfinite(task["y"])
        trm = task["train"] & base; tem = task["test"] & base; src = "load_task"
    except Exception as e:                                  # noqa: BLE001
        split = wash + 569
        trm = valid & (ar < split); tem = valid & (ar >= split) & (ar < split + 206)
        src = f"reconstructed ({type(e).__name__})"
    y_raw = np.log(d["rv_per_day"])
    nm = float(np.nanmean(y_raw[trm])); ns = float(np.nanstd(y_raw[trm]) or 1.0)
    y_fit = (y_raw - nm) / ns
    feats, names = CD.build_feats(d["log_rv_var"], d["rvq"], d["rva"], d["ret"], d["absret"])
    return {"trm": trm, "tem": tem, "valid": valid, "y_fit": y_fit, "fit_norm": (nm, ns),
            "rv_true": d["rv_var"], "mult": d["n_days"], "scored": np.where(trm | tem)[0],
            "split_src": src, "feats": feats, "names": names}


def readout(pool, y_fit, valid, trm, tem, alphas, fit_norm, rv_true, mult):
    al = RPb.select_alpha(pool, y_fit, np.where(trm)[0], alphas)
    q = CD.smeared_rolling_var(pool, y_fit, valid, tem, al, fit_norm, rv_true, square=False, mult=mult)
    return q, al


def reservoir_pool(ang, d, n_memory, g, tau, K, seed, scored, multiscale, observables=("Sz",),
                   coupling_disorder=False, coupling_seed=None):
    F = Q2.reservoir_features(ang, d, n_memory, g, tau, K, seed, scored, observables,
                              coupling_disorder, coupling_seed)
    if multiscale:
        Fh = Q2.reservoir_features(ang, d, n_memory, g, tau / 2.0, K, seed, scored, observables,
                                   coupling_disorder, coupling_seed)
        return np.hstack([F, Fh])
    return F


def _vs(q, wall): return 100.0 * (q - wall) / wall      # negative = better than wall


def run_d(d, inject_idx, n_memory, feats_all, names_all, sel_classical, raw_lag_idx, y_fit, fit_norm,
          rv_true, mult, valid, trm, tem, scored, alphas, g, tau, K, seed, multiscale,
          allow_big=False, phase="bestprep01", logsink=None):
    """One d: four-column matrix. inject_idx = explicit list of feature columns injected into the
    reservoir (step 2 forces a macro column here). Col2 injects a MATCHED count of raw RV lags so
    Col2 and Col3 share Q. Each column appends a row to experiments_log.csv (and to logsink if given)."""
    inj = list(inject_idx)
    n_in = len(inj); Q = n_in + n_memory; D = d ** Q
    scheme = "qr2" if multiscale else "qr1"
    log(f"d={d}: Q={Q} D={D} (inject={n_in}+memory={n_memory}) g={g} tau={tau}"
        f"{',%.3g' % (tau/2) if multiscale else ''} K={K} seed={seed}", 1)
    if D > 4096 and not allow_big:
        log(f"  [skip d={d}] D={D} > 4096 and --allow-big not set (guards the compute wall). "
            f"Lower --inject/--n-memory or pass --allow-big.", 1)
        return None

    def _emit(col, q, k_sel, secs, note):
        r = {"date": date.today().isoformat(), "phase": phase, "engine": "qudit", "d": d, "Q": Q,
             "g": g, "tau": tau, "K": K, "scheme": scheme, "seed": seed, "n_forecasts": int(tem.sum()),
             "window_or_full": "rolling", "val_qlike": "", "test_qlike": round(float(q), 4), "ci": "",
             "vs_har_pct": round(_vs(q, HAR_WALL), 1), "vs_esn_pct": round(_vs(q, ESN_WALL), 1),
             "corr": "", "k_selected": k_sel, "wall_time": (f"{secs:.0f}s" if secs else ""),
             "run_dir": "", "status": "done", "notes": f"{col}; D={D}; {note}"}
        log_csv(**r)
        if logsink is not None:
            logsink.append(r)

    q1, _ = readout(feats_all[:, sel_classical], y_fit, valid, trm, tem, alphas, fit_norm, rv_true, mult)
    log(f"  Col1 classical-alone          = {q1:.4f}   (floor; expect ~{FLOOR})", 1)
    _emit("Col1 classical-alone", q1, len(sel_classical), 0, "classical floor reproduction")

    col2_idx = raw_lag_idx[:max(1, min(n_in, len(raw_lag_idx)))]
    ang_raw = Q2.encode_angles(feats_all[:, col2_idx])
    t0 = time.time(); F2 = reservoir_pool(ang_raw, d, n_memory, g, tau, K, seed, scored, multiscale)
    s2 = time.time() - t0
    q2, _ = readout(F2, y_fit, valid, trm, tem, alphas, fit_norm, rv_true, mult)
    log(f"  Col2 reservoir(raw lags)      = {q2:.4f}   (F={F2.shape[1]}, {s2:.0f}s)", 1)
    _emit("Col2 reservoir(raw lags)", q2, "", s2, f"inject={[names_all[i] for i in col2_idx]}")

    ang_rich = Q2.encode_angles(feats_all[:, inj])
    t0 = time.time(); F3 = reservoir_pool(ang_rich, d, n_memory, g, tau, K, seed, scored, multiscale)
    s3 = time.time() - t0
    q3, _ = readout(F3, y_fit, valid, trm, tem, alphas, fit_norm, rv_true, mult)
    log(f"  Col3 reservoir(rich,{scheme.upper()})      = {q3:.4f}   "
        f"(inject={[names_all[i] for i in inj]}, F={F3.shape[1]}, {s3:.0f}s)", 1)
    _emit(f"Col3 reservoir(rich,{scheme})", q3, "", s3, f"inject={[names_all[i] for i in inj]}")

    hyb = np.hstack([feats_all[:, sel_classical], F3])
    q4, _ = readout(hyb, y_fit, valid, trm, tem, alphas, fit_norm, rv_true, mult)
    log(f"  Col4 hybrid(classical+QR)     = {q4:.4f}   (F={hyb.shape[1]})", 1)
    _emit("Col4 hybrid", q4, "", 0, "classical + reservoir(rich)")

    best = min(q1, q2, q3, q4); res_alone = min(q2, q3)
    res_real = res_alone < RR.PERSISTENCE_BAR
    tag = ("BEATS Li 0.2198" if best < LI_TARGET else "beats classical floor" if best < q1 - 1e-3
           else "no gain over floor")
    if min(q3, q4) < q1 - 1e-3 and res_real:
        verdict = "GENUINE -- reservoir adds value over the floor and reservoir-alone is real"
    elif min(q3, q4) < q1 - 1e-3:
        verdict = "SPOOFED -- hybrid beats floor but reservoir-alone is weak"
    else:
        verdict = "NO_UTILITY -- reservoir does not beat the classical floor here"
    log(f"  -> d={d} BEST={best:.4f} ({tag}); reservoir-alone={res_alone:.4f} "
        f"({'real' if res_real else '> persistence'})", 1)
    log(f"  -> VERDICT(d={d}): {verdict}", 1)
    return {"d": d, "Q": Q, "D": D, "col1": q1, "col2": q2, "col3": q3, "col4": q4,
            "best": best, "verdict": verdict}


def main():
    ap = argparse.ArgumentParser(description="Reservoir four-column matrix on the best prep (d=2 vs d=4, D=64).")
    ap.add_argument("--clean-npz", dest="clean_npz", default="data/processed/sp500_clean_v2.npz")
    ap.add_argument("--daily-csv", dest="daily_csv", default=None)
    ap.add_argument("--d", type=int, choices=[2, 4], default=None)
    ap.add_argument("--inject", type=int, default=None); ap.add_argument("--n-memory", dest="n_memory", type=int, default=None)
    ap.add_argument("--g", type=float, default=1.5); ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--K", type=int, default=600); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-multiscale", dest="no_multiscale", action="store_true")
    ap.add_argument("--allow-big", dest="allow_big", action="store_true", help="permit D>4096 (off by default)")
    a = ap.parse_args()
    multiscale = not a.no_multiscale

    log("=" * 90); log(f"QRC FOUR-COLUMN MATRIX ON BEST PREP  v{__version__}  (cells: d2 Q6 D64 / d4 Q3 D64)")
    log("=" * 90)
    xai("qudit reservoir on the winning prep (clean RV + trading-day-normalized target, floor 0.2373). "
        "Four-column anti-spoofing matrix per d; matched iso-D=64 d=2-vs-d=4 efficiency; multi-scale "
        "QR2 on Col3. Target: Col3/Col4 < 0.2373 (beat floor), < 0.2198 (beat Li). No D=4096.", 0)

    d, msg = load_prep(a.clean_npz, a.daily_csv); log(f"  {msg}", 1)
    if d is None: return 1
    alphas = qcfg.RIDGE_ALPHAS
    st = build_split_target(d, alphas)
    log(f"  split from {st['split_src']}: train={int(st['trm'].sum())} test={int(st['tem'].sum())}", 1)
    Z = standardize(st["feats"], st["trm"]); names = st["names"]
    sel_classical, _ = RR.forward_select(Z, st["y_fit"], np.where(st["trm"])[0], alphas, max_feats=8)
    raw_lag_idx = [names.index(n) for n in ("RVlag1", "RVlag2", "RVlag3")]
    log(f"  rich forward-selected: {[names[i] for i in sel_classical]}", 1)
    log("-" * 90)

    ds = [a.d] if a.d else [2, 4]
    results, allrows = [], []
    for dd in ds:
        inj_n, mem = SMALL_CFG[dd]
        if a.inject is not None: inj_n = a.inject
        if a.n_memory is not None: mem = a.n_memory
        inject_idx = list(sel_classical[:inj_n])
        r = run_d(dd, inject_idx, mem, Z, names, sel_classical, raw_lag_idx, st["y_fit"], st["fit_norm"],
                  st["rv_true"], st["mult"], st["valid"], st["trm"], st["tem"], st["scored"], alphas,
                  a.g, a.tau, a.K, a.seed, multiscale, a.allow_big, "bestprep01", allrows)
        if r: results.append(r)
        log("-" * 90)

    if len(results) == 2:
        r2 = next(r for r in results if r["d"] == 2); r4 = next(r for r in results if r["d"] == 4)
        log("QUDIT EFFICIENCY (best column per d, iso-D=64):", 0)
        log(f"  d=2 (D={r2['D']}): best={r2['best']:.4f}   d=4 (D={r4['D']}): best={r4['best']:.4f}", 1)
    best_all = min((r["best"] for r in results), default=float("nan"))
    log("=" * 90)
    log(f"OVERALL BEST = {best_all:.4f}   vs floor {FLOOR}, ESN {ESN_WALL}, Li {LI_TARGET}", 0)
    log("  Next: 8-seed CI (42-49) on any column that beats the floor before claiming it.", 1)
    log("=" * 90)

    xai_lines = [f"qrc_bestprep_01_matrix v{__version__} -- run {date.today().isoformat()} {_ts()}",
                 "WHAT: qudit reservoir four-column matrix on the best data prep (clean RV + trading-day-",
                 "  normalized target), at matched iso-D=64 cells (d2 Q6, d4 Q3). Multi-scale on Col3.",
                 f"PARAMS: g={a.g} tau={a.tau} K={a.K} seed={a.seed} multiscale={multiscale}",
                 f"SPLIT: {st['split_src']}, train={int(st['trm'].sum())} test={int(st['tem'].sum())}",
                 f"FORWARD-SELECTED: {[names[i] for i in sel_classical]}", "RESULTS:"]
    for r in results:
        xai_lines.append(f"  d={r['d']} D={r['D']}: Col1={r['col1']:.4f} Col2={r['col2']:.4f} "
                         f"Col3={r['col3']:.4f} Col4={r['col4']:.4f} -> {r['verdict']}")
    xai_lines += [f"WALLS: floor(clean classical)={FLOOR}  HAR={HAR_WALL}  ESN={ESN_WALL}  Li={LI_TARGET}",
                  "READ: Col1 must reproduce ~0.2373 (harness check). Col3/Col4 below 0.2373 = the reservoir",
                  "  earns its place; below 0.2198 = beats Li. Reservoir-alone (Col2/Col3) below 0.375 = a real",
                  "  forecaster. Single-seed -> confirm with 8 seeds (42-49) before any claim.",
                  f"LOGGED: {len(allrows)} rows appended to experiments_log.csv"]
    write_xai(__file__, xai_lines)
    log(f"  experiments_log.csv: appended {len(allrows)} rows", 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
