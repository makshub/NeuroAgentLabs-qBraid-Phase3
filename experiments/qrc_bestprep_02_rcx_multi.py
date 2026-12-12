#!/usr/bin/env python3
"""
experiments/qrc_bestprep_02_rcx_multi.py
========================================
Step 2 = step 1 PLUS Li's single biggest lever, done honestly. Li's gain over HAR came mostly from
EXOGENOUS MACRO (RC -> RCX, ~19%), not from the reservoir itself. Step 1 showed the reservoir on
RV-only does not beat the 0.2373 floor (consistent with Li's RV-only RC ~ HAR-parity). So step 2
puts macro WHERE IT CAN MATTER: it force-injects a macro channel INTO THE RESERVOIR, so the
reservoir's nonlinearity can mix macro with RV -- even though a linear forward-selection drops macro
(as it did in v1.1.1, which is exactly why that version was identical to step 1).

WHAT IS DIFFERENT FROM STEP 1 (the whole point):
  * The reservoir's input is rich RV lags + MACRO (default: IndProd growth, Li's key macro), forced in.
  * Macro with poor history is EXCLUDED from injection: VIX is 1990+ (~41% coverage) and zero-filling
    it pre-1990 would inject a regime artifact, so only full-coverage macros (IndProd, Unemp, credit
    spread, term spread) are eligible; VIX is still allowed in the CLASSICAL readout where imputation
    is handled by build_macro's leak-free standardisation.
  * Same D=64 cells as step 1 (d2 Q6, d4 Q3) -- macro takes an input slot, so rich injection is
    trimmed by one to keep Q (and D) fixed. No D=4096, no choking.

CELLS:  d=2 Q=6 D=64 (3 rich + 1 macro + 2 memory)   |   d=4 Q=3 D=64 (1 rich + 1 macro + 1 memory)
Reuses qrc_bestprep_01_matrix.run_d unchanged; the only change is the reservoir's inject_idx now
contains a macro column. Macro is fetched from FRED (keyless) at run time; --csv-dir for offline.

RUN
  python experiments/qrc_bestprep_02_rcx_multi.py                       # d2 & d4, macro=IndProd
  python experiments/qrc_bestprep_02_rcx_multi.py --d 2                 # just d=2 (fastest)
  python experiments/qrc_bestprep_02_rcx_multi.py --macro-inject 2      # inject IndProd + Unemp
  python experiments/qrc_bestprep_02_rcx_multi.py --csv-dir data\\fred   # offline FRED cache
  python experiments/qrc_bestprep_02_rcx_multi.py --no-macro            # A/B: collapses to step 1

CHANGELOG
  1.2.1  LOGGING. Every column now appends a row to experiments_log.csv (phase=bestprep02_rcx) via the
         shared BASE.log_csv, and a companion _xai.txt is written -- the logging that was missing.
  1.2.0  REDESIGN. v1.1.1 forward-selected rich+macro together; macro was never selected, so the
         reservoir never saw it and step 2 == step 1 (observed in the user's run). Now macro is
         FORCE-INJECTED into the reservoir (full-coverage macros only; VIX excluded from injection),
         at the same D=64 cells as step 1, by passing an inject_idx that includes a macro column to
         the refactored run_d. Imports the renamed base qrc_bestprep_01_matrix. Prints which macro
         channel is injected and its coverage.
  1.1.1  initial (superseded): rich+macro forward-selected together -> macro dropped -> identical to step 1.
"""
from __future__ import annotations

__version__ = "1.2.1"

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
import harx_probe as HP                         # noqa: E402  (MACRO_COLS / MACRO_LABEL order)
import compare_data as CD                       # noqa: E402
import qrc_bestprep_01_matrix as BASE           # noqa: E402  (run_d, standardize, load_prep, build_split_target)

try:
    import pandas as pd
except Exception:                               # noqa: BLE001
    pd = None


def _ts(): return time.strftime("%H:%M:%S")
def log(m="", i=0): print(f"[{_ts()}] {'  '*i}{m}", flush=True)
def xai(m, i=1): log(f"XAI> {m}", i)

# step-2 cells: (n_rich_inject, n_macro_inject, n_memory) -> Q = rich+macro+memory, both D=64 by default
CFG = {2: (3, 1, 2), 4: (1, 1, 1)}
# full-coverage macros eligible for INJECTION (VIX excluded: 1990+). Order = Li-priority.
INJECT_ELIGIBLE = ["INDPRO", "UNRATE", "credit_spread", "term_spread"]


def main():
    ap = argparse.ArgumentParser(description="RCX: macro force-injected through the reservoir, multi-scale, best prep.")
    ap.add_argument("--clean-npz", dest="clean_npz", default="data/processed/sp500_clean_v2.npz")
    ap.add_argument("--daily-csv", dest="daily_csv", default=None)
    ap.add_argument("--csv-dir", dest="csv_dir", default=None, help="offline FRED cache dir")
    ap.add_argument("--no-macro", dest="no_macro", action="store_true", help="A/B: collapses to step 1")
    ap.add_argument("--macro-inject", dest="macro_inject", type=int, default=None,
                    help="# full-coverage macros to force-inject (default per cell; VIX never injected)")
    ap.add_argument("--d", type=int, choices=[2, 4], default=None)
    ap.add_argument("--n-memory", dest="n_memory", type=int, default=None)
    ap.add_argument("--g", type=float, default=1.5); ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--K", type=int, default=600); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-multiscale", dest="no_multiscale", action="store_true")
    ap.add_argument("--allow-big", dest="allow_big", action="store_true")
    ap.add_argument("--start", default="1950-01-31"); ap.add_argument("--n-months", dest="n_months", type=int, default=816)
    a = ap.parse_args()
    multiscale = not a.no_multiscale
    if pd is None:
        log("[ERROR] pandas required."); return 1

    log("=" * 92); log(f"QRC RCX (macro through reservoir) + MULTI-SCALE  v{__version__}  (cells: d2 Q6 D64 / d4 Q3 D64)")
    log("=" * 92)
    xai("Li's biggest lever was macro (RC->RCX). Step 1 showed RV-only reservoir can't beat the floor, "
        "so this FORCE-INJECTS a macro channel (IndProd) into the reservoir -- the nonlinear RCX test -- "
        "at the SAME D=64 cells. VIX excluded from injection (1990+ only). Target: Col3/Col4 < 0.2373.", 0)

    d, msg = BASE.load_prep(a.clean_npz, a.daily_csv); log(f"  {msg}", 1)
    if d is None: return 1
    st = BASE.build_split_target(d, qcfg.RIDGE_ALPHAS)
    log(f"  split from {st['split_src']}: train={int(st['trm'].sum())} test={int(st['tem'].sum())}", 1)
    alphas = qcfg.RIDGE_ALPHAS
    trm, tem, valid = st["trm"], st["tem"], st["valid"]

    # rich features (same as step 1)
    feats, names = CD.build_feats(d["log_rv_var"], d["rvq"], d["rva"], d["ret"], d["absret"])
    Z = BASE.standardize(feats, trm)

    # macro features (FRED). For INJECTION keep only full-coverage columns; VIX stays for the classical readout.
    macro_inject_cols = []
    if not a.no_macro:
        index = pd.date_range(a.start, periods=a.n_months, freq="ME")
        try:
            Mz, mlabels, vix_start = RPb.build_macro(index, trm, tem, valid, a.csv_dir)
            # append macro to the pool; remember each macro's column index + its FRED id (for coverage gating)
            macro_base = Z.shape[1]
            Z = np.hstack([Z, Mz]); names = names + list(mlabels)
            id_to_col = {sid: macro_base + i for i, sid in enumerate(HP.MACRO_COLS)}
            vix_cov = (a.n_months - vix_start) / a.n_months * 100.0
            log(f"  macro added ({len(mlabels)}): {list(mlabels)}", 1)
            log(f"  VIX coverage {vix_cov:.0f}% (1990+); VIX EXCLUDED from reservoir injection.", 1)
            macro_inject_cols = [id_to_col[s] for s in INJECT_ELIGIBLE if s in id_to_col]
        except Exception as e:                              # noqa: BLE001
            log(f"  [macro fetch failed: {type(e).__name__}: {e}] -> --no-macro behaviour (collapses to step 1).", 1)
    else:
        log("  --no-macro: collapses to step 1 (no macro injected).", 1)

    # classical readout features: forward-select over the WHOLE pool (rich + macro incl. VIX). Macro may drop.
    sel_classical, _ = RR.forward_select(Z, st["y_fit"], np.where(trm)[0], alphas, max_feats=10)
    rich_sel = [i for i in sel_classical if i < feats.shape[1]]   # rich-only, in selection order, for injection
    raw_lag_idx = [names.index(n) for n in ("RVlag1", "RVlag2", "RVlag3")]
    log(f"  classical forward-selected: {[names[i] for i in sel_classical]}", 1)
    admitted = [names[i] for i in sel_classical if i >= feats.shape[1]]
    log(f"  -> macro admitted by LINEAR selection: {admitted if admitted else 'NONE (so injection is the only path)'}", 1)
    log("-" * 92)

    ds = [a.d] if a.d else [2, 4]
    results, allrows = [], []
    for dd in ds:
        n_rich, n_macro, mem = CFG[dd]
        if a.macro_inject is not None: n_macro = a.macro_inject
        if a.n_memory is not None: mem = a.n_memory
        # build the reservoir injection: top rich features + forced macro channels (full-coverage only)
        inj_rich = list(rich_sel[:n_rich]) or list(np.array(raw_lag_idx)[:max(1, n_rich)])
        inj_macro = macro_inject_cols[:n_macro] if not a.no_macro else []
        inject_idx = inj_rich + inj_macro
        if inj_macro:
            log(f"d={dd}: FORCE-INJECTING macro -> {[names[i] for i in inj_macro]} "
                f"(+ rich {[names[i] for i in inj_rich]})", 1)
        r = BASE.run_d(dd, inject_idx, mem, Z, names, sel_classical, raw_lag_idx, st["y_fit"], st["fit_norm"],
                       st["rv_true"], st["mult"], valid, trm, tem, st["scored"], alphas,
                       a.g, a.tau, a.K, a.seed, multiscale, a.allow_big,
                       phase="bestprep02_rcx", logsink=allrows)
        if r: results.append(r)
        log("-" * 92)

    if len(results) == 2:
        r2 = next(r for r in results if r["d"] == 2); r4 = next(r for r in results if r["d"] == 4)
        log("QUDIT EFFICIENCY (best column per d, iso-D=64):", 0)
        log(f"  d=2 (D={r2['D']}): best={r2['best']:.4f}   d=4 (D={r4['D']}): best={r4['best']:.4f}", 1)
    best_all = min((r["best"] for r in results), default=float("nan"))
    log("=" * 92)
    log(f"OVERALL BEST = {best_all:.4f}   vs floor 0.2373, ESN 0.3080, Li 0.2198", 0)
    log("  Read: if macro-through-reservoir still ties the floor, Li's macro lever does not transfer to "
        "our data even nonlinearly (honest negative). If it beats it, 8-seed CI (42-49) before claiming.", 1)
    log("=" * 92)

    xai_lines = [f"qrc_bestprep_02_rcx_multi v{__version__} -- run {date.today().isoformat()} {_ts()}",
                 "WHAT: step 1 PLUS Li's biggest lever -- exogenous MACRO force-injected INTO the reservoir",
                 "  (the nonlinear RCX test), multi-scale, at the same matched iso-D=64 cells as step 1.",
                 f"PARAMS: g={a.g} tau={a.tau} K={a.K} seed={a.seed} multiscale={multiscale} no_macro={a.no_macro}",
                 f"SPLIT: {st['split_src']}, train={int(trm.sum())} test={int(tem.sum())}",
                 f"FORWARD-SELECTED (classical): {[names[i] for i in sel_classical]}",
                 f"MACRO ADMITTED BY LINEAR SELECTION: {admitted if admitted else 'NONE'}", "RESULTS:"]
    for r in results:
        xai_lines.append(f"  d={r['d']} D={r['D']}: Col1={r['col1']:.4f} Col2={r['col2']:.4f} "
                         f"Col3={r['col3']:.4f} Col4={r['col4']:.4f} -> {r['verdict']}")
    xai_lines += ["READ: Col3 here injects a macro channel that step 1 never saw. If Col3/Col4 drop below",
                  "  step 1's numbers, macro helps NONLINEARLY (Li's lever transfers). If they match step 1,",
                  "  macro does not transfer even through the reservoir -- an honest negative. The hoped-for",
                  "  >12% improvement is the hypothesis under test here, NOT a guarantee. 8-seed CI before any claim.",
                  f"LOGGED: {len(allrows)} rows appended to experiments_log.csv (phase=bestprep02_rcx)"]
    BASE.write_xai(__file__, xai_lines)
    log(f"  experiments_log.csv: appended {len(allrows)} rows (phase=bestprep02_rcx)", 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
