#!/usr/bin/env python3
"""
experiments/rolling_probe.py
============================
PHASE A0 probe. Tests the lever that the HARX probe pointed us to: the EVALUATION PROTOCOL.
Li et al. (0.2198) re-estimate every model every month (rolling/expanding window). We fit once
(fixed split). This probe isolates that difference, purely classically (HAR/HARX, no reservoir),
and answers two questions cheaply, before any reservoir rebuild:

   (Q1) Does rolling re-estimation move HAR on our data?  (protocol effect)
   (Q2) Does macro help UNDER rolling, where it did not under the fixed split?  (information effect)

It reports four numbers, all variance-QLIKE on the SAME test months:
   (1) HAR  fixed     -- single fit on the fixed train window           [reference ~0.3187]
   (2) HAR  rolling   -- refit each test month on the expanding past    [Q1: protocol]
   (3) HARX rolling   -- HAR + FRED macros, refit each month            [Q2: macro under rolling]
   (4) HARX rolling, VIX-era -- training restricted to the VIX period (1990+) so VIX is
       fully present, not 78% imputed                                   [Q2b: give VIX a fair shot]

Same alpha (selected once on the fixed train, blocked-CV) is used for fixed AND rolling, so the
ONLY thing that changes between (1) and (2) is the protocol. Leak-free throughout: the readout for
test month t is fit only on months < t; macro features use the value known at t-1 (shift by one).

DATA: macro variants (3)(4) pull FRED via harx_probe.fetch_fred (NETWORK -> run on the real
machine). (1)(2) need NO network, so the protocol question always gets answered. --no-macro skips
FRED entirely; --csv-dir uses pre-downloaded CSVs.

RUN (on the real machine)
  python experiments/rolling_probe.py
  python experiments/rolling_probe.py --no-macro        # protocol question only, no network
  python experiments/rolling_probe.py --csv-dir data/fred_csv

CHANGELOG
  1.1.1  initial: fixed-vs-rolling HAR + HARX-rolling + VIX-era rolling, shared-alpha protocol
         isolation, leak-free expanding window, decision gates. Reuses robust_readout (ridge/qlike/
         har_features) and harx_probe (FRED fetch/align). Classical only.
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
import robust_readout as RR                     # noqa: E402
import harx_probe as HP                         # noqa: E402  (fetch_fred, align_monthly, SERIES, ...)
import pandas as pd                             # noqa: E402


def _ts(): return time.strftime("%H:%M:%S")
def log(m="", i=0): print(f"[{_ts()}] {'  '*i}{m}", flush=True)
def xai(m, i=1): log(f"XAI> {m}", i)


def select_alpha(pool, y, fit_idx, alphas, n_folds=4):
    """Pick alpha by blocked-CV (mean MSE) on the given training indices. Frozen for fixed+rolling."""
    folds = np.array_split(fit_idx, n_folds)
    best = (alphas[len(alphas) // 2], np.inf)
    for al in alphas:
        errs = []
        for fi in range(n_folds):
            val = folds[fi]
            tr = np.concatenate([folds[j] for j in range(n_folds) if j != fi])
            if len(tr) < 5 or len(val) < 2:
                continue
            mu = pool[tr].mean(0); sd = pool[tr].std(0); sd[sd < 1e-12] = 1.0
            Xtr = (pool[tr] - mu) / sd; ymu = y[tr].mean()
            w = RR.ridge_fit(Xtr, y[tr] - ymu, al)
            pv = ((pool[val] - mu) / sd) @ w + ymu
            errs.append(float(np.mean((y[val] - pv) ** 2)))
        if errs and np.mean(errs) < best[1]:
            best = (al, float(np.mean(errs)))
    return best[0]


def fit_predict(pool, y, fit_mask, pred_idx, alpha):
    """Standardize on fit_mask, ridge-fit, return raw prediction at each index in pred_idx."""
    Xtr = pool[fit_mask]; ytr = y[fit_mask]
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd < 1e-12] = 1.0
    w = RR.ridge_fit((Xtr - mu) / sd, ytr - ytr.mean(), alpha)
    out = {}
    for t in pred_idx:
        out[t] = float(((pool[t] - mu) / sd) @ w + ytr.mean())
    return out


def qlike_on(y, preds, test_idx, norm):
    nm, ns = norm
    p = np.array([preds[t] for t in test_idx])
    return RR.qlike(np.exp(y[test_idx] * ns + nm), np.exp(np.clip(p * ns + nm, -30, 30)))


def eval_fixed(pool, y, trm, tem, alpha, norm):
    """Single fit on the fixed train; predict the fixed test."""
    test_idx = np.where(tem)[0]
    preds = fit_predict(pool, y, trm, test_idx, alpha)
    return qlike_on(y, preds, test_idx, norm)


def eval_rolling(pool, y, valid, tem, alpha, norm, train_start=0):
    """Expanding window: for each test month t, fit on valid months in [train_start, t); predict t."""
    T = len(y); ar = np.arange(T)
    test_idx = np.where(tem)[0]
    preds = {}
    for t in test_idx:
        fit_mask = valid & (ar >= train_start) & (ar < t)
        if fit_mask.sum() < 30:                                # need a minimal history
            preds[t] = np.nan; continue
        preds[t] = fit_predict(pool, y, fit_mask, [t], alpha)[t]
    return qlike_on(y, preds, test_idx, norm)


def build_macro(index, trm, tem, valid, csv_dir):
    """Return (Mz (T,n), labels, vix_start_idx) using harx_probe's fetch/align; leak-free shift."""
    raw = {}
    for sid, (tf, lab) in HP.SERIES.items():
        s = HP.fetch_fred(sid, csv_dir)
        raw[sid] = HP.align_monthly(s, index, tf)
    feats = {k: raw[k] for k in ("INDPRO", "UNRATE", "VIXCLS")}
    for name, fn in HP.DERIVED.items():
        feats[name] = fn(raw)
    M_raw = np.column_stack([feats[c] for c in HP.MACRO_COLS])
    M = np.full_like(M_raw, np.nan); M[1:] = M_raw[:-1]        # shift: feature at t = value at t-1
    Mtr = M[trm]
    mu = np.nanmean(Mtr, axis=0); sd = np.nanstd(Mtr, axis=0); sd[~np.isfinite(sd) | (sd < 1e-12)] = 1.0
    Mz = (M - mu) / sd; Mz[~np.isfinite(Mz)] = 0.0
    vix_col = HP.MACRO_COLS.index("VIXCLS")
    real = np.isfinite(M[:, vix_col])
    vix_start = int(np.argmax(real)) if real.any() else 0
    return Mz, [HP.MACRO_LABEL[c] for c in HP.MACRO_COLS], vix_start


def main():
    ap = argparse.ArgumentParser(description="A0 rolling-window probe (protocol + macro-under-rolling).")
    ap.add_argument("--no-macro", dest="no_macro", action="store_true", help="protocol only; skip FRED")
    ap.add_argument("--csv-dir", dest="csv_dir", default=None, help="offline FRED CSV dir")
    ap.add_argument("--start", default="1950-01-31"); ap.add_argument("--n-months", dest="n_months", type=int, default=816)
    a = ap.parse_args()

    log("=" * 84); log(f"ROLLING-WINDOW PROBE (A0)  v{__version__}  (fixed vs rolling; macro under rolling)")
    log("=" * 84)
    xai("classical HAR/HARX only -- no reservoir. (1) HAR fixed vs (2) HAR rolling isolates the "
        "PROTOCOL effect (the thing that separates us from Li). (3)(4) test whether macro helps once "
        "we evaluate the way Li does. Same alpha for fixed+rolling so only the protocol changes.", 0)

    task = S.load_task()
    y, norm = task["y"], task["norm"]
    T = len(y); wash = qcfg.WASHOUT; ar = np.arange(T)
    valid = (ar >= wash) & np.isfinite(y)
    trm = task["train"] & valid
    tem = task["test"] & valid
    alphas = qcfg.RIDGE_ALPHAS
    har = RR.har_features(y, lags=(1, 3, 12))
    log(f"  task: T={T} train={int(trm.sum())} test={int(tem.sum())} HAR(locked)={task['har_qlike']:.4f} "
        f"persistence={task['baselines']['persistence']:.4f}", 1)
    log("-" * 84)

    # alpha frozen on the fixed train (HAR pool) -> used for both fixed and rolling HAR
    a_har = select_alpha(har, y, np.where(trm)[0], alphas)
    q1 = eval_fixed(har, y, trm, tem, a_har, norm)
    q2 = eval_rolling(har, y, valid, tem, a_har, norm, train_start=0)
    log(f"  (1) HAR  fixed      QLIKE = {q1:.4f}   (alpha={a_har:g})", 1)
    log(f"  (2) HAR  rolling    QLIKE = {q2:.4f}   delta vs fixed = {q2 - q1:+.4f}", 1)
    protocol_gain = q1 - q2

    q3 = q4 = None
    if not a.no_macro:
        try:
            index = pd.date_range(a.start, periods=a.n_months, freq="ME")
            Mz, labels, vix_start = build_macro(index, trm, tem, valid, a.csv_dir)
            harx = np.column_stack([har, Mz])
            a_hx = select_alpha(harx, y, np.where(trm)[0], alphas)
            q3 = eval_rolling(harx, y, valid, tem, a_hx, norm, train_start=0)
            q4 = eval_rolling(harx, y, valid, tem, a_hx, norm, train_start=vix_start)
            log(f"  (3) HARX rolling   QLIKE = {q3:.4f}   delta vs HAR-rolling = {q3 - q2:+.4f}", 1)
            log(f"  (4) HARX rolling, VIX-era (train>= idx {vix_start})  QLIKE = {q4:.4f}   "
                f"delta vs HAR-rolling = {q4 - q2:+.4f}", 1)
        except Exception as e:                                  # noqa: BLE001
            log(f"  [macro skipped] {type(e).__name__}: {e}", 1)
            log("  -> network blocked? re-run on the real machine or use --csv-dir. Protocol result "
                "(1)(2) above still stands.", 1)

    # verdict / gates
    log("-" * 84); log("VERDICT:", 0)
    if protocol_gain > 0.01:
        log(f"  PROTOCOL HELPS: rolling beats fixed by {protocol_gain:.4f} on HAR. -> ADOPT rolling as "
            f"the Li-comparable protocol; re-baseline the whole wall under it (keep fixed as honest 2nd).", 1)
    elif protocol_gain > 0.002:
        log(f"  PROTOCOL HELPS MILDLY ({protocol_gain:.4f}). Worth adopting; gains modest.", 1)
    else:
        log(f"  PROTOCOL ~NEUTRAL ({protocol_gain:+.4f}). Rolling does not move HAR on our data -- a key "
            f"negative: Li's edge is then NOT mainly protocol. Re-examine feature set / their exact setup.", 1)
    if q3 is not None:
        best_macro = min(q3, q4)
        if best_macro < q2 - 0.01:
            log(f"  MACRO HELPS UNDER ROLLING: best HARX-rolling {best_macro:.4f} beats HAR-rolling "
                f"{q2:.4f} by {q2 - best_macro:.4f}. -> macro is back IN, under rolling. Build Phase A2 "
                f"(forward-selection HARX) then feed it through the reservoir (Phase B).", 1)
        elif best_macro < q2 - 0.002:
            log(f"  MACRO HELPS MILDLY under rolling ({q2 - best_macro:.4f}). VIX-era variant was "
                f"{'better' if q4 < q3 else 'not better'} -> {'prioritize VIX' if q4 < q3 else 'macros marginal'}.", 1)
        else:
            log(f"  MACRO STILL DOES NOT HELP even under rolling. Strong negative: on our data the FRED "
                f"macros add no value. Honest path = RV-only reservoir + protocol + d-efficiency vs ESN; "
                f"stop treating 0.2198 (their macro+rolling number) as a like-for-like target.", 1)
    log("-" * 84)
    log("NEXT: if protocol helps, the new floor is HAR-rolling (and/or HARX-rolling). Re-baseline ESN/"
        "HAR under rolling, then run the four-column reservoir matrix against that floor.", 1)
    log("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
