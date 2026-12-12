#!/usr/bin/env python3
"""
experiments/compare_data.py
===========================
The fidelity check found our current RV correlates only ~0.69 with the canonical daily construction
(sum of squared daily log-returns). This harness asks, directly: does forecasting the CLEAN RV (and/
or Li's VOLATILITY-scale target) beat our current 0.2750? It runs the SAME winning model -- rich
features + forward-selection + smeared rolling -- on three data configurations, all scored on the
SAME variance-QLIKE so the numbers are comparable:

  A) CURRENT  : our pipeline's y (load_task)                  -> reproduces ~0.2750
  B) CLEAN-VAR: clean daily log-VARIANCE target               -> is the cleaner RV more forecastable?
  C) CLEAN-VOL: clean daily log-VOLATILITY target (Li's form) -> does fitting the vol scale help?
                (fit log-vol, exp, SQUARE to variance, score variance-QLIKE -> comparable)

Features in B/C are built from the clean daily series: RV lags, RVq/RVa (Li's averages), and the
lagged return/|return| leverage signal. Leak-free; rolling readout with Duan smear (the level fix).

RUN (no network; uses the daily CSV)
  python experiments/compare_data.py --daily-csv data\\raw\\spx_daily.csv

CHANGELOG
  1.1.1  initial: 3-way comparison (current / clean-variance / clean-volatility) of the rich+forward-
         select+smeared-rolling model on a common variance-QLIKE. Reuses prep_data (build_monthly),
         robust_readout (forward_select), qr2_rolling (smeared rolling), rolling_probe (select_alpha).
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


def _ts(): return time.strftime("%H:%M:%S")
def log(m="", i=0): print(f"[{_ts()}] {'  '*i}{m}", flush=True)
def xai(m, i=1): log(f"XAI> {m}", i)


def lag(a, L):
    out = np.full(len(a), np.nan); out[L:] = a[:-L]; return out


def smeared_rolling_var(pool, y_fit, valid, tem, alpha, fit_norm, rv_true_var, square, mult=None):
    """Rolling smeared ridge on y_fit; convert prediction to VARIANCE (square if fitting vol; multiply
    by mult[t] if fitting a per-day-normalized target, mult being known in advance e.g. trading days);
    score variance-QLIKE vs rv_true_var."""
    nm, ns = fit_norm; T = len(y_fit); ar = np.arange(T)
    test_idx = np.where(tem)[0]
    rv_p = np.full(len(test_idx), np.nan)
    for i, t in enumerate(test_idx):
        fit = valid & (ar < t)
        if fit.sum() < 30:
            continue
        X = pool[fit]; yt = y_fit[fit]
        mu = X.mean(0); sd = X.std(0); sd[sd < 1e-12] = 1.0; ymu = yt.mean()
        w = RR.ridge_fit((X - mu) / sd, yt - ymu, alpha)
        ptr = ((X - mu) / sd) @ w + ymu
        smear = float(np.mean(np.exp(np.clip((yt - ptr) * ns, -30, 30))))
        pt = ((pool[t] - mu) / sd) @ w + ymu
        val = np.exp(np.clip(pt * ns + nm, -30, 30)) * smear           # exp(fit space)
        val = val ** 2 if square else val                              # vol -> variance
        if mult is not None:
            val = val * mult[t]                                         # per-day -> total variance
        rv_p[i] = val
    ok = np.isfinite(rv_p)
    rv_a = rv_true_var[test_idx]
    return RR.qlike(rv_a[ok], rv_p[ok])


def build_feats(log_rv_var, rvq, rva, ret, absret):
    """v1 rich feature pool from clean series (leak-free, all strictly past)."""
    cols, names = [], []
    for L in (1, 2, 3, 6, 12):
        cols.append(lag(log_rv_var, L)); names.append(f"RVlag{L}")
    cols.append(lag(np.log(rvq), 1)); names.append("RVq")
    cols.append(lag(np.log(rva), 1)); names.append("RVa")
    cols.append(lag(ret, 1)); names.append("ret")
    cols.append(lag(absret, 1)); names.append("absret")
    return np.column_stack(cols), names


def build_feats_v2(d):
    """v2 rich pool: v1 + downside/upside semivariance, continuous (BV) & jump, trading-day-normalized
    RV, signed jump. All logged where positive, lagged 1 month (strictly past)."""
    M1, names = build_feats(d["log_rv_var"], d["rvq"], d["rva"], d["ret"], d["absret"])
    extra, enames = [], []
    extra.append(lag(np.log(d["rs_minus"]), 1)); enames.append("RSminus")     # downside semivar
    extra.append(lag(np.log(d["rs_plus"]), 1));  enames.append("RSplus")      # upside semivar
    extra.append(lag(np.log(d["cont"]), 1));     enames.append("BVcont")      # continuous (bipower)
    extra.append(lag(np.log(d["jump"] + 1e-10), 1)); enames.append("jump")    # jump component
    extra.append(lag(np.log(d["rv_per_day"]), 1)); enames.append("RVperDay")  # trading-day-normalized
    extra.append(lag(d["signed_jump"], 1));      enames.append("signedJump")
    return np.column_stack([M1] + [e.reshape(-1, 1) for e in extra]), names + enames


def run_config(label, y_fit_raw, rv_true_var, feats, names, trm, tem, valid, alphas, square, mult=None):
    Mz = feats.copy()
    mu = np.nanmean(Mz[trm], 0); sd = np.nanstd(Mz[trm], 0); sd[~np.isfinite(sd) | (sd < 1e-12)] = 1.0
    Mz = (Mz - mu) / sd; Mz[~np.isfinite(Mz)] = 0.0
    nm = float(np.nanmean(y_fit_raw[trm])); ns = float(np.nanstd(y_fit_raw[trm]) or 1.0)
    y = (y_fit_raw - nm) / ns
    sel, a_sel = RR.forward_select(Mz, y, np.where(trm)[0], alphas, max_feats=10)
    q = smeared_rolling_var(Mz[:, sel], y, valid, tem, a_sel, (nm, ns), rv_true_var, square, mult)
    log(f"  {label:22s} QLIKE(variance) = {q:.4f}   selected={[names[i] for i in sel]}", 1)
    return q


def main():
    ap = argparse.ArgumentParser(description="Compare current vs clean RV (variance/volatility).")
    ap.add_argument("--daily-csv", dest="daily_csv", required=True)
    a = ap.parse_args()

    log("=" * 88); log(f"DATA/TARGET COMPARISON  v{__version__}  (rich + fwd-select + smeared rolling)")
    log("=" * 88)
    xai("same winning model, three data configs, common variance-QLIKE. Does the clean daily RV (or "
        "Li's volatility-scale target) beat our current 0.2750? Wall: ESN=0.3080 Li=0.2198.", 0)

    d = PD.build_monthly(a.daily_csv)
    T = len(d["dates"]); ar = np.arange(T); wash = qcfg.WASHOUT
    valid = (ar >= wash) & np.isfinite(d["log_rv_var"])
    alphas = qcfg.RIDGE_ALPHAS

    # masks: prefer the real split from load_task; else reconstruct (train 569 / test 206 post-washout)
    try:
        import scaling_lib as S
        task = S.load_task()
        trm = task["train"] & ((ar >= wash) & np.isfinite(task["y"]))
        tem = task["test"] & ((ar >= wash) & np.isfinite(task["y"]))
        have_current = True
        y_cur = task["y"]; nmc, nsc = task["norm"]
        y_cur_raw = y_cur * nsc + nmc
        log(f"  split from load_task: train={int(trm.sum())} test={int(tem.sum())}", 1)
    except Exception as e:                                  # noqa: BLE001
        split = wash + 569
        trm = valid & (ar < split); tem = valid & (ar >= split) & (ar < split + 206)
        have_current = False
        log(f"  [load_task unavailable: {type(e).__name__}] reconstructed split train={int(trm.sum())} "
            f"test={int(tem.sum())}", 1)

    rv_true = d["rv_var"]                                    # the canonical variance to score against
    feats_v1, names_v1 = build_feats(d["log_rv_var"], d["rvq"], d["rva"], d["ret"], d["absret"])
    feats_v2, names_v2 = build_feats_v2(d)
    log("-" * 88)

    if have_current:
        rv_cur = np.exp(y_cur_raw)
        run_config("A current-y (v1 feat)", y_cur_raw, rv_cur, feats_v1, names_v1, trm, tem, valid, alphas, square=False)
    else:
        log("  A current-y: skipped (run on the real machine for the load_task comparison)", 1)

    log("  -- clean RV, v1 features (the 0.2427 baseline) --", 1)
    run_config("B1 clean-VAR v1", d["log_rv_var"], rv_true, feats_v1, names_v1, trm, tem, valid, alphas, square=False)
    run_config("C1 clean-VOL v1", d["log_rv_vol"], rv_true, feats_v1, names_v1, trm, tem, valid, alphas, square=True)
    log("  -- clean RV, v2 features (semivariance + jump + normalized) --", 1)
    run_config("B2 clean-VAR v2", d["log_rv_var"], rv_true, feats_v2, names_v2, trm, tem, valid, alphas, square=False)
    run_config("C2 clean-VOL v2", d["log_rv_vol"], rv_true, feats_v2, names_v2, trm, tem, valid, alphas, square=True)
    log("  -- clean RV, trading-day-normalized TARGET (forecast per-day var, x n_days back) --", 1)
    log_perday = np.log(d["rv_per_day"])
    run_config("B3 per-day-norm v1", log_perday, rv_true, feats_v1, names_v1, trm, tem, valid, alphas,
               square=False, mult=d["n_days"])

    log("-" * 88)
    log("READ: B2/C2 (v2 features) vs B1 (0.2427). If v2 features lower QLIKE -> the semivariance/jump/"
        "normalization prep helps; make v2 the canonical data. Lowest wins -> put the reservoir on it.", 1)
    log("=" * 88)
    return 0


if __name__ == "__main__":
    sys.exit(main())
