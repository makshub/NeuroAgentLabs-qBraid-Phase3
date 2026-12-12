#!/usr/bin/env python3
"""
training/02_har_baseline.py
---------------------------
HAR-RV classical baseline (Corsi, 2009) for S&P 500 realised-volatility forecasting
-- the benchmark Li et al. compare against. Adapted to the MONTHLY log-RV series:
the next-month value is regressed (ordinary least squares) on three heterogeneous
components of the recent series:

    y_t = b0 + b1 * RV_t        (short  : last month)
              + b3 * mean(RV_{t-2..t})   (medium: last quarter, 3 months)
              + b12 * mean(RV_{t-11..t}) (long  : last year, 12 months)

Scored on the SAME test split as the QRC so the comparison is apples-to-apples.
Emits 02_har_baseline_xai.txt on completion.

version: 1.1.1
CHANGELOG
  1.1.1  (2026-06-25) Added internal version + writes verified HAR-RV to the single
         source of truth (config/config_baseline_db.py record()). No model change.

    python training/02_har_baseline.py
"""

from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "config"))
import data_config as dcfg            # noqa: E402
from xai_report import write_xai, fmt_metrics_table   # noqa: E402


def rmse(y, p): return float(np.sqrt(np.mean((y - p) ** 2)))
def mae(y, p):  return float(np.mean(np.abs(y - p)))
def r2(y, p):   return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
def corr(y, p):
    return 0.0 if (y.std() < 1e-12 or p.std() < 1e-12) else float(np.corrcoef(y, p)[0, 1])
def qlike(rv, h):
    rv = np.clip(rv, 1e-12, None); h = np.clip(h, 1e-12, None); r = rv / h
    return float(np.mean(r - np.log(r) - 1))


def har_features(x: np.ndarray) -> np.ndarray:
    T = len(x)
    f1 = x.copy()
    f3 = np.array([x[max(0, t - 2):t + 1].mean() for t in range(T)])
    f12 = np.array([x[max(0, t - 11):t + 1].mean() for t in range(T)])
    return np.column_stack([f1, f3, f12])


def main() -> None:
    proc = dcfg.SP500["proc_npz"]
    if not proc.exists():
        sys.exit(f"[ABORT] {proc} not found — run data/05_preprocess_ts.py first.")
    d = np.load(proc, allow_pickle=True)
    x = d["x"].astype(float); y = d["y"].astype(float)
    norm_mean, norm_std = float(d["norm_mean"]), float(d["norm_std"])
    tr_idx, te_idx = d["train_idx"], d["test_idx"]

    F = har_features(x)
    valid = np.isfinite(y) & (np.arange(len(y)) >= 11)     # need 12-month lookback
    tr = np.zeros(len(y), bool); tr[tr_idx] = True; tr &= valid
    te = np.zeros(len(y), bool); te[te_idx] = True; te &= valid

    # OLS with intercept (classic HAR estimation)
    Xtr = np.column_stack([np.ones(tr.sum()), F[tr]]); ytr = y[tr]
    beta, *_ = np.linalg.lstsq(Xtr, ytr, rcond=None)
    Xte = np.column_stack([np.ones(te.sum()), F[te]]); yte = y[te]
    pred = Xte @ beta

    persist = x[te]                                        # last value
    meanp = np.full_like(yte, ytr.mean())

    def row(p):
        rv_a = np.exp(yte * norm_std + norm_mean); rv_p = np.exp(p * norm_std + norm_mean)
        return {"rmse": rmse(yte, p), "mae": mae(yte, p), "r2": r2(yte, p),
                "corr": corr(yte, p), "qlike": qlike(rv_a, rv_p)}

    rows = {"train-mean": row(meanp), "persistence": row(persist), "HAR-RV": row(pred)}

    # --- record verified HAR-RV into the SINGLE SOURCE OF TRUTH (config_baseline_db) ---
    # config/ is already on sys.path (added at top). We record HAR-RV only; the canonical
    # train-mean (arithmetic mean of variance, 0.9034) is recorded by the ESN/load_task
    # ladder -- this script's train-mean uses a different (log-space) definition.
    from config_baseline_db import record as _record
    _record("HAR-RV", qlike=rows["HAR-RV"]["qlike"], n_train=int(tr.sum()), n_test=int(te.sum()),
            role="BENCHMARK", source=__file__, notes="Corsi 2009; OLS log-RV; 12-mo lookback")

    # pull in the QRC readout result if available, for the headline comparison
    qrc = None
    for cand in ["readout_reservoir_features_sp500_multiscale_poly.json",
                 "readout_reservoir_features_sp500_poly.json",
                 "readout_reservoir_features_sp500.json"]:
        jp = dcfg.PROCESSED_DIR / cand
        if jp.exists():
            j = json.loads(jp.read_text())
            qk = [k for k in j if k.startswith("QRC")][0]
            variant = "multiscale" if "multiscale" in cand else ("poly" if "poly" in cand else "single")
            rows[f"QRC-ridge ({variant})"] = j[qk]
            qrc = j[qk]; break

    cols = ["rmse", "mae", "r2", "corr", "qlike"]
    table = fmt_metrics_table(rows, cols)
    print(f"\n  HAR-RV vs baselines  (train={int(tr.sum())} test={int(te.sum())})")
    print(table)

    dcfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(dcfg.PROCESSED_DIR / "har_baseline_sp500.npz",
             pred=pred, y_true=yte, beta=beta)
    (dcfg.PROCESSED_DIR / "har_baseline_sp500.json").write_text(json.dumps(rows, indent=2))

    # ---- interpretation text (computed from THIS run) ----------------------
    har, per = rows["HAR-RV"], rows["persistence"]
    interp = [
        f"HAR-RV achieves test R2={har['r2']:.3f}, RMSE={har['rmse']:.4f}, "
        f"QLIKE={har['qlike']:.4f} on {int(te.sum())} held-out months.",
        f"Versus the naive persistence baseline (R2={per['r2']:.3f}, QLIKE={per['qlike']:.4f}), "
        f"HAR { 'improves' if har['qlike'] < per['qlike'] else 'does not improve' } QLIKE by "
        f"{100*(per['qlike']-har['qlike'])/per['qlike']:+.1f}%.",
        "HAR-RV is a STRONG classical benchmark: it encodes the well-known long-memory / "
        "volatility-clustering structure of RV via short+medium+long moving averages. "
        "Beating it (not just persistence) is the bar Li et al. set.",
    ]
    if qrc is not None:
        dq = 100 * (har["qlike"] - qrc["qlike"]) / har["qlike"]
        dr = 100 * (har["rmse"] - qrc["rmse"]) / har["rmse"]
        interp.append(
            f"HEADLINE: the quantum reservoir (QRC-ridge) scores QLIKE={qrc['qlike']:.4f}, "
            f"RMSE={qrc['rmse']:.4f}, R2={qrc['r2']:.3f}. Relative to HAR-RV that is "
            f"{dq:+.1f}% QLIKE and {dr:+.1f}% RMSE "
            f"({'QRC better' if dq>0 else 'HAR better'}). Li et al. report ~8% QLIKE gain over HAR.")
    else:
        interp.append("Run the QRC readout (training/01_ridge_readout.py) first to populate "
                      "the QRC-vs-HAR headline comparison here.")

    write_xai(
        script_file=__file__,
        title="HAR-RV baseline for S&P 500 realised-volatility forecasting",
        purpose=("Fit the classical HAR-RV model (Corsi 2009) on monthly log realised "
                 "volatility and score it on the same held-out test months as the quantum "
                 "reservoir, to provide the benchmark Li et al. (2025) compare against."),
        inputs={"data/processed/sp500_processed.npz": "normalised log-RV series x, "
                "forward-shifted target y, train/test indices, normalisation mean/std",
                "model": "OLS (least squares), 3 HAR components (1, 3, 12-month averages)",
                "split": f"train={int(tr.sum())} months, test={int(te.sum())} months (time-ordered)"},
        method=[
            "Build 3 heterogeneous features per month: last month, last-quarter mean, "
            "last-year mean of the log-RV series.",
            "Estimate coefficients by ordinary least squares on the TRAIN months only "
            "(b0 intercept + b1,b3,b12).",
            "Predict the test months and score RMSE/MAE/R2/correlation in normalised "
            "log-RV space, plus QLIKE on back-transformed realised volatility exp(.).",
            "Compare against train-mean and persistence baselines and (if present) the "
            "saved QRC-ridge result on the identical test set.",
        ],
        outputs={"data/processed/har_baseline_sp500.npz": "test predictions, truths, fitted betas",
                 "data/processed/har_baseline_sp500.json": "metrics for every model row",
                 "02_har_baseline_xai.txt": "this explanation file"},
        results_table=table,
        interpretation=interp,
        glossary=[
            "RMSE  : root-mean-square error (lower better), in normalised log-RV units.",
            "MAE   : mean absolute error (lower better).",
            "R2    : fraction of test variance explained (1=perfect, 0=no better than the "
            "mean, <0=worse than predicting the mean).",
            "corr  : Pearson correlation between forecast and truth (higher better).",
            "QLIKE : quasi-likelihood volatility loss on realised volatility "
            "(lower better); the standard, robust metric for volatility forecasts and the "
            "one Li et al. headline. QLIKE=0 would be a perfect forecast.",
        ],
        caveats=[
            "Monthly HAR uses (1,3,12)-month components, the monthly analogue of Corsi's "
            "daily (1,5,22). With true daily RV a finer HAR could be fit; documented choice.",
            "QLIKE here back-transforms exp(normalised log-RV) as the volatility proxy; "
            "confirm the exact variance-vs-volatility convention before quoting against Li et al.",
            "HAR's train set uses a 12-month lookback vs the QRC's washout; the TEST set is "
            "identical, so the head-to-head test comparison is fair.",
        ],
    )
    print(f"\n  [saved] data/processed/har_baseline_sp500.json")
    print(f"  [xai]   training/02_har_baseline_xai.txt")


if __name__ == "__main__":
    main()
