#!/usr/bin/env python3
"""
training/01_ridge_readout.py
----------------------------
Classical ridge-regression readout on the quantum reservoir features
(research-doc Eq 2.2):

    W* = argmin_W || Z W - y ||^2 + alpha ||W||^2  =  (Z^T Z + alpha I)^-1 Z^T y

This is the ONLY trained layer — the quantum reservoir is fixed. It produces the
first end-to-end S&P 500 realised-volatility forecast and the Li et al. comparison.

Leak-free protocol:
  * features standardised with stats fit on TRAIN only
  * targets centred by the TRAIN mean
  * ridge alpha chosen on a time-ordered validation tail of the train period
    (no shuffling), then the model is refit on the full train set
  * test period is touched only for final scoring

Baselines for honest comparison: train-mean, and persistence (last value).
For S&P 500 we also report QLIKE on back-transformed realised volatility.

    python training/01_ridge_readout.py --in reservoir_features_sp500.npz
    python training/01_ridge_readout.py --in reservoir_features_sp500_multiscale_poly.npz
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "config"))
import data_config as dcfg            # noqa: E402
import qrc_config as qcfg             # noqa: E402
from xai_report import write_xai, fmt_metrics_table   # noqa: E402


# --- metrics -----------------------------------------------------------------
def rmse(y, p):  return float(np.sqrt(np.mean((y - p) ** 2)))
def mae(y, p):   return float(np.mean(np.abs(y - p)))
def r2(y, p):    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
def corr(y, p):
    if y.std() < 1e-12 or p.std() < 1e-12: return 0.0
    return float(np.corrcoef(y, p)[0, 1])
def qlike(rv, rvhat):
    """QLIKE on positive realised volatility: mean(rv/h - ln(rv/h) - 1) >= 0."""
    rv = np.clip(rv, 1e-12, None); rvhat = np.clip(rvhat, 1e-12, None)
    r = rv / rvhat
    return float(np.mean(r - np.log(r) - 1))


# --- ridge -------------------------------------------------------------------
def ridge_fit(X, y, alpha):
    A = X.T @ X + alpha * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ y)


def select_alpha(Xtr, ytr, alphas, val_frac):
    split = max(1, int(len(Xtr) * (1 - val_frac)))
    Xa, ya, Xv, yv = Xtr[:split], ytr[:split], Xtr[split:], ytr[split:]
    if len(Xv) == 0:
        return alphas[len(alphas) // 2]
    mu = ya.mean()
    best, best_e = alphas[0], np.inf
    for al in alphas:
        W = ridge_fit(Xa, ya - mu, al)
        e = rmse(yv, Xv @ W + mu)
        if e < best_e:
            best, best_e = al, e
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--dataset", default="sp500", choices=["sp500", "noaa"])
    ap.add_argument("--val_frac", type=float, default=0.2)
    args = ap.parse_args()

    p = Path(args.inp)
    if not p.exists():
        p = dcfg.PROCESSED_DIR / args.inp
    d = dict(np.load(p, allow_pickle=True))
    if "features" not in d:
        sys.exit("[ABORT] this readout expects a stream feature file (key 'features').")

    F, y = d["features"], d["y"].astype(float)
    washout = int(d["washout"])
    T = len(y)
    valid = (np.arange(T) >= washout) & np.isfinite(y)
    tr = d["train_mask"].astype(bool) & valid
    te = d["test_mask"].astype(bool) & valid

    Xtr, ytr = F[tr], y[tr]
    Xte, yte = F[te], y[te]

    # standardise on train only
    mu_x = Xtr.mean(0); sd_x = Xtr.std(0); sd_x[sd_x < 1e-12] = 1.0
    Xtr_s = (Xtr - mu_x) / sd_x
    Xte_s = (Xte - mu_x) / sd_x
    y_mu = ytr.mean()

    alpha = select_alpha(Xtr_s, ytr, qcfg.RIDGE_ALPHAS, args.val_frac)
    W = ridge_fit(Xtr_s, ytr - y_mu, alpha)
    pred = Xte_s @ W + y_mu

    # baselines
    mean_pred = np.full_like(yte, y_mu)
    persist = None
    proc = dcfg.SP500["proc_npz"] if args.dataset == "sp500" else dcfg.NOAA["proc_npz"]
    norm_mean = norm_std = None
    if proc.exists() and args.dataset == "sp500":
        pr = np.load(proc, allow_pickle=True)
        x_norm = pr["x"].astype(float)                 # normalised logRV
        persist = x_norm[te]                            # last value predicts next
        norm_mean, norm_std = float(pr["norm_mean"]), float(pr["norm_std"])

    rows = [("train-mean", mean_pred)]
    if persist is not None:
        rows.append(("persistence", persist))
    rows.append((f"QRC-ridge(a={alpha:g})", pred))

    print(f"\n  dataset={args.dataset}  features={F.shape[1]}  "
          f"train={int(tr.sum())} test={int(te.sum())}  alpha={alpha:g}")
    print(f"  {'model':<22}{'RMSE':>9}{'MAE':>9}{'R2':>8}{'corr':>8}" +
          ("{:>10}".format("QLIKE") if norm_mean is not None else ""))
    print("  " + "-" * (54 + (10 if norm_mean is not None else 0)))
    metrics = {}
    for name, pr_ in rows:
        line = f"  {name:<22}{rmse(yte,pr_):>9.4f}{mae(yte,pr_):>9.4f}{r2(yte,pr_):>8.3f}{corr(yte,pr_):>8.3f}"
        m = {"rmse": rmse(yte, pr_), "mae": mae(yte, pr_), "r2": r2(yte, pr_), "corr": corr(yte, pr_)}
        if norm_mean is not None:
            rv_a = np.exp(yte * norm_std + norm_mean)      # back to realised vol
            rv_p = np.exp(pr_ * norm_std + norm_mean)
            q = qlike(rv_a, rv_p); m["qlike"] = q
            line += f"{q:>10.4f}"
        print(line); metrics[name] = m

    out = p.with_name("readout_" + p.stem + ".npz")
    np.savez(out, pred=pred, y_true=yte, alpha=alpha, features=F.shape[1])
    (out.with_suffix(".json")).write_text(json.dumps(metrics, indent=2))
    print(f"\n  [saved] {out}\n          {out.with_suffix('.json')}")

    # ---- explainable-AI report (computed from THIS run) --------------------
    cols = ["rmse", "mae", "r2", "corr"] + (["qlike"] if norm_mean is not None else [])
    table = fmt_metrics_table(metrics, cols)
    qkey = [k for k in metrics if k.startswith("QRC")][0]
    q = metrics[qkey]
    ref_name = "persistence" if "persistence" in metrics else "train-mean"
    ref = metrics[ref_name]
    interp = [
        f"The quantum reservoir + ridge ({qkey}) scores test R2={q['r2']:.3f}, "
        f"RMSE={q['rmse']:.4f}" + (f", QLIKE={q['qlike']:.4f}" if 'qlike' in q else "") +
        f" on {int(te.sum())} held-out points.",
        f"Best reference baseline is '{ref_name}' (R2={ref['r2']:.3f}, RMSE={ref['rmse']:.4f}"
        + (f", QLIKE={ref['qlike']:.4f}" if 'qlike' in ref else "") + ").",
        ("QRC BEATS the baseline" if q['rmse'] < ref['rmse'] else "QRC does NOT beat the baseline")
        + f" on RMSE by {100*(ref['rmse']-q['rmse'])/ref['rmse']:+.1f}%"
        + (f" and on QLIKE by {100*(ref['qlike']-q['qlike'])/ref['qlike']:+.1f}%"
           if 'qlike' in q else "") + ".",
        "R2>0 means the forecast explains real test-set variance (not just the mean). "
        "A QLIKE below persistence indicates genuine volatility-forecasting skill; the "
        "stronger HAR-RV benchmark is scored separately by training/02_har_baseline.py.",
        f"Ridge alpha={alpha:g} was selected on a time-ordered validation tail "
        f"({int(args.val_frac*100)}% of train), then the model was refit on all train data.",
    ]
    write_xai(
        script_file=__file__,
        title=f"Ridge readout on quantum reservoir features ({p.stem})",
        purpose=("Train the single classical readout layer (ridge regression) on the fixed "
                 "quantum-reservoir features and produce the forecast + skill metrics. This is "
                 "the only trained part of the QRC pipeline."),
        inputs={f"feature file": p.name + f"  ({F.shape[1]} features, T={T})",
                "washout": washout, "train/test": f"{int(tr.sum())} / {int(te.sum())} points",
                "alpha grid": qcfg.RIDGE_ALPHAS},
        method=[
            "Mask out washout/burn-in steps and NaN-target tail; split by saved train/test masks.",
            "Standardise features using TRAIN-only mean/std (leak-free); centre target by train mean.",
            "Select ridge alpha on a time-ordered validation tail, refit W=(ZtZ+aI)^-1 Zt y on full train.",
            "Score on the untouched test period; compare against train-mean and persistence baselines.",
        ],
        outputs={out.name: "test predictions, truths, chosen alpha",
                 out.with_suffix('.json').name: "all metric rows",
                 Path(__file__).stem + "_xai.txt": "this explanation file"},
        results_table=table,
        interpretation=interp,
        glossary=[
            "RMSE/MAE : error magnitude (lower better), normalised log-RV units.",
            "R2       : variance explained (1 perfect, 0 = mean, <0 worse than mean).",
            "corr     : forecast-vs-truth Pearson correlation.",
            "QLIKE    : volatility-specific quasi-likelihood loss (lower better; Li et al. metric).",
        ],
        caveats=[
            "QLIKE back-transforms exp(normalised log-RV); confirm variance-vs-volatility "
            "convention before quoting against Li et al.",
            "Persistence is a weak baseline for volatility; HAR-RV (02_har_baseline.py) is the "
            "benchmark that matters for the Li et al. comparison.",
        ],
    )
    print(f"  [xai]   {Path(__file__).stem}_xai.txt")


if __name__ == "__main__":
    main()
