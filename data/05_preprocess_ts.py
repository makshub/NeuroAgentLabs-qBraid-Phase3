#!/usr/bin/env python3
"""
data/05_preprocess_ts.py
------------------------
Turns the raw fetched arrays into analysis-ready, leak-free supervised arrays
for the QRC encoding stage. Handles the two time-series datasets:

  S&P 500 logRV : z-score (TRAIN moments only) -> clip +/-5 sigma
                  -> 1-step-ahead target (predict next month's normalised logRV)
  NOAA temp     : deseasonalise (day-of-year climatology from TRAIN years only)
                  -> z-score (TRAIN moments) -> clip -> 7-day-ahead target

LEAK-FREE GUARANTEE: every statistic (mean, std, seasonal climatology) is
estimated on TRAIN data only and then applied to the whole series. Targets are
forward shifts, so no future information leaks into the inputs.

MNIST is already encoded to [0, pi] in 03_fetch_mnist.py and needs no
time-series preprocessing, so it is intentionally not handled here.

Inputs : <repo>/data/sp500_logRV.npz , <repo>/data/noaa_temp.npz
Outputs: <repo>/data/processed/sp500_processed.npz
         <repo>/data/processed/noaa_processed.npz
"""

from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# import the single-source-of-truth config (config/ is a sibling of data/)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "config"))
import data_config as cfg          # noqa: E402


# ----------------------------------------------------------------------------- helpers
def _zscore_clip(x: np.ndarray, train_mask: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Z-score using TRAIN moments only, then winsorise at +/- CLIP_SIGMA."""
    mu = float(np.nanmean(x[train_mask]))
    sd = float(np.nanstd(x[train_mask]))
    sd = sd if sd > 1e-12 else 1.0
    z = (x - mu) / sd
    z = np.clip(z, -cfg.CLIP_SIGMA, cfg.CLIP_SIGMA)
    return z, mu, sd


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _update_manifest(name: str, entry: dict) -> None:
    data = json.loads(cfg.MANIFEST.read_text()) if cfg.MANIFEST.exists() else {}
    data[name] = entry
    cfg.MANIFEST.write_text(json.dumps(data, indent=2))


# ----------------------------------------------------------------------------- S&P 500
def process_sp500() -> None:
    d = np.load(cfg.SP500["raw_npz"], allow_pickle=True)
    months, log_rv = d["months"], d["logRV"].astype(np.float64)
    train_idx, test_idx = d["train_idx"], d["test_idx"]

    train_mask = np.zeros(len(log_rv), dtype=bool)
    train_mask[train_idx] = True

    z, mu, sd = _zscore_clip(log_rv, train_mask)

    # 1-step-ahead target: y_t = z_{t+horizon}; last `horizon` rows have no target
    h = cfg.SP500["horizon"]
    target = np.full_like(z, np.nan)
    target[:-h] = z[h:]
    valid = ~np.isnan(target)

    out = cfg.SP500["proc_npz"]
    np.savez(out, months=months, x=z, y=target, valid=valid,
             train_idx=train_idx, test_idx=test_idx,
             norm_mean=mu, norm_std=sd)
    _update_manifest("sp500_processed.npz", {
        "sha256_16": _sha256(out), "n": int(len(z)),
        "n_train": int(train_mask.sum()), "n_test": int(len(test_idx)),
        "norm_mean": mu, "norm_std": sd, "horizon": h,
    })
    print(f"[OK] sp500_processed -> {out}")
    print(f"     n={len(z)}  train={int(train_mask.sum())}  test={len(test_idx)}  "
          f"mu={mu:.3f} sd={sd:.3f}  x[min/max]={z.min():.2f}/{z.max():.2f}")


# ----------------------------------------------------------------------------- NOAA
def _deseasonalise(series: pd.Series, train_mask: np.ndarray) -> np.ndarray:
    """Subtract day-of-year climatology estimated from TRAIN days only."""
    doy = series.index.dayofyear.to_numpy()
    clim = (pd.Series(series.to_numpy()[train_mask], index=doy[train_mask])
            .groupby(level=0).mean())
    clim = clim.reindex(range(1, 367)).interpolate().bfill().ffill()
    return series.to_numpy() - clim.reindex(doy).to_numpy()


def process_noaa() -> None:
    d = np.load(cfg.NOAA["raw_npz"], allow_pickle=True)
    dates = pd.to_datetime([str(x) for x in d["dates"]])
    train_mask, test_mask = d["train_mask"], d["test_mask"]
    h = cfg.NOAA["horizon"]

    saved = {"dates": d["dates"], "train_mask": train_mask, "test_mask": test_mask}
    summary = {}
    for st in cfg.NOAA["stations"]:
        raw = pd.Series(d[st].astype(np.float64), index=dates)
        anom = _deseasonalise(raw, train_mask)        # remove annual cycle
        z, mu, sd = _zscore_clip(anom, train_mask)    # standardise residuals

        target = np.full_like(z, np.nan)
        target[:-h] = z[h:]

        saved[f"{st}_x"] = z
        saved[f"{st}_y"] = target
        summary[st] = {"mu": round(mu, 3), "sd": round(sd, 3)}

    out = cfg.NOAA["proc_npz"]
    np.savez(out, **saved)
    _update_manifest("noaa_processed.npz", {
        "sha256_16": _sha256(out), "n_days": int(len(dates)),
        "stations": cfg.NOAA["stations"], "horizon": h, "norm": summary,
    })
    print(f"[OK] noaa_processed -> {out}")
    for st, s in summary.items():
        print(f"     {st:<10} deseasonalised+zscored  mu={s['mu']} sd={s['sd']}")


def main() -> None:
    cfg.ensure_dirs()
    process_sp500()
    process_noaa()
    print("[done] time-series preprocessing complete -> data/processed/")


if __name__ == "__main__":
    main()
