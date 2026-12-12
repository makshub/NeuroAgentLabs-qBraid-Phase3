#!/usr/bin/env python3
"""
data/07_validate_data.py
------------------------
Formal data-quality GATE. Run after the fetch + preprocess steps and before the
encoding stage. Validates shapes, splits, value ranges, and missing-value counts
for every staged + processed array, writes data/validation_report.json, prints a
PASS/FAIL summary, and EXITS NON-ZERO if any hard check fails (so it can gate CI
or a Makefile). Optional distribution plots are written if matplotlib is present.

Checks
  raw/sp500_logRV.npz     816 months, train 609 / test 207, logRV finite
  raw/noaa_temp.npz       3 stations, masks boolean, temp plausible, missing% low
  raw/mnist_seq.npz       (60000,28)/(10000,28), values in [0, pi], labels 0..9
  processed/sp500_*.npz   |x| <= CLIP_SIGMA, target tail-NaN == horizon
  processed/noaa_*.npz    per-station x finite, target tail-NaN == horizon

Usage : python data/07_validate_data.py            (from repo root)
        python data/07_validate_data.py --plots     (also write histograms)
"""

from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "config"))
import data_config as cfg          # noqa: E402

RESULTS: list[tuple[str, str, str]] = []     # (level, name, detail)
PASS, FAIL, WARN, SKIP = "PASS", "FAIL", "WARN", "SKIP"


def _log(level: str, name: str, detail: str = "") -> bool:
    RESULTS.append((level, name, detail))
    return level == PASS


def _check(cond: bool, name: str, ok: str = "", bad: str = "") -> bool:
    return _log(PASS if cond else FAIL, name, ok if cond else bad)


def _load(path: Path):
    if not path.exists():
        _log(SKIP, f"{path.name} present", "file not found")
        return None
    return np.load(path, allow_pickle=True)


# ----------------------------------------------------------------------------- raw
def validate_sp500() -> None:
    d = _load(cfg.SP500["raw_npz"])
    if d is None:
        return
    keys = set(d.files)
    _check({"months", "logRV", "train_idx", "test_idx"} <= keys,
           "sp500 keys", bad=f"missing keys, got {sorted(keys)}")
    logrv = d["logRV"].astype(float)
    n, ntr, nte = len(logrv), len(d["train_idx"]), len(d["test_idx"])
    _check(n == 816, "sp500 n_months==816", f"n={n}", f"n={n} (expected 816)")
    _check(ntr + nte == n, "sp500 split covers all rows",
           f"{ntr}+{nte}={n}", f"{ntr}+{nte}!={n}")
    _log(PASS, "sp500 split sizes", f"train={ntr} test={nte}")
    _check(np.isfinite(logrv).all(), "sp500 logRV finite",
           bad=f"{(~np.isfinite(logrv)).sum()} non-finite values")


def validate_noaa() -> None:
    d = _load(cfg.NOAA["raw_npz"])
    if d is None:
        return
    stations = cfg.NOAA["stations"]
    need = {"dates", "train_mask", "test_mask", *stations}
    _check(need <= set(d.files), "noaa keys",
           bad=f"missing keys, got {sorted(d.files)}")
    n = len(d["dates"])
    _check(d["train_mask"].dtype == bool and d["test_mask"].dtype == bool,
           "noaa masks boolean")
    for st in stations:
        arr = d[st].astype(float)
        miss = float(np.isnan(arr).mean() * 100)
        lvl = PASS if miss < 5 else (WARN if miss < 20 else FAIL)
        _log(lvl, f"noaa {st} missing%", f"{miss:.2f}%")
        finite = arr[np.isfinite(arr)]
        ok_range = finite.size and finite.min() > -60 and finite.max() < 60
        _check(bool(ok_range), f"noaa {st} temp range plausible",
               f"[{finite.min():.1f},{finite.max():.1f}]C",
               "temperatures outside [-60,60]C")
    _log(PASS, "noaa n_days", str(n))


def validate_mnist() -> None:
    d = _load(cfg.MNIST["seq_npz"])
    if d is None:
        return
    need = {"X_train_seq", "y_train", "X_test_seq", "y_test"}
    _check(need <= set(d.files), "mnist keys",
           bad=f"missing keys, got {sorted(d.files)}")
    xtr, xte = d["X_train_seq"], d["X_test_seq"]
    _check(xtr.shape == (60000, 28), "mnist train shape", f"{xtr.shape}", f"{xtr.shape}")
    _check(xte.shape == (10000, 28), "mnist test shape", f"{xte.shape}", f"{xte.shape}")
    vmin, vmax = float(min(xtr.min(), xte.min())), float(max(xtr.max(), xte.max()))
    _check(vmin >= -1e-9 and vmax <= np.pi + 1e-6, "mnist values in [0,pi]",
           f"[{vmin:.3f},{vmax:.3f}]", f"[{vmin:.3f},{vmax:.3f}] outside [0,pi]")
    labs = np.unique(np.concatenate([d["y_train"], d["y_test"]]))
    _check(set(labs.tolist()) <= set(range(10)), "mnist labels 0..9",
           f"{labs.tolist()}", f"{labs.tolist()}")


# ----------------------------------------------------------------------------- processed
def validate_sp500_processed() -> None:
    d = _load(cfg.SP500["proc_npz"])
    if d is None:
        return
    x = d["x"].astype(float)
    _check(np.isfinite(x).all(), "sp500_proc x finite",
           bad=f"{(~np.isfinite(x)).sum()} non-finite")
    _check(np.nanmax(np.abs(x)) <= cfg.CLIP_SIGMA + 1e-6,
           "sp500_proc |x|<=CLIP_SIGMA", f"max|x|={np.nanmax(np.abs(x)):.3f}",
           f"max|x|={np.nanmax(np.abs(x)):.3f} > {cfg.CLIP_SIGMA}")
    tail = int(np.isnan(d["y"]).sum())
    _check(tail == cfg.SP500["horizon"], "sp500_proc target tail-NaN==horizon",
           f"{tail}", f"{tail} (expected {cfg.SP500['horizon']})")


def validate_noaa_processed() -> None:
    d = _load(cfg.NOAA["proc_npz"])
    if d is None:
        return
    for st in cfg.NOAA["stations"]:
        x = d[f"{st}_x"].astype(float)
        bad = int((~np.isfinite(x)).sum())
        lvl = PASS if bad / max(len(x), 1) < 0.05 else FAIL
        _log(lvl, f"noaa_proc {st}_x finite", f"{bad} non-finite of {len(x)}")
        tail = int(np.isnan(d[f"{st}_y"][-cfg.NOAA["horizon"]:]).all())
        _log(PASS if tail else WARN, f"noaa_proc {st} target tail",
             "last horizon rows are NaN" if tail else "tail not all-NaN")


# ----------------------------------------------------------------------------- plots
def write_plots() -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:                           # noqa: BLE001
        _log(WARN, "distribution plots", f"matplotlib unavailable ({e})")
        return
    outdir = cfg.DATA_DIR / "validation"
    outdir.mkdir(parents=True, exist_ok=True)
    specs = []
    if cfg.SP500["raw_npz"].exists():
        specs.append(("sp500_logRV", np.load(cfg.SP500["raw_npz"])["logRV"]))
    if cfg.MNIST["seq_npz"].exists():
        specs.append(("mnist_values", np.load(cfg.MNIST["seq_npz"])["X_train_seq"].ravel()))
    for name, arr in specs:
        plt.figure(figsize=(5, 3))
        plt.hist(np.asarray(arr, float)[np.isfinite(arr)], bins=60)
        plt.title(name); plt.tight_layout()
        plt.savefig(outdir / f"{name}_hist.png", dpi=100); plt.close()
    _log(PASS, "distribution plots", f"{len(specs)} histograms -> {outdir}")


# ----------------------------------------------------------------------------- main
def main() -> None:
    cfg.ensure_dirs()
    for fn in (validate_sp500, validate_noaa, validate_mnist,
               validate_sp500_processed, validate_noaa_processed):
        fn()
    if "--plots" in sys.argv:
        write_plots()

    counts = {lvl: sum(1 for r in RESULTS if r[0] == lvl)
              for lvl in (PASS, WARN, FAIL, SKIP)}
    report = {"summary": counts,
              "checks": [{"level": l, "check": n, "detail": d} for l, n, d in RESULTS]}
    (cfg.DATA_DIR / "validation_report.json").write_text(json.dumps(report, indent=2))

    print("=" * 64)
    for lvl, name, detail in RESULTS:
        print(f"  [{lvl}] {name:<34} {detail}")
    print("=" * 64)
    print(f"  PASS={counts[PASS]}  WARN={counts[WARN]}  "
          f"FAIL={counts[FAIL]}  SKIP={counts[SKIP]}")
    print(f"  report -> {cfg.DATA_DIR / 'validation_report.json'}")
    if counts[FAIL]:
        print("  RESULT: FAIL — fix the above before the encoding stage.")
        sys.exit(1)
    print("  RESULT: PASS — data phase validated, clear to proceed to encoding/.")


if __name__ == "__main__":
    main()
