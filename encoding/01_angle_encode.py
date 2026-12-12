#!/usr/bin/env python3
"""
encoding/01_angle_encode.py
---------------------------
First quantum-pipeline stage. Converts the preprocessed features into angle-
encoding rotation angles theta = f * pi  in [0, pi], where f is the feature
MinMax-scaled to [0, 1]. This is the U_enc(x_t) = Ry(theta) injection from
research-doc Eq 2.1 / Sec 3.2, compatible with IBM's native gate set.

LEAK-FREE: the MinMax scaler is FIT ON TRAIN ONLY and applied to all rows; test
values are clipped into [0, 1] so angles always stay in [0, pi].

The output stores per-timestep angles (not full circuits) — the reservoir stage
applies them as Ry rotations, which keeps this step cheap and qubit-count-
independent. A scalar series yields one angle per timestep; MNIST yields a
28-angle sequence per image.

Inputs : data/processed/sp500_processed.npz , data/processed/noaa_processed.npz
         data/mnist_seq.npz
Output : data/processed/encoded_circuits.npz   (angle arrays + scaler params)
"""

from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "config"))
import data_config as cfg          # noqa: E402

PI = np.pi


def _minmax_to_angles(x: np.ndarray, fit_mask: np.ndarray) -> tuple[np.ndarray, float, float]:
    """MinMax-scale using values selected by fit_mask (TRAIN), clip [0,1], -> angles."""
    ref = x[fit_mask]
    ref = ref[np.isfinite(ref)]
    lo, hi = float(ref.min()), float(ref.max())
    rng = hi - lo if hi > lo else 1.0
    f = np.clip((x - lo) / rng, 0.0, 1.0)
    return f * PI, lo, hi


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main() -> None:
    cfg.ensure_dirs()
    out: dict[str, np.ndarray] = {}
    scalers: dict[str, dict] = {}

    # --- S&P 500 (univariate scalar series) ---------------------------------
    if cfg.SP500["proc_npz"].exists():
        d = np.load(cfg.SP500["proc_npz"], allow_pickle=True)
        train_mask = np.zeros(len(d["x"]), dtype=bool)
        train_mask[d["train_idx"]] = True
        ang, lo, hi = _minmax_to_angles(d["x"].astype(float), train_mask)
        out["sp500_angles"] = ang
        out["sp500_y"] = d["y"]
        out["sp500_train_idx"] = d["train_idx"]
        out["sp500_test_idx"] = d["test_idx"]
        scalers["sp500"] = {"min": lo, "max": hi}

    # --- NOAA (per-station univariate) --------------------------------------
    if cfg.NOAA["proc_npz"].exists():
        d = np.load(cfg.NOAA["proc_npz"], allow_pickle=True)
        train_mask = d["train_mask"]
        out["noaa_train_mask"] = train_mask
        out["noaa_test_mask"] = d["test_mask"]
        for st in cfg.NOAA["stations"]:
            ang, lo, hi = _minmax_to_angles(d[f"{st}_x"].astype(float), train_mask)
            out[f"noaa_{st}_angles"] = ang
            out[f"noaa_{st}_y"] = d[f"{st}_y"]
            scalers[f"noaa_{st}"] = {"min": lo, "max": hi}

    # --- MNIST (28-step sequences; fit scaler on all train values) ----------
    if cfg.MNIST["seq_npz"].exists():
        d = np.load(cfg.MNIST["seq_npz"], allow_pickle=True)
        xtr, xte = d["X_train_seq"].astype(float), d["X_test_seq"].astype(float)
        lo, hi = float(xtr.min()), float(xtr.max())
        rng = hi - lo if hi > lo else 1.0
        out["mnist_train_angles"] = np.clip((xtr - lo) / rng, 0, 1) * PI
        out["mnist_test_angles"] = np.clip((xte - lo) / rng, 0, 1) * PI
        out["mnist_y_train"] = d["y_train"]
        out["mnist_y_test"] = d["y_test"]
        scalers["mnist"] = {"min": lo, "max": hi}

    if not out:
        sys.exit("[ABORT] no processed inputs found — run 05_preprocess_ts.py and "
                 "03_fetch_mnist.py first.")

    out_path = cfg.PROCESSED_DIR / "encoded_circuits.npz"
    np.savez(out_path, **out)

    man = json.loads(cfg.MANIFEST.read_text()) if cfg.MANIFEST.exists() else {}
    man["encoded_circuits.npz"] = {
        "sha256_16": _sha256(out_path),
        "encoding": "Ry(f*pi), MinMax[0,1] fit on train",
        "datasets": sorted(scalers), "scalers": scalers,
    }
    cfg.MANIFEST.write_text(json.dumps(man, indent=2))

    # --- report + sanity (all angles must sit in [0, pi]) -------------------
    print(f"[OK] encoded_circuits -> {out_path}")
    bad = 0
    for k, v in out.items():
        if k.endswith("angles"):
            mn, mx = float(np.nanmin(v)), float(np.nanmax(v))
            ok = mn >= -1e-9 and mx <= PI + 1e-6
            bad += (not ok)
            print(f"     {k:<22} shape={v.shape}  range=[{mn:.3f},{mx:.3f}]"
                  f"{'' if ok else '  <-- OUT OF [0,pi]!'}")
    if bad:
        sys.exit(f"[FAIL] {bad} angle array(s) outside [0, pi].")
    print("     all angle arrays within [0, pi] — ready for the reservoir stage.")


if __name__ == "__main__":
    main()
