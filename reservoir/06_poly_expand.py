#!/usr/bin/env python3
"""
reservoir/06_poly_expand.py
---------------------------
Polynomial readout expansion (research-doc Eq 2.2 feature map): take the raw
reservoir features z (the <Z_i>) and append all pairwise products z_i*z_j, giving
m + C(m,2) features. At a single 20-qubit reservoir this is the 20 + 190 = 210 of
the paper; at the density-matrix prototype it scales with the reservoir/multiscale
width.

    python reservoir/06_poly_expand.py --in reservoir_features_sp500.npz

Handles both stream files (key 'features') and per-sequence files ('X_train'/'X_test').
Output: <input>_poly.npz  (aux keys y / masks / labels preserved).
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "config"))
import data_config as dcfg            # noqa: E402


def poly_expand(F: np.ndarray, degree: int = 2) -> np.ndarray:
    """Linear features + (degree==2) all pairwise products. F: (N, m)."""
    if degree != 2:
        return F
    n, m = F.shape
    iu, ju = np.triu_indices(m, k=1)
    pair = F[:, iu] * F[:, ju]                  # (N, C(m,2))
    return np.concatenate([F, pair], axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True,
                    help="reservoir feature npz (name under data/processed or a path)")
    ap.add_argument("--degree", type=int, default=2)
    args = ap.parse_args()

    p = Path(args.inp)
    if not p.exists():
        p = dcfg.PROCESSED_DIR / args.inp
    d = dict(np.load(p, allow_pickle=True))

    if "features" in d:
        m = d["features"].shape[1]
        d["features"] = poly_expand(d["features"], args.degree)
        print(f"[ok] features {m} -> {d['features'].shape[1]} "
              f"(linear {m} + pairwise {d['features'].shape[1]-m})")
    if "X_train" in d:
        m = d["X_train"].shape[1]
        d["X_train"] = poly_expand(d["X_train"], args.degree)
        d["X_test"] = poly_expand(d["X_test"], args.degree)
        print(f"[ok] X_train/X_test {m} -> {d['X_train'].shape[1]} features")

    out = p.with_name(p.stem + "_poly.npz")
    np.savez(out, **d)
    print(f"[saved] {out}")


if __name__ == "__main__":
    main()
