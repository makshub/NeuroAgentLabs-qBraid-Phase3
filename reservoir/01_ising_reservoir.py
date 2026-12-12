#!/usr/bin/env python3
"""
reservoir/01_ising_reservoir.py
-------------------------------
Drive the fully-connected transverse-field Ising reservoir (Variant A, the Li et
al. replication baseline) over a dataset's encoded angles and save the per-step
feature matrix <Z_i>.

Single evolution time tau (default qrc_config.TAU_BASELINE). For the multi-
timescale variant use 05_multiscale.py.

Examples:
    python reservoir/01_ising_reservoir.py --dataset sp500
    python reservoir/01_ising_reservoir.py --dataset noaa --station london
    python reservoir/01_ising_reservoir.py --dataset mnist --limit 2000

Output: data/processed/reservoir_features_<tag>.npz
  stream : features (T, n), y (T,), train_mask, test_mask, washout
  perseq : X_train (N,n), y_train, X_test (M,n), y_test
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reservoir_runner as R          # noqa: E402
from qrc_engine import QRCReservoir    # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="sp500", choices=["sp500", "noaa", "mnist"])
    ap.add_argument("--station", default="singapore")
    ap.add_argument("--model", default="ising", choices=["ising", "heisenberg"])
    ap.add_argument("--tau", type=float, default=R.qcfg.TAU_BASELINE)
    ap.add_argument("--limit", type=int, default=2000, help="mnist: #samples per split")
    args = ap.parse_args()

    enc = R.load_encoded()
    params = R.make_params(args.model, args.tau)
    res = QRCReservoir(params)
    tag = args.dataset + (f"_{args.station}" if args.dataset == "noaa" else "")
    print(f"[run] {args.model} reservoir  n={params.n} (in={params.n_input},mem={params.n_memory})"
          f"  tau={args.tau}  washout={params.washout}")

    mode, a, b, c, d = R.get_dataset(enc, args.dataset, args.station)

    if mode == "stream":
        feats = R.run_stream(res, a)                       # (T, n)
        out = dict(features=feats, y=b, train_mask=c, test_mask=d,
                   washout=np.int64(params.washout), n_qubits=np.int64(params.n))
        print(f"[ok] features {feats.shape}  range=[{feats.min():.3f},{feats.max():.3f}]"
              f"  train={int(c.sum())} test={int(d.sum())}")
    else:  # perseq (mnist): a=train_angles,b=y_train,c=test_angles,d=y_test
        Xtr = R.run_perseq(res, a, args.limit)
        Xte = R.run_perseq(res, c, args.limit)
        out = dict(X_train=Xtr, y_train=b[:len(Xtr)], X_test=Xte, y_test=d[:len(Xte)],
                   n_qubits=np.int64(params.n))
        print(f"[ok] X_train {Xtr.shape}  X_test {Xte.shape}"
              f"  range=[{Xtr.min():.3f},{Xtr.max():.3f}]")

    R.dcfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = R.dcfg.PROCESSED_DIR / f"reservoir_features_{tag}.npz"
    np.savez(path, **out)
    print(f"[saved] {path}")


if __name__ == "__main__":
    main()
