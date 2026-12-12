#!/usr/bin/env python3
"""
reservoir/05_multiscale.py
--------------------------
Multi-timescale parallel reservoirs (research-doc Sec 3.3, Tandon et al.). Run the
Ising reservoir once per evolution time in qrc_config.TAUS and concatenate the
feature matrices, giving len(TAUS) * n features per step. Each sub-reservoir
captures a different temporal scale; the taus are ESP-constrained (see qrc_config).

    python reservoir/05_multiscale.py --dataset sp500

Output: data/processed/reservoir_features_<tag>_multiscale.npz (same schema as 01).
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
    ap.add_argument("--limit", type=int, default=2000)
    args = ap.parse_args()

    enc = R.load_encoded()
    taus = R.qcfg.TAUS
    tag = args.dataset + (f"_{args.station}" if args.dataset == "noaa" else "")
    print(f"[multiscale] taus={taus}  model={args.model}")
    mode, a, b, c, d = R.get_dataset(enc, args.dataset, args.station)

    blocks_tr, blocks_te = [], []
    for tau in taus:
        res = QRCReservoir(R.make_params(args.model, tau))
        if mode == "stream":
            blocks_tr.append(R.run_stream(res, a))
            print(f"   tau={tau}: {blocks_tr[-1].shape}")
        else:
            blocks_tr.append(R.run_perseq(res, a, args.limit))
            blocks_te.append(R.run_perseq(res, c, args.limit))
            print(f"   tau={tau}: train {blocks_tr[-1].shape}")

    if mode == "stream":
        feats = np.concatenate(blocks_tr, axis=1)
        out = dict(features=feats, y=b, train_mask=c, test_mask=d,
                   washout=np.int64(R.qcfg.WASHOUT),
                   n_qubits=np.int64(len(taus) * R.qcfg.N_QUBITS))
        print(f"[ok] multiscale features {feats.shape}")
    else:
        Xtr = np.concatenate(blocks_tr, axis=1)
        Xte = np.concatenate(blocks_te, axis=1)
        out = dict(X_train=Xtr, y_train=b[:len(Xtr)], X_test=Xte, y_test=d[:len(Xte)],
                   n_qubits=np.int64(len(taus) * R.qcfg.N_QUBITS))
        print(f"[ok] multiscale X_train {Xtr.shape}")

    path = R.dcfg.PROCESSED_DIR / f"reservoir_features_{tag}_multiscale.npz"
    np.savez(path, **out)
    print(f"[saved] {path}")


if __name__ == "__main__":
    main()
