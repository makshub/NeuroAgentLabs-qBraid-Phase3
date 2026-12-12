#!/usr/bin/env python3
"""
reservoir/reservoir_runner.py
-----------------------------
Shared logic for driving the QRC engine over the encoded datasets and saving
aligned feature matrices. Imported by 01_ising_reservoir.py, 02_heisenberg_*,
and 05_multiscale.py (numbered scripts can't be imported, so the reusable code
lives here).

Two run modes:
  * "stream"  (sp500, noaa): one long sequence; features[t] = <Z> after ingesting
               x_t. Returns the full (T, n) matrix; washout/target masking is
               applied by the readout stage using the saved washout + masks.
  * "perseq"  (mnist): many independent short sequences; the reservoir is reset
               per sample and the LAST-step features are the representation.
"""

from __future__ import annotations
import sys
from pathlib import Path

import numpy as np

_CFG = Path(__file__).resolve().parent.parent / "config"
sys.path.insert(0, str(_CFG))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_config as dcfg          # noqa: E402
import qrc_config as qcfg           # noqa: E402
from qrc_engine import QRCReservoir, QRCParams   # noqa: E402

ENCODED = dcfg.PROCESSED_DIR / "encoded_circuits.npz"


def load_encoded() -> dict:
    if not ENCODED.exists():
        sys.exit(f"[ABORT] {ENCODED} not found — run encoding/01_angle_encode.py first.")
    return dict(np.load(ENCODED, allow_pickle=True))


def get_dataset(enc: dict, name: str, station: str = "singapore"):
    """Return (mode, angles, y, train_mask, test_mask) for a dataset."""
    if name == "sp500":
        ang = enc["sp500_angles"]
        y = enc["sp500_y"]
        tr = np.zeros(len(ang), bool); tr[enc["sp500_train_idx"]] = True
        te = np.zeros(len(ang), bool); te[enc["sp500_test_idx"]] = True
        return "stream", ang, y, tr, te
    if name == "noaa":
        ang = enc[f"noaa_{station}_angles"]
        y = enc[f"noaa_{station}_y"]
        return "stream", ang, y, enc["noaa_train_mask"], enc["noaa_test_mask"]
    if name == "mnist":
        return ("perseq", enc["mnist_train_angles"], enc["mnist_y_train"],
                enc["mnist_test_angles"], enc["mnist_y_test"])
    raise ValueError(f"unknown dataset {name!r}")


def make_params(model: str, tau: float) -> QRCParams:
    return QRCParams(n_input=qcfg.N_INPUT, n_memory=qcfg.N_MEMORY, model=model,
                     J=(qcfg.ISING["J"] if model == "ising" else qcfg.HEISENBERG["J"]),
                     h=qcfg.ISING["h"], tau=tau,
                     trotter_steps=qcfg.TROTTER_STEPS, washout=qcfg.WASHOUT,
                     seed=qcfg.SEED)


def run_stream(res: QRCReservoir, angles: np.ndarray) -> np.ndarray:
    """Full (T, n) feature matrix (no washout drop — readout masks later)."""
    return res.run(angles, init="zero", apply_washout=False)


def run_perseq(res: QRCReservoir, seqs: np.ndarray, limit: int | None = None) -> np.ndarray:
    """Per-sample last-step features. seqs: (N, T). Returns (N_used, n)."""
    n = seqs.shape[0] if limit is None else min(limit, seqs.shape[0])
    out = np.empty((n, res.n))
    for k in range(n):
        feats = res.run(seqs[k], init="zero", apply_washout=False)
        out[k] = feats[-1]                      # representation = final-step <Z>
    return out


def lag_window(series: np.ndarray, L: int, pad: str = "edge") -> np.ndarray:
    """Multi-lag input encoder. Turn a scalar angle series into an (T, L) window
    where column j is the value at lag j: W[t, j] = series[t-j]. Column 0 is the
    current (most recent) value, column L-1 the oldest. Early steps are edge- or
    zero-padded (washed out anyway). This feeds the L input qubits the L most
    recent observed values each step (the Li et al. multi-lag scheme). It uses only
    values at or before t, so there is no look-ahead leakage for predicting t+1."""
    s = np.asarray(series, dtype=float)
    T = len(s)
    W = np.empty((T, L))
    fill = s[0] if pad == "edge" else 0.0
    for j in range(L):
        if j == 0:
            W[:, 0] = s
        else:
            W[j:, j] = s[:-j]
            W[:j, j] = fill
    return W
