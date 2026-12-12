#!/usr/bin/env python3
"""
encoding/02_mnist_richer.py  --  richer MNIST encoding (widen the input bottleneck)
-----------------------------------------------------------------------------------
The default MNIST encoding (data/03_fetch_mnist.py) reduces each 28x28 image to 28
scalars via the row-SUM -> one number per row -> a single input qubit. That throws
away all horizontal structure and caps accuracy near ~0.70 regardless of readout, so
the quantum-correlator advantage cannot scale (see 10_mnist_scaling: lift is largest
at small N and does not grow).

This builds a RICHER sequence: each 28-pixel row is split into B contiguous column
blocks; each block's normalised sum is one scalar -> B scalars per step -> B INPUT
qubits. B>1 preserves horizontal structure and raises the accuracy ceiling, which is
the prerequisite for the quantum advantage to have room to grow with N.

  x[t, b] = ( sum of pixels in row t, block b ) / (255 * width_b) * pi   in [0, pi]

Reads the raw IDX gzips already cached by 03_fetch_mnist.py (no re-download).
Output : <repo>/data/mnist_seq_rich.npz   keys: X_train_rich (N,28,B), y_train,
                                                X_test_rich, y_test, blocks
    python encoding/02_mnist_richer.py --blocks 2
    python encoding/02_mnist_richer.py --blocks 4
"""
from __future__ import annotations
import argparse, gzip, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW  = ROOT / "data" / "raw" / "mnist"
OUT  = ROOT / "data" / "mnist_seq_rich.npz"
sys.path.insert(0, str(ROOT / "config"))
FILES = {"train_images": "train-images-idx3-ubyte.gz", "train_labels": "train-labels-idx1-ubyte.gz",
         "test_images":  "t10k-images-idx3-ubyte.gz",  "test_labels":  "t10k-labels-idx1-ubyte.gz"}


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        buf = f.read()
    magic = int.from_bytes(buf[:4], "big"); ndim = magic & 0xFF
    dims = [int.from_bytes(buf[4+4*i:8+4*i], "big") for i in range(ndim)]
    return np.frombuffer(buf, dtype=np.uint8, offset=4+4*ndim).reshape(dims)

def block_encode(images: np.ndarray, B: int) -> np.ndarray:
    """[N,28,28] uint8 -> [N,28,B] in [0,pi]: per-row, per-column-block normalised sum."""
    cols = np.array_split(np.arange(images.shape[2]), B)          # B contiguous column blocks
    out = np.empty((images.shape[0], images.shape[1], B), np.float64)
    im = images.astype(np.float64)
    for b, cidx in enumerate(cols):
        width = len(cidx)
        out[:, :, b] = im[:, :, cidx].sum(axis=2) / (255.0 * width) * np.pi
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=2, help="column blocks per row = #input qubits")
    a = ap.parse_args()
    miss = [f for f in FILES.values() if not (RAW / f).exists()]
    if miss:
        sys.exit(f"missing cached IDX gzips in {RAW}: {miss}\n  -> run `python data/03_fetch_mnist.py` first.")

    Xtr = block_encode(_read_idx(RAW / FILES["train_images"]), a.blocks)
    ytr = _read_idx(RAW / FILES["train_labels"]).astype(np.int64)
    Xte = block_encode(_read_idx(RAW / FILES["test_images"]), a.blocks)
    yte = _read_idx(RAW / FILES["test_labels"]).astype(np.int64)
    np.savez(OUT, X_train_rich=Xtr, y_train=ytr, X_test_rich=Xte, y_test=yte, blocks=a.blocks)
    print(f"[OK] richer MNIST (B={a.blocks}) -> {OUT}")
    print(f"     train {Xtr.shape}  test {Xte.shape}  range [{Xtr.min():.3f},{Xtr.max():.3f}]")

    try:
        from xai_report import write_xai
        write_xai(
            script_file=str(Path(__file__)),
            title=f"Richer MNIST encoding (B={a.blocks} column blocks -> {a.blocks} input qubits)",
            purpose="Raise the MNIST accuracy ceiling by preserving horizontal structure, so the "
                    "quantum-correlator advantage has room to grow with reservoir size.",
            inputs={"raw IDX": str(RAW), "blocks B": a.blocks},
            method=[f"Each 28-pixel row split into B={a.blocks} contiguous column blocks; each "
                    "block's normalised sum is one scalar in [0,pi]; image -> (28, B) sequence.",
                    "B scalars per step are fed to B input qubits (vs 1 input qubit for row-sum)."],
            outputs={str(OUT): f"X_train_rich (N,28,{a.blocks}), X_test_rich, labels, blocks"},
            results_table=f"  blocks B = {a.blocks}  ->  {a.blocks} input qubits, {a.blocks} scalars/step\n"
                          f"  train {Xtr.shape}  test {Xte.shape}",
            interpretation=[f"B={a.blocks} preserves more image structure than the single row-sum, "
                            "raising the achievable accuracy. Use experiments/11_mnist_richer.py to "
                            "test whether the quantum advantage now grows with N.",
                            "ESP note: input qubits compete with memory for the qubit budget; keep "
                            "B/N <= ~0.5 (e.g. B=2 with N>=6) or raise g toward 2.0."],
            glossary=["block sum normalised by (255 * block width) -> [0,1] -> x pi -> [0,pi]."],
            caveats=["Higher B widens the input but leaves fewer memory qubits at fixed N; very high "
                     "input ratios degrade the echo-state property."])
    except Exception as e:
        print(f"   [xai skipped: {e}]")


if __name__ == "__main__":
    main()
