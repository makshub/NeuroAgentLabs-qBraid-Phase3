#!/usr/bin/env python3
"""
data/03_fetch_mnist.py   (torch-free)
-------------------------------------
All tracks (expressivity benchmark) | NeuroAgent QRC | research doc Sec 2.4.

Downloads the four MNIST IDX files and decodes them with NumPy (no PyTorch /
torchvision, so no OpenMP/libiomp5md.dll conflict and no heavy install). Each
28x28 image becomes a 28-step sequence via the normalised row-sum, mapped to
[0, pi]:

  x_t = ( sum_j I[t, j] ) / (255 * 28) * pi      for t = 0..27,   x_t in [0, pi]

Classical baseline reference: logistic regression on raw pixels ~92.5%.

Sources (keyless): tries the PyTorch S3 mirror first, then LeCun's site.
Cached gzips land in <repo>/data/raw/mnist/ for offline re-runs.

Output : <repo>/data/mnist_seq.npz
License: CC BY-SA 3.0
"""

from __future__ import annotations
import gzip
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent      # <repo>/data (this script lives here)
RAW_DIR  = DATA_DIR / "raw" / "mnist"
OUT_PATH = DATA_DIR / "mnist_seq.npz"
N_STEPS  = 28
MAX_ROW  = 255.0 * N_STEPS

FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images":  "t10k-images-idx3-ubyte.gz",
    "test_labels":  "t10k-labels-idx1-ubyte.gz",
}
MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",   # PyTorch's reliable mirror
    "https://yann.lecun.com/exdb/mnist/",               # original (often 403 now)
]


def _download(fname: str) -> Path:
    dst = RAW_DIR / fname
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    last = None
    for base in MIRRORS:
        try:
            req = urllib.request.Request(base + fname,
                                         headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
                f.write(r.read())
            if dst.stat().st_size > 0:
                print(f"     fetched {fname} from {base}")
                return dst
        except Exception as e:                       # noqa: BLE001
            last = e
            print(f"     {base} failed for {fname}: {e}")
    raise RuntimeError(f"could not download {fname}: {last}")


def _read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        buf = f.read()
    magic = int.from_bytes(buf[:4], "big")
    ndim = magic & 0xFF                              # 1 = labels, 3 = images
    dims = [int.from_bytes(buf[4 + 4 * i:8 + 4 * i], "big") for i in range(ndim)]
    data = np.frombuffer(buf, dtype=np.uint8, offset=4 + 4 * ndim)
    return data.reshape(dims)


def _to_sequences(images: np.ndarray) -> np.ndarray:
    """[N,28,28] uint8 -> [N,28] float in [0, pi] via normalised row-sum."""
    row_sum = images.astype(np.float64).sum(axis=2)
    return (row_sum / MAX_ROW) * np.pi


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    paths = {k: _download(v) for k, v in FILES.items()}

    X_train = _read_idx(paths["train_images"])       # [60000,28,28]
    y_train = _read_idx(paths["train_labels"]).astype(np.int64)
    X_test  = _read_idx(paths["test_images"])         # [10000,28,28]
    y_test  = _read_idx(paths["test_labels"]).astype(np.int64)

    X_train_seq = _to_sequences(X_train)
    X_test_seq  = _to_sequences(X_test)

    np.savez(OUT_PATH,
             X_train_seq=X_train_seq, y_train=y_train,
             X_test_seq=X_test_seq,   y_test=y_test)

    man = DATA_DIR / "manifest.json"
    data = json.loads(man.read_text()) if man.exists() else {}
    data["mnist_seq.npz"] = {
        "sha256_16": _sha256(OUT_PATH),
        "train_shape": list(X_train_seq.shape),
        "test_shape": list(X_test_seq.shape),
        "encoding": "row-sum -> [0,pi]", "source": "IDX (numpy, torch-free)",
    }
    man.write_text(json.dumps(data, indent=2))

    print(f"[OK] mnist_seq -> {OUT_PATH}")
    print(f"     train {X_train_seq.shape}  test {X_test_seq.shape}")
    print(f"     value range [{X_train_seq.min():.3f}, {X_train_seq.max():.3f}] "
          f"(expect within [0, {np.pi:.3f}])")


if __name__ == "__main__":
    main()
