#!/usr/bin/env python3
"""
reservoir/qrc_engine.py  (GPU-capable drop-in)
----------------------------------------------
Density-matrix QRC engine (Fujii-Nakajima reset-and-write, transverse-field Ising
/ Heisenberg) -- now BACKEND-AWARE. The Hamiltonian and propagator are built once
on the CPU (scipy.expm); the per-step matmuls (the hot path) run on CuPy if a GPU
is available, otherwise NumPy. Results are identical on CPU; the GPU path is much
faster for N >= 9 because U @ rho @ U^dagger is a 2^N x 2^N matmul.

  - Set use_gpu=True/False explicitly, or leave None for AUTO (GPU if present).
  - Memory is still 4^N (dense density matrix), so the ceiling is ~13-14 qubits;
    the GPU makes that ceiling FAST, it does not raise it. (15+ needs the
    statevector port.)

Run the self-test:  python reservoir/qrc_engine.py --selftest
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import reduce

import numpy as np
from scipy.linalg import expm

# --- optional GPU backend ----------------------------------------------------
try:
    import cupy as _cp
    _HAS_GPU = _cp.cuda.runtime.getDeviceCount() > 0
except Exception:
    _cp = None
    _HAS_GPU = False


def gpu_available() -> bool:
    return _HAS_GPU


# --- single-qubit operators (always CPU; used only to build H once) ----------
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)


def _ry(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _embed(op: np.ndarray, q: int, n: int) -> np.ndarray:
    return reduce(np.kron, [op if k == q else I2 for k in range(n)])


def coupling_pairs(n: int, coupling: str = "all") -> list:
    """Which (i,j) qubit pairs carry the ZZ interaction.
       all   -> every pair  C(n,2)  (maximally entangling; default, unchanged)
       chain -> nearest-neighbour line (i, i+1)         O(n)  (low-entanglement)
       ring  -> chain + wrap-around (n-1,0)             O(n)
    Feature/readout correlators stay all-to-all; only the dynamics topology changes."""
    if coupling in ("all", "full", None):
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    if coupling in ("chain", "line", "nn"):
        return [(i, i + 1) for i in range(n - 1)]
    if coupling == "ring":
        return [(i, (i + 1) % n) for i in range(n)] if n > 2 else [(i, i + 1) for i in range(n - 1)]
    raise ValueError(f"unknown coupling {coupling!r}")


@dataclass
class QRCParams:
    n_input: int = 2
    n_reset: int = 0
    n_memory: int = 4
    model: str = "ising"
    J: float = 1.0
    h: float = 1.0
    tau: float = 0.35
    trotter_steps: int = 0
    washout: int = 40
    seed: int = 42
    coupling: str = "all"              # "all" (default) | "chain" | "ring"
    use_gpu: bool | None = None        # None = auto (GPU if available)

    @property
    def n(self) -> int:
        return self.n_input + self.n_reset + self.n_memory


class QRCReservoir:
    """Density-matrix QRC reservoir. Build once, then .run(angle_sequence)."""

    def __init__(self, p: QRCParams):
        self.p = p
        self.n = p.n
        self.n_input = p.n_input
        self.dim = 2 ** self.n
        self.dr = 2 ** (p.n_input + p.n_reset)
        self.dh = 2 ** p.n_memory
        want = _HAS_GPU if p.use_gpu is None else bool(p.use_gpu)
        self.gpu = bool(want and _HAS_GPU)
        self.xp = _cp if self.gpu else np
        self._build_hamiltonian()
        self._build_propagator()
        self._build_measure_pattern()
        rest = self.dim // (2 ** self.n_input)
        self._eye_rest = self.xp.eye(rest, dtype=complex)

    def backend_name(self) -> str:
        return "GPU(cupy)" if self.gpu else "CPU(numpy)"

    def _to_x(self, a):
        return self.xp.asarray(a)

    def _to_cpu(self, a):
        return _cp.asnumpy(a) if self.gpu else np.asarray(a)

    def _build_hamiltonian(self) -> None:
        n, p = self.n, self.p
        Zi = [_embed(Z, i, n) for i in range(n)]
        H = np.zeros((self.dim, self.dim), dtype=complex)
        if p.model == "ising":
            for i, j in coupling_pairs(n, p.coupling):
                H += p.J * (Zi[i] @ Zi[j])
            for i in range(n):
                H += p.h * _embed(X, i, n)
        elif p.model == "heisenberg":
            Xi = [_embed(X, i, n) for i in range(n)]
            Yi = [_embed(Y, i, n) for i in range(n)]
            for i in range(n):
                for j in range(i + 1, n):
                    H += p.J * (Xi[i] @ Xi[j] + Yi[i] @ Yi[j] + Zi[i] @ Zi[j])
        else:
            raise ValueError(f"unknown model {p.model!r}")
        self.H = H

    def _build_propagator(self) -> None:
        p = self.p
        if p.trotter_steps <= 0:
            U = expm(-1j * self.H * p.tau)
        else:
            n, dt = self.n, p.tau / p.trotter_steps
            terms = []
            Zi = [_embed(Z, i, n) for i in range(n)]
            if p.model == "ising":
                for i, j in coupling_pairs(n, p.coupling):
                    terms.append(expm(-1j * p.J * (Zi[i] @ Zi[j]) * dt))
                for i in range(n):
                    terms.append(expm(-1j * p.h * _embed(X, i, n) * dt))
            else:
                Xi = [_embed(X, i, n) for i in range(n)]
                Yi = [_embed(Y, i, n) for i in range(n)]
                for i in range(n):
                    for j in range(i + 1, n):
                        terms.append(expm(-1j * p.J * (Xi[i]@Xi[j] + Yi[i]@Yi[j] + Zi[i]@Zi[j]) * dt))
            step = reduce(lambda a, b: b @ a, terms, np.eye(self.dim, dtype=complex))
            U = np.linalg.matrix_power(step, p.trotter_steps)
        self.U = self._to_x(U)
        self.Udag = self.U.conj().T

    def _build_measure_pattern(self) -> None:
        n, dim = self.n, self.dim
        idx = np.arange(dim)
        Zpat = np.stack([1.0 - 2.0 * ((idx >> (n - 1 - q)) & 1) for q in range(n)]).astype(float)
        self.pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        ZZpat = (np.stack([Zpat[i] * Zpat[j] for i, j in self.pairs])
                 if self.pairs else np.zeros((0, dim)))
        self.Zpat = self._to_x(Zpat)
        self.ZZpat = self._to_x(ZZpat)

    def _reset_and_encode(self, rho, angles):
        xp = self.xp
        R = rho.reshape(self.dr, self.dh, self.dr, self.dh)
        rho_h = xp.einsum("ijik->jk", R)
        rho_reset = xp.zeros((self.dim, self.dim), dtype=complex)
        rho_reset[: self.dh, : self.dh] = rho_h
        enc = reduce(np.kron, [_ry(float(a)) for a in angles])
        U_enc = xp.kron(self._to_x(enc), self._eye_rest)
        return U_enc @ rho_reset @ U_enc.conj().T

    def _evolve(self, rho):
        return self.U @ rho @ self.Udag

    def _measure(self, rho, correlators: bool = False):
        xp = self.xp
        probs = xp.real(xp.diag(rho))
        z = self.Zpat @ probs
        if not correlators:
            return z
        return xp.concatenate([z, self.ZZpat @ probs])

    def run(self, sequence, init: str = "zero",
            apply_washout: bool = True, correlators: bool = False):
        xp = self.xp
        seq = np.asarray(sequence, dtype=float)
        if seq.ndim == 1:
            seq = np.repeat(seq[:, None], self.p.n_input, axis=1)
        assert seq.shape[1] == self.p.n_input, "input width != n_input"
        if init == "zero":
            rho = xp.zeros((self.dim, self.dim), dtype=complex); rho[0, 0] = 1.0
        elif init == "max_mixed":
            rho = xp.eye(self.dim, dtype=complex) / self.dim
        else:
            raise ValueError(init)
        F = self.n + (len(self.pairs) if correlators else 0)
        feats = np.empty((len(seq), F))
        for t, ang in enumerate(seq):
            rho = self._reset_and_encode(rho, ang)
            rho = self._evolve(rho)
            feats[t] = self._to_cpu(self._measure(rho, correlators=correlators))
        return feats[self.p.washout:] if apply_washout else feats


def _selftest() -> int:
    rng = np.random.default_rng(0); ok = True

    def check(cond, msg):
        nonlocal ok; ok = ok and bool(cond)
        print(f"  [{'PASS' if cond else 'FAIL'}] {msg}")

    p = QRCParams(n_input=2, n_memory=4, model="ising", J=1.0, h=1.0, tau=0.35, washout=40)
    res = QRCReservoir(p)
    print(f"  backend: {res.backend_name()} (gpu_available={gpu_available()})")
    check(np.allclose(res.H, res.H.conj().T), "Hamiltonian Hermitian")
    UU = res._to_cpu(res.U @ res.Udag)
    check(np.allclose(UU, np.eye(res.dim), atol=1e-9), "propagator unitary (U U^dag = I)")
    z = res.run(rng.random(60) * np.pi, init="zero", apply_washout=False)
    check(z.min() >= -1 - 1e-9 and z.max() <= 1 + 1e-9, "<Z_i> within [-1, 1]")
    seq = rng.random(250) * np.pi
    f_zero = res.run(seq, init="zero", apply_washout=False)
    f_mixed = res.run(seq, init="max_mixed", apply_washout=False)
    tail = np.abs(f_zero[res.p.washout:] - f_mixed[res.p.washout:]).max()
    check(tail < 5e-2, f"echo-state: inits converge post-washout (max diff={tail:.2e})")
    fa = res.run(rng.random(60) * np.pi, init="zero")
    fb = res.run(rng.random(60) * np.pi, init="zero")
    check(np.abs(fa - fb).max() > 1e-3, "input separability (distinct inputs differ)")
    print("=" * 60); print("  SELFTEST:", "ALL PASS" if ok else "FAILURES PRESENT")
    return 0 if ok else 1


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    print(f"qrc_engine: backend would be {'GPU(cupy)' if gpu_available() else 'CPU(numpy)'}; "
          "import this module or run with --selftest")
