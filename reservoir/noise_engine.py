#!/usr/bin/env python3
"""
reservoir/noise_engine.py
-------------------------
Density-matrix QRC reservoir WITH realistic noise channels (required by the brief):
  - depolarizing  (prob p per qubit per step):  rho -> (1-p) rho + p I/2
  - amplitude damping (gamma per qubit per step): K0=[[1,0],[0,sqrt(1-g)]], K1=[[0,sqrt(g)],[0,0]]

Channels are applied AFTER the unitary evolution each step, per qubit, using an
efficient O(4^N) reshape (not the naive O(8^N) embed), so N<=10 stays fast. With
depol=gamma=0 the output is bit-identical to the clean engine.

Self-test:  python reservoir/noise_engine.py --selftest
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from reservoir.qrc_engine import QRCReservoir, QRCParams

X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]], complex)
Z = np.array([[1, 0], [0, -1]], complex)
I2 = np.eye(2, dtype=complex)


def _superop(kraus):
    """4-index channel tensor S[e,a,f,b] = sum_k K[e,a] conj(K[f,b])."""
    S = np.zeros((2, 2, 2, 2), complex)
    for K in kraus:
        S += np.einsum("ea,fb->eafb", K, K.conj())
    return S


def depol_kraus(p):
    if p <= 0: return [I2]
    return [np.sqrt(1 - 3 * p / 4) * I2, np.sqrt(p / 4) * X,
            np.sqrt(p / 4) * Y, np.sqrt(p / 4) * Z]


def ampdamp_kraus(g):
    if g <= 0: return [I2]
    return [np.array([[1, 0], [0, np.sqrt(1 - g)]], complex),
            np.array([[0, np.sqrt(g)], [0, 0]], complex)]


class NoisyQRCReservoir(QRCReservoir):
    def __init__(self, p: QRCParams, depol: float = 0.0, gamma: float = 0.0):
        super().__init__(p)
        self.depol = float(depol); self.gamma = float(gamma)
        self._S = []  # list of channel superops to apply per qubit, in order
        if self.depol > 0: self._S.append(_superop(depol_kraus(self.depol)))
        if self.gamma > 0: self._S.append(_superop(ampdamp_kraus(self.gamma)))

    def _apply_1q(self, rho, q, S):
        N = self.n
        r = rho.reshape(2 ** q, 2, 2 ** (N - 1 - q), 2 ** q, 2, 2 ** (N - 1 - q))
        out = np.einsum("paqrbs,eafb->peqrfs", r, S, optimize=True)
        return out.reshape(self.dim, self.dim)

    def _evolve(self, rho):
        rho = super()._evolve(rho)                 # U rho U^dag
        for S in self._S:                          # then noise channels, per qubit
            for q in range(self.n):
                rho = self._apply_1q(rho, q, S)
        return rho


def _selftest():
    rng = np.random.default_rng(0); ok = True
    def ck(c, m):
        nonlocal ok; ok = ok and bool(c); print(f"  [{'PASS' if c else 'FAIL'}] {m}")
    p = QRCParams(n_input=2, n_memory=3, J=1.0, h=1.4, tau=0.25, washout=0)
    seq = rng.uniform(0, np.pi, size=(40, 2))
    clean = QRCReservoir(p).run(seq, "zero", False, correlators=True)
    noisy0 = NoisyQRCReservoir(p, 0.0, 0.0).run(seq, "zero", False, correlators=True)
    ck(np.allclose(clean, noisy0), "depol=gamma=0 matches clean engine exactly")
    fd = NoisyQRCReservoir(p, depol=0.05, gamma=0.0).run(seq, "zero", False, correlators=True)
    fa = NoisyQRCReservoir(p, depol=0.0, gamma=0.05).run(seq, "zero", False, correlators=True)
    ck(np.abs(fd).mean() < np.abs(clean).mean(), "depolarizing shrinks feature magnitudes")
    # trace preserved (valid density matrix) under noise
    res = NoisyQRCReservoir(p, depol=0.03, gamma=0.03)
    rho = np.zeros((res.dim, res.dim), complex); rho[0, 0] = 1
    rho = res._evolve(res._reset_and_encode(rho, [0.5, 0.5]))
    ck(abs(np.real(np.trace(rho)) - 1) < 1e-9, "noise channels are trace-preserving")
    ck(np.all(np.isfinite(fa)), "amplitude-damping run finite")
    print("=" * 56); print("  SELFTEST:", "ALL PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    import sys
    sys.exit(_selftest() if "--selftest" in sys.argv else print("import me"))
