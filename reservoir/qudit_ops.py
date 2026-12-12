#!/usr/bin/env python3
"""
reservoir/qudit_ops.py
----------------------
Spin-s ("large-spin") qudit operators for the QRC reservoir (Design 1).

A qudit of dimension d is treated as a spin s = (d-1)/2. The three operators are
normalized by s so they reduce EXACTLY to the Pauli matrices at d=2:

    Sz = diag(m)/s            -> Pauli Z   (diagonal, eigenvalues span [-1,+1] for all d)
    Sx = (S+ + S-)/(2s)       -> Pauli X   (transverse field generator)
    Sy = (S+ - S-)/(2is)      -> Pauli Y   (encoding generator)

This is the fix for the clock model: the clock shift is Hermitian at d=2, so it
has no Y axis -> Ry-style encoding is impossible and the reservoir loses memory.
The spin ladder has a genuine Sy that becomes Pauli Y at d=2, so:

    encode(x) = exp(-i (x*pi/2) Sy)   ==  Ry(x*pi)  at d=2   (matches qrc_engine._ry)
    transverse: exp(-i h dt Sx)        ==  exp(-i h dt X) at d=2
    coupling:   J * Sz_i Sz_j          ==  J * Z_i Z_j   at d=2  (diagonal -> fast)
    measure:    <Sz>, <Sz^2>, ...      ==  <Z>           at d=2

So the whole d=2 reservoir reduces to our qubit Ising reservoir. Sz is identical
to the clock-model normalized level operator, so the diagonal-coupling speed and
the [-1,1] normalization are preserved.

Run `python reservoir/qudit_ops.py` for the self-tests.
"""
from __future__ import annotations
import numpy as np
from scipy.linalg import expm

PZ = np.array([[1, 0], [0, -1]], dtype=complex)
PX = np.array([[0, 1], [1, 0]], dtype=complex)
PY = np.array([[0, -1j], [1j, 0]], dtype=complex)


def _spin(d: int):
    """Raw spin-s matrices S+, S-, Sz (unnormalized), basis |j> = |m=s-j>."""
    s = (d - 1) / 2.0
    m = s - np.arange(d)                         # +s ... -s (descending)
    Sz = np.diag(m).astype(complex)
    Sp = np.zeros((d, d), dtype=complex)         # raising: |m> -> |m+1>  (j -> j-1)
    Sm = np.zeros((d, d), dtype=complex)         # lowering:|m> -> |m-1>  (j -> j+1)
    for j in range(d):
        mj = m[j]
        if j - 1 >= 0:
            Sp[j - 1, j] = np.sqrt(s * (s + 1) - mj * (mj + 1))
        if j + 1 < d:
            Sm[j + 1, j] = np.sqrt(s * (s + 1) - mj * (mj - 1))
    return Sp, Sm, Sz, s


def level_diag(d: int) -> np.ndarray:
    """Diagonal of normalized Sz: real vector length d, descending [+1..-1]."""
    if d < 2:
        raise ValueError("d must be >= 2")
    s = (d - 1) / 2.0
    return ((s - np.arange(d)) / s).astype(float)


def Sz(d: int) -> np.ndarray:
    return np.diag(level_diag(d)).astype(complex)


def Sx(d: int) -> np.ndarray:
    Sp, Sm, _, s = _spin(d)
    return (Sp + Sm) / (2.0 * s)


def Sy(d: int) -> np.ndarray:
    Sp, Sm, _, s = _spin(d)
    return (Sp - Sm) / (2.0j * s)


def mixer(d: int) -> np.ndarray:
    """Transverse mixer = clock shift (X + X_dag)/2: couples adjacent levels
    uniformly WITH wrap-around (a ring over the d levels). This equilibrates a
    d-level subspace far faster than spin-Sx (whose edge couplings are weak), so
    fading memory / ESP stays reachable at large d. mixer(2) == Pauli X."""
    X = np.zeros((d, d), dtype=complex)
    for j in range(d):
        X[(j + 1) % d, j] = 1.0
    return (X + X.conj().T) / 2.0


def encode_gate(d: int, x: float) -> np.ndarray:
    """Angle-encode scalar x: exp(-i (x*pi/2) Sy) == Ry(x*pi) at d=2 (injective)."""
    return expm(-1j * (x * np.pi / 2.0) * Sy(d))


def transverse_gate(d: int, h: float, dt: float) -> np.ndarray:
    """One transverse Trotter slice exp(-i h dt mixer) == exp(-i h dt X) at d=2."""
    return expm(-1j * h * dt * mixer(d))


def zt_moment_values(d: int, kmax: int | None = None) -> np.ndarray:
    """Diagonal values of Sz^k, k=1..kmax (default d-1). Shape (kmax, d)."""
    diag = level_diag(d)
    kmax = (d - 1) if kmax is None else min(kmax, d - 1)
    return np.stack([diag ** k for k in range(1, kmax + 1)])


# ---------------------------------------------------------------- self-tests --
def _selftest() -> int:
    fails = []

    def check(cond, msg):
        if not cond:
            fails.append(msg)
        print(f"  [{'ok' if cond else 'FAIL'}] {msg}")

    print("qudit_ops (spin-s) self-tests")
    # exact d=2 reduction to Pauli (the foundation)
    check(np.allclose(Sz(2), PZ), "Sz(2) == Pauli Z")
    check(np.allclose(Sx(2), PX), "Sx(2) == Pauli X")
    check(np.allclose(Sy(2), PY), "Sy(2) == Pauli Y")

    def _ry(t): c, s = np.cos(t / 2), np.sin(t / 2); return np.array([[c, -s], [s, c]], dtype=complex)
    check(np.allclose(encode_gate(2, 0.37), _ry(0.37 * np.pi)), "encode(2,x) == Ry(x*pi)")
    check(np.allclose(transverse_gate(2, 1.3, 0.2), expm(-1j * 1.3 * 0.2 * PX)),
          "transverse(2,h,dt) == exp(-i h dt X)")
    check(np.allclose(mixer(2), PX), "mixer(2) == Pauli X (clock shift)")
    # spin algebra + normalization for all d
    for d in (2, 3, 4, 8, 10, 16):
        sx, sy, sz = Sx(d), Sy(d), Sz(d)
        for nm, op in (("Sx", sx), ("Sy", sy), ("Sz", sz)):
            check(np.allclose(op, op.conj().T), f"{nm}({d}) Hermitian")
        ev = np.sort(np.linalg.eigvalsh(sz))
        check(abs(ev[0] + 1) < 1e-12 and abs(ev[-1] - 1) < 1e-12, f"Sz({d}) spans [-1,1]")
        check(abs(np.trace(sz)) < 1e-12, f"Sz({d}) traceless")
        # commutator [Sx,Sy] = (2i/s) Sz  ... check direction: [Sx,Sy] proportional to Sz
        comm = sx @ sy - sy @ sx
        check(np.allclose(comm / (comm[0, 0] / sz[0, 0] if abs(sz[0, 0]) > 1e-9 else 1), sz)
              or np.allclose(comm, (1j / ((d - 1) / 2.0)) * sz),
              f"[Sx,Sy]({d}) proportional to Sz")
        check(np.allclose(encode_gate(d, 0.5) @ encode_gate(d, 0.5).conj().T, np.eye(d)),
              f"encode({d}) unitary")
    m2 = zt_moment_values(2)
    check(m2.shape == (1, 2) and np.allclose(m2[0], [1, -1]), "d=2: one moment <Sz>=(+1,-1)")
    check(zt_moment_values(8).shape == (7, 8), "d=8: 7 diagonal moments")

    print(f"\n{'ALL PASS' if not fails else 'FAILURES: ' + '; '.join(fails)}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(_selftest())
