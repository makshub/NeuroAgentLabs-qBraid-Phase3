#!/usr/bin/env python3
"""
reservoir/qudit_engine.py
-------------------------
Clock-model qudit QRC reservoir (Design 1), B2 statevector-trajectory scheme:
measure-and-reset the input qudits each step (fading memory / ESP), evolve under
the normalized clock Ising Hamiltonian, read out Zt^k moments + pairwise
correlators. Vectorized over K trajectories (one batched statevector of shape
(K, d^Q)), so D=4096 cells run in milliseconds instead of the ~90 min/step an
exact density engine would cost.

    H = J * SUM_<ij> Zt_i Zt_j   +   h * SUM_i Xs_i
    encode: exp(-i x pi Xs) on each input qudit ; evolve U = exp(-i H tau)
    Zt normalized to [-1,1]  =>  d=2 reproduces the qubit Ising reservoir.

Features (per step), matching the qubit layout so existing tools apply:
    diagonal block : <Zt_q>, <Zt_q^2>, ... <Zt_q^(d-1)>   for each qudit  ((d-1)*Q)
    correlator blk : <Zt_i Zt_j>   for i<j                                (C(Q,2))
At d=2 this is exactly the <Z> + <ZiZj> layout.

ESP is measured on the first-moment <Zt_q> block only (the <Z>-analog), matching
our validated qubit ESP definition.
"""
from __future__ import annotations
import sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qudit_ops import level_diag, encode_gate, transverse_gate, Sx, Sy    # noqa: E402

# CHANGELOG
#   1.1.2  add optional per-instance random coupling (coupling_disorder + coupling_seed) for spatial
#          multiplexing (Nakajima et al. 2019): J_ij ~ U[-J/2,J/2] rescaled to the uniform-J Frobenius
#          norm so g stays comparable. Default OFF -> uniform-J path is byte-identical.
#   1.1.1  add optional transverse observables <Sx_q>, <Sy_q> (off-diagonal, computed via the existing
#          1q-apply + <psi|O|psi>), exposed through run(..., transverse=True). Default behaviour
#          (diagonal <Sz>, <SzSz> only) is unchanged. Widens the readout feature map WITHOUT growing D.
__version__ = "1.1.2"


def coupling_pairs(Q: int, coupling: str = "all") -> list:
    if coupling in ("all", "full", None):
        return [(i, j) for i in range(Q) for j in range(i + 1, Q)]
    if coupling in ("chain", "line", "nn"):
        return [(i, i + 1) for i in range(Q - 1)]
    if coupling == "ring":
        return [(i, (i + 1) % Q) for i in range(Q)] if Q > 2 else [(i, i + 1) for i in range(Q - 1)]
    raise ValueError(f"unknown coupling {coupling!r}")


@dataclass
class QuditParams:
    n_input: int = 1
    n_memory: int = 3
    d: int = 2
    J: float = 1.0
    h: float = 1.0           # g = h/J
    tau: float = 0.30
    trotter_steps: int = 2
    washout: int = 40
    K: int = 200             # trajectories averaged
    coupling: str = "all"
    seed: int = 0
    coupling_disorder: bool = False   # spatial-multiplexing: per-instance random J_ij
    coupling_seed: int | None = None  # seed for the random coupling matrix (member identity)

    @property
    def Q(self): return self.n_input + self.n_memory
    @property
    def g(self): return self.h / self.J
    @property
    def D(self): return self.d ** self.Q


def _apply_1q_batch(psi, q, G, Q, d):
    """Apply d x d gate G to qudit q of a batched statevector psi (K, d^Q)."""
    K = psi.shape[0]
    pre, post = d ** q, d ** (Q - 1 - q)
    v = psi.reshape(K, pre, d, post)
    return np.einsum("ij,akjb->akib", G, v, optimize=True).reshape(K, -1)


class QuditReservoir:
    """Build once, then .run(scalar_sequence). d=2 == qubit Ising reservoir."""

    def __init__(self, p: QuditParams):
        self.p = p
        self.Q, self.d, self.ni, self.nm = p.Q, p.d, p.n_input, p.n_memory
        self.D = p.D
        d, Q = self.d, self.Q
        self.diag = level_diag(d)                       # (d,)
        # Zt value of each qudit across all D basis states
        Ztval = np.empty((Q, self.D))
        for q in range(Q):
            blk, reps = d ** (Q - 1 - q), d ** q
            Ztval[q] = np.tile(np.repeat(self.diag, blk), reps)
        self.Ztval = Ztval
        # diagonal coupling phase exp(-i J dt SUM J_ij Zt_i Zt_j)
        steps = max(1, p.trotter_steps); self.steps = steps
        dt = p.tau / steps
        pairs = coupling_pairs(Q, p.coupling)
        if p.coupling_disorder:
            # spatial multiplexing (Nakajima et al. 2019): per-instance random symmetric couplings
            # J_ij ~ U[-J/2, J/2], rescaled so the coupling matrix has the SAME Frobenius norm as the
            # uniform-J all-to-all matrix. This keeps the overall interaction scale (and hence g = h/J)
            # comparable across ensemble members, so members stay in the same dynamical regime while
            # their feature maps decorrelate. coupling_seed sets the member identity.
            rng = np.random.default_rng(p.coupling_seed)
            u = rng.uniform(-0.5, 0.5, size=len(pairs))
            ss = float(np.sqrt(np.sum(u * u)))
            scale = (p.J * np.sqrt(len(pairs)) / ss) if ss > 1e-12 else 0.0
            Jij = u * scale                                       # Frobenius norm == J*sqrt(P)
            zz = np.zeros(self.D)
            for (i, j), Jval in zip(pairs, Jij):
                zz += Jval * Ztval[i] * Ztval[j]
            self.zz_phase = np.exp(-1j * dt * zz)                 # J folded into Jij
        else:
            zz = np.zeros(self.D)
            for i, j in pairs:
                zz += Ztval[i] * Ztval[j]
            self.zz_phase = np.exp(-1j * p.J * dt * zz)           # uniform J (unchanged path)
        self.Tg = transverse_gate(d, p.h, dt)           # transverse mixer slice
        # feature-value matrix FV: rows = diagonal moments then pairwise products
        rows, self.kmoms, self.fpairs = [], [], [(i, j) for i in range(Q) for j in range(i + 1, Q)]
        for q in range(Q):
            for k in range(1, d):
                rows.append(Ztval[q] ** k); self.kmoms.append((q, k))
        self.n_diag = len(rows)
        for i, j in self.fpairs:
            rows.append(Ztval[i] * Ztval[j])
        self.FV = np.stack(rows) if rows else np.zeros((0, self.D))   # (F, D)
        self.F = self.FV.shape[0]
        # transverse (off-diagonal) single-node operators, for the optional richer readout
        self.Sxm = Sx(d); self.Sym = Sy(d)
        # index of the first-moment (<Zt_q>) rows, for ESP
        self.first_moment_idx = [r for r, (q, k) in enumerate(self.kmoms) if k == 1]

    # ----- core trajectory batch -----
    def _run_avg(self, seq, K, init="zero", measure="feat", transverse=False):
        d, Q, ni, nm, D = self.d, self.Q, self.ni, self.nm, self.D
        Din, Dmem = d ** ni, d ** nm
        rng = np.random.default_rng(self.p.seed)
        psi = np.zeros((K, D), dtype=complex)
        top = (D - 1) if init == "top" else 0
        psi[:, top] = 1.0
        T = len(seq)
        nfeat = self.F if measure == "feat" else len(self.first_moment_idx)
        out = np.empty((T, nfeat))
        tout = np.empty((T, 2 * Q)) if transverse else None
        FVsel = self.FV if measure == "feat" else self.FV[self.first_moment_idx]
        ar = np.arange(K)
        for t in range(T):
            # measure + reset input block (per trajectory)
            P = psi.reshape(K, Din, Dmem)
            pin = (np.abs(P) ** 2).sum(axis=2)
            pin = pin / pin.sum(axis=1, keepdims=True)
            c = np.cumsum(pin, axis=1)
            o = (rng.random((K, 1)) < c).argmax(axis=1)
            mem = P[ar, o] / np.sqrt(pin[ar, o])[:, None]
            psi = np.zeros((K, D), dtype=complex)
            psi.reshape(K, Din, Dmem)[:, 0] = mem
            # encode: scalar seq (same angle on all input qudits) OR (T,ni) lag-window
            if seq.ndim == 1:
                G = encode_gate(d, float(seq[t]))
                for q in range(ni):
                    psi = _apply_1q_batch(psi, q, G, Q, d)
            else:
                for q in range(ni):
                    psi = _apply_1q_batch(psi, q, encode_gate(d, float(seq[t, q])), Q, d)
            # evolve
            for _ in range(self.steps):
                psi = psi * self.zz_phase[None, :]
                for q in range(Q):
                    psi = _apply_1q_batch(psi, q, self.Tg, Q, d)
            probs = np.abs(psi) ** 2
            out[t] = (probs @ FVsel.T).mean(axis=0)
            if transverse:
                ex = np.empty(Q); ey = np.empty(Q)
                for q in range(Q):
                    px = _apply_1q_batch(psi, q, self.Sxm, Q, d)
                    py = _apply_1q_batch(psi, q, self.Sym, Q, d)
                    ex[q] = np.real(np.sum(np.conj(psi) * px, axis=1)).mean()
                    ey[q] = np.real(np.sum(np.conj(psi) * py, axis=1)).mean()
                tout[t] = np.concatenate([ex, ey])
        if transverse:
            return np.hstack([out, tout])
        return out

    def run(self, sequence, init="zero", apply_washout=True, correlators=True, transverse=False):
        seq = np.asarray(sequence, float)
        f = self._run_avg(seq, self.p.K, init=init, measure="feat", transverse=transverse)
        if not correlators:
            base = f[:, :self.n_diag]
            f = np.hstack([base, f[:, self.F:]]) if transverse else base   # keep transverse block
        return f[self.p.washout:] if apply_washout else f

    def esp_maxdiff(self, drive_len=140, Kesp=None, seed=123):
        """Max |feature diff| between zero-init and top-init runs, on <Zt_q> only."""
        K = Kesp or self.p.K
        rng = np.random.default_rng(seed)
        seq = rng.uniform(0, 1, size=drive_len)
        a = self._run_avg(seq, K, init="zero", measure="esp")
        b = self._run_avg(seq, K, init="top", measure="esp")
        w = self.p.washout
        return float(np.abs(a[w:] - b[w:]).max())


# ----------------------------------------------------------- self-validation --
def _selfvalidate():
    """The clock recipe is unified across d (only d changes). At d=2 the operators
    are Pauli (proven in qudit_clock). Here we validate what matters for the engine:
    (1) internal trajectory convergence (no systematic bug; diff shrinks ~1/sqrt(K)),
    (2) the reservoir is genuine -- ESP is reachable and it has nonzero memory."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))
    import numpy as np
    try:
        import scaling_lib as S
        have_caps = True
    except Exception:
        have_caps = False
    print("qudit_engine self-validation (unified spin-s recipe)")

    # (0) d=2 must now converge to the actual qubit density engine (Ry-encoded)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from qrc_engine import QRCReservoir, QRCParams
    rng = np.random.default_rng(3); seqc = rng.uniform(0, 1, size=60)
    refq = QRCReservoir(QRCParams(n_input=1, n_reset=0, n_memory=3, model="ising",
                                  J=1.0, h=1.2, tau=0.30, trotter_steps=2, washout=0)
                        ).run(seqc * np.pi, "zero", apply_washout=False, correlators=True)
    print("  d=2 vs qubit density engine (should -> 0 as 1/sqrt(K)):")
    for K in (200, 800, 3200):
        fd = QuditReservoir(QuditParams(1, 3, d=2, J=1.0, h=1.2, tau=0.30,
                                        trotter_steps=2, washout=0, K=K, seed=1)
                            ).run(seqc, "zero", apply_washout=False)
        print(f"    K={K:>5}  mean|diff|={np.abs(fd-refq).mean():.4f}  max|diff|={np.abs(fd-refq).max():.4f}")

    # (1) internal convergence: K vs 4K agree to ~1/sqrt(K) (truth = high-K run)
    rng = np.random.default_rng(3); seq = rng.uniform(0, 1, size=70)
    truth = QuditReservoir(QuditParams(1, 3, d=2, J=1.0, h=1.2, tau=0.30,
                                       trotter_steps=2, washout=0, K=6400, seed=9)
                           ).run(seq, "zero", apply_washout=False)
    print("  d=2 internal convergence (vs K=6400 reference):")
    for K in (200, 800, 3200):
        f = QuditReservoir(QuditParams(1, 3, d=2, J=1.0, h=1.2, tau=0.30,
                                       trotter_steps=2, washout=0, K=K, seed=1)
                           ).run(seq, "zero", apply_washout=False)
        print(f"    K={K:>5}  mean|diff|={np.abs(f-truth).mean():.4f}  "
              f"(expect ~{0.6/np.sqrt(K):.4f})")

    # (2) reservoir quality across d: best ESP over a small (g,tau) sweep + memory
    print("  reservoir quality (N=4, best ESP over g,tau sweep; MC = linear memory):")
    drive = rng.uniform(0, 1, size=240)
    for d in (2, 4, 8):
        best = (9.9, None)
        for g in (2.0, 3.0, 4.0):
            for tau in (0.40, 0.60):
                e = QuditReservoir(QuditParams(1, 3, d=d, J=1.0, h=g, tau=tau,
                                               trotter_steps=2, washout=30, K=120)
                                   ).esp_maxdiff(drive_len=90)
                if e < best[0]:
                    best = (e, (g, tau))
        g, tau = best[1]
        eng = QuditReservoir(QuditParams(1, 3, d=d, J=1.0, h=g, tau=tau,
                                         trotter_steps=2, washout=30, K=200))
        feats = eng.run(drive, "zero", apply_washout=True)
        u = drive[eng.p.washout:]
        mc = float(S.mc_profile(feats, u, kmax=12).sum()) if have_caps else float("nan")
        print(f"    d={d}  D={d**4:<6}  bestESP={best[0]:.3f} @ g={g},tau={tau}  "
              f"MC={mc:.2f}  F={eng.F}")
    print("  done")


if __name__ == "__main__":
    _selfvalidate()
