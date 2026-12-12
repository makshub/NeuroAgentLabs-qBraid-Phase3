"""
rydberg_reservoir.py -- Track G analog neutral-atom quantum reservoir (EMULATOR).

WHAT: a self-contained Rydberg-atom analog reservoir, faithful to the neutral-atom QRC protocol of
Kornjaca et al. (2024, arXiv:2407.02553). A time-series window is encoded into the GLOBAL DETUNING
waveform Delta(t_k) = lambda * Delta_max * x_k (the time-series-natural encoding; independent of atom
count). The Rydberg Hamiltonian then evolves the array, and we read site occupations <n_i> and pair
correlations <n_i n_j> at one or more probe times as the reservoir features. A classical ridge readout
(downstream) maps these to the forecast -- the same readout the digital tracks use.

WHY a self-contained emulator (not Bloqade yet): keeps the physics verifiable and version-stable for
prototyping; the SAME schedule + geometry port to Bloqade.jl / QuEra Aquila for the hardware run (the
emulator is the noiseless reference, exactly as in Kornjaca et al. and Antoncich et al. 2026).

Hamiltonian (rotating frame, hbar=1; Wurtz et al. 2023 / Aquila form):
    H(t) = (Omega(t)/2) * sum_i sx_i  -  sum_i (Delta_global(t) + Delta_local_i) n_i
                                       +  sum_{j<k} V_jk n_j n_k ,
with n_i = |r_i><r_i| (excited), sx_i = |g_i><r_i| + |r_i><g_i|, V_jk = C6 / |r_j - r_k|^6.

  changelog
  1.1.2  (2026-06-29) add seeded positional disorder + ChainedRydberg (isolated chains ->
                      100+ atoms at linear cost; diverse-reservoir ensemble).
  1.1.1  (2026-06-29) initial: chain/ring geometry, global-detuning time-series encoding, sparse
                      expm_multiply evolution, <n_i> + <n_i n_j> features at n_probe times. Emulator only.
"""
from __future__ import annotations

import numpy as np
from itertools import combinations

__version__ = "1.1.2"

# Aquila / Rb87 literature constants (Kornjaca 2024; Wurtz 2023). Units: us, rad/us, um.
C6_DEFAULT = 2 * np.pi * 862690.0     # van der Waals coefficient (MHz*um^6 -> rad/us * um^6)
OMEGA_MAX_DEFAULT = 2 * np.pi * 1.0   # max Rabi drive (rad/us)
SPACING_DEFAULT = 10.0                # nearest-neighbour spacing (um)


def _single(op, i, N):
    """Embed single-site 2x2 operator at site i into the N-atom space (kron)."""
    import scipy.sparse as sp
    mats = [sp.identity(2, format="csr")] * N
    mats[i] = sp.csr_matrix(op)
    out = mats[0]
    for m in mats[1:]:
        out = sp.kron(out, m, format="csr")
    return out


class RydbergReservoir:
    """Analog Rydberg reservoir emulator. Build once per (geometry, N); evolve many windows."""

    def __init__(self, n_atoms=8, spacing_um=SPACING_DEFAULT, geometry="chain",
                 omega_max=OMEGA_MAX_DEFAULT, C6=C6_DEFAULT, disorder=0.0, seed=0):
        import scipy.sparse as sp
        self.N = int(n_atoms)
        self.geometry = geometry
        self.omega_max = float(omega_max)
        self.spacing = float(spacing_um)
        self.disorder = float(disorder)
        self.seed = int(seed)
        # --- atom positions ---
        if geometry == "chain":
            self.pos = np.array([[i * spacing_um, 0.0] for i in range(self.N)])
        elif geometry == "ring":
            R = spacing_um / (2 * np.sin(np.pi / self.N)) if self.N > 2 else spacing_um
            ang = 2 * np.pi * np.arange(self.N) / self.N
            self.pos = np.c_[R * np.cos(ang), R * np.sin(ang)]
        else:
            raise ValueError(f"unknown geometry {geometry!r} (use 'chain' or 'ring')")
        # --- seeded positional disorder (makes ensemble chains DISTINCT -> non-redundant features;
        #     also physical: real atom placement has finite fidelity). disorder = jitter / spacing. ---
        if self.disorder > 0:
            rng = np.random.default_rng(self.seed)
            self.pos = self.pos + rng.normal(0.0, self.disorder * spacing_um, self.pos.shape)
        # --- fixed operators ---
        n_op = np.array([[0.0, 0.0], [0.0, 1.0]])      # |r><r|
        sx_op = np.array([[0.0, 1.0], [1.0, 0.0]])     # |g><r| + |r><g|
        self.n_ops = [_single(n_op, i, self.N) for i in range(self.N)]
        self.sx_ops = [_single(sx_op, i, self.N) for i in range(self.N)]
        # --- interaction term (fixed): sum_{j<k} V_jk n_j n_k ---
        self.H_int = sp.csr_matrix((2 ** self.N, 2 ** self.N), dtype=complex)
        self.pairs = list(combinations(range(self.N), 2))
        for (j, k) in self.pairs:
            d = np.linalg.norm(self.pos[j] - self.pos[k])
            Vjk = C6 / (d ** 6)
            self.H_int = self.H_int + Vjk * (self.n_ops[j] @ self.n_ops[k])
        # --- fixed drive term: (Omega/2) sum_i sx_i ---
        sx_sum = self.sx_ops[0]
        for s in self.sx_ops[1:]:
            sx_sum = sx_sum + s
        self.H_drive = (self.omega_max / 2.0) * sx_sum
        # --- fixed global-detuning generator: -sum_i n_i ---
        n_sum = self.n_ops[0]
        for s in self.n_ops[1:]:
            n_sum = n_sum + s
        self.N_sum = n_sum
        self.dim = 2 ** self.N
        self.n_features = self.N + len(self.pairs)   # <n_i> + <n_i n_j>

    def _ground(self):
        psi = np.zeros(self.dim, dtype=complex)
        psi[0] = 1.0                                  # |gg...g>
        return psi

    def _features(self, psi):
        occ = np.array([float(np.real(np.vdot(psi, self.n_ops[i] @ psi))) for i in range(self.N)])
        cor = np.array([float(np.real(np.vdot(psi, (self.n_ops[j] @ self.n_ops[k]) @ psi)))
                        for (j, k) in self.pairs])
        return np.concatenate([occ, cor])

    def run_window(self, x_window, delta_max, lam=1.0, t_segment=0.5, n_probe=1):
        """Encode a time-series window into the GLOBAL detuning waveform and evolve.
        x_window : (L,) array (standardized angle-encoded inputs).
        delta_max: detuning amplitude (rad/us); Delta_k = lam * delta_max * x_window[k].
        t_segment: us per window segment.  n_probe: how many evenly-spaced probe times to read.
        Returns a feature vector of length n_features * n_probe (occupations + pair correlations).
        """
        from scipy.sparse.linalg import expm_multiply
        x = np.asarray(x_window, float).ravel()
        L = len(x)
        probe_at = set(np.linspace(L - 1, L - 1, 1).astype(int)) if n_probe <= 1 \
            else set(np.linspace(0, L - 1, n_probe + 1).astype(int)[1:])
        psi = self._ground()
        feats = []
        for k in range(L):
            Hk = self.H_drive - (lam * delta_max * x[k]) * self.N_sum + self.H_int
            psi = expm_multiply(-1j * Hk * t_segment, psi)
            nrm = np.linalg.norm(psi)
            if nrm > 0:
                psi = psi / nrm
            if k in probe_at:
                feats.append(self._features(psi))
        return np.concatenate(feats) if feats else self._features(psi)


class ChainedRydberg:
    """Isolated-chains reservoir: the route to 100+ atoms (Kornjaca et al. 2024).

    A long Rydberg array splits into n_chains practically-independent chains of chain_len atoms each
    (the 1/r^6 interaction decay makes far chains non-interacting). We simulate each SMALL chain
    exactly and concatenate their features -- so total 'qubits' = chain_len * n_chains scales linearly
    in cost, NOT as 2^N. Each chain carries independent seeded disorder so its features are distinct
    (a diverse random-reservoir ensemble, the standard reservoir-computing construction).

    Example: 108 atoms = 9 chains x 12; 32 atoms = 4 chains x 8 -- each chain a trivial 2^chain_len sim.
    """

    def __init__(self, chain_len=8, n_chains=4, geometry="chain", disorder=0.05, base_seed=0,
                 omega_max=OMEGA_MAX_DEFAULT, C6=C6_DEFAULT, spacing_um=SPACING_DEFAULT):
        self.chain_len = int(chain_len)
        self.n_chains = int(n_chains)
        self.n_atoms = self.chain_len * self.n_chains
        self.chains = [RydbergReservoir(n_atoms=chain_len, geometry=geometry, omega_max=omega_max,
                                        C6=C6, spacing_um=spacing_um, disorder=disorder,
                                        seed=base_seed + k) for k in range(self.n_chains)]
        self.n_features = sum(c.n_features for c in self.chains)   # per probe time

    def run_window(self, x_window, delta_max, lam=1.0, t_segment=0.5, n_probe=1):
        """Same global-detuning input to every chain; concatenate all chains' features."""
        return np.concatenate([c.run_window(x_window, delta_max, lam, t_segment, n_probe)
                               for c in self.chains])
