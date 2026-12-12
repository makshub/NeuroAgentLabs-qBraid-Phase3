#!/usr/bin/env python3
"""
reservoir/qrc_circuit.py
------------------------
GATE-MODEL CIRCUIT version of the qudit QRC reservoir (qudit_engine.py), for running the
SAME reservoir on qBraid/cloud state-vector simulators (qbraidqir, ionq, awssv1) instead of
the local numpy statevector. The circuit is built to be FAITHFUL to qudit_engine: identical
Hamiltonian, encode, Trotterisation, measure+reset, and Sz-moment / correlator readout, so a
comparison across tiers is apples-to-apples (same d, Q, D=d^Q).

Mapping (validated below against the local engine):
  * each qudit (local dimension d) -> qpq = ceil(log2 d) qubits; d in {2,4} -> qpq in {1,2}.
    qudit q occupies qubits [q*qpq .. q*qpq+qpq-1]; its level l (0..d-1) is the integer those
    qubits encode (qiskit little-endian, first listed qubit = LSB), matching the d x d operator
    index ordering of qudit_ops.
  * per input step: RESET the n_input qudits (== the engine's measure-and-reset of the input
    block; one SHOT == one trajectory, so shots = K), encode exp(-i (x*pi/2) Sy) on each input
    qudit, then trotter_steps x [ diagonal exp(-i J dt Sz_i Sz_j) over all pairs ; exp(-i h dt
    mixer) on every qudit ], dt = tau/trotter_steps.
  * readout: <Sz_q^k> (k=1..d-1) and <Sz_i Sz_j> (i<j) from the final computational-basis
    populations -- identical feature-value matrix to qudit_engine.

This module ONLY builds circuits and decodes features; it never talks to a backend. The
ionq_/qbraidqir_ runners import it and submit. Run `python reservoir/qrc_circuit.py` to
validate the circuit against the local engine (no backend needed).

CHANGELOG
  1.1.1  initial faithful constructor + exact(density)/shots feature readout + engine validation.
  1.1.2  (2026-06-26) wire sparser COUPLING into build_perforecast_circuit: reuse qudit_engine.
         coupling_pairs(Q, coupling) so the circuit's Hamiltonian ZZ terms match the engine EXACTLY
         for coupling in {all, ring, nn/chain}. Readout features stay ALL-pairs (the observable set is
         independent of the coupling topology). all-to-all path is byte-for-byte unchanged. Motivation:
         the Rigetti depth analysis (all-to-all ZZ x L makes 2q-count explode); a ring/nn reservoir is
         the shallow, hardware-viable variant -- now buildable as a circuit AND runnable in the engine.
"""
from __future__ import annotations

__version__ = "1.1.3"

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qudit_ops import level_diag, encode_gate, transverse_gate, Sy  # noqa: E402
from qudit_engine import coupling_pairs  # noqa: E402  (SAME pair list as the engine Hamiltonian)
from scipy.linalg import expm  # noqa: E402


def qpq_for(d: int) -> int:
    """Qubits per qudit. d=2->1, d=4->2. (Requires d to be a power of 2 for an exact mapping.)"""
    q = (d - 1).bit_length()
    if 2 ** q != d:
        raise ValueError(f"d={d} must be a power of 2 for the qubit encoding (got qpq={q}).")
    return q


def all_pairs(Q):
    return [(i, j) for i in range(Q) for j in range(i + 1, Q)]


def coupling_diag(d, J, dt):
    """Diagonal of exp(-i J dt Sz_i Sz_j) over a qudit PAIR, ordered (qudit i LSBs, qudit j next).
    Length d^2; entry for (li, lj) = exp(-i J dt * lev[li] * lev[lj])."""
    lev = level_diag(d)
    li = np.repeat(lev, d)          # j varies fastest? build index = li_index*d + lj_index
    lj = np.tile(lev, d)
    # combined-qubit index c = level_i + d*level_j  (qudit i = LSBs), so order accordingly:
    phase = np.empty(d * d, dtype=complex)
    for level_i in range(d):
        for level_j in range(d):
            c = level_i + d * level_j
            phase[c] = np.exp(-1j * J * dt * lev[level_i] * lev[level_j])
    return phase


def build_feature_value_matrix(d, Q):
    """(F, d^Q) matrix: rows are <Sz_q^k> (k=1..d-1) then <Sz_i Sz_j> (i<j), evaluated on every
    computational basis state. Identical layout to qudit_engine.FV. Also returns n_diag."""
    lev = level_diag(d)
    D = d ** Q
    # level value of qudit q in global basis state b (qudit q = qubits [q*qpq..], LSB first)
    qvals = np.empty((Q, D))
    idx = np.arange(D)
    for q in range(Q):
        lq = (idx >> (q * qpq_for(d))) & (d - 1)     # level index of qudit q in each basis state
        qvals[q] = lev[lq]
    rows = []
    for q in range(Q):
        for k in range(1, d):
            rows.append(qvals[q] ** k)
    n_diag = len(rows)
    for i, j in all_pairs(Q):
        rows.append(qvals[i] * qvals[j])
    return np.stack(rows), n_diag, qvals


def build_perforecast_circuit(d, n_input, n_memory, J, h, tau, trotter_steps, angles,
                              coupling="all", measure=True, reset_free=False):
    """qiskit circuit for ONE per-forecast pass over `angles` (the L-lag window, oldest->newest).
    angles are the encode scalars x in [0,1] (same x on all input qudits each step), matching the
    qudit engine's scalar-seq path. Returns a QuantumCircuit on Q*qpq qubits."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UnitaryGate

    Q = n_input + n_memory
    qpq = qpq_for(d)
    nq = Q * qpq
    dt = tau / max(1, trotter_steps)

    def qudit_qubits(q):
        return list(range(q * qpq, q * qpq + qpq))

    Uenc = {}    # cache encode unitaries per angle handled inline
    Utrans = UnitaryGate(transverse_gate(d, h, dt), label="transv")
    # Hamiltonian ZZ pairs follow the requested topology (all/ring/nn), IDENTICAL to the engine.
    # NB: the readout features (build_feature_value_matrix) remain ALL-pairs -- the observable set
    # is independent of the coupling, only the Hamiltonian interaction graph changes.
    pairs = coupling_pairs(Q, coupling)
    Ucoup = UnitaryGate(np.diag(coupling_diag(d, J, dt)), label="ZZ")

    qc = QuantumCircuit(nq, nq)
    for x in angles:
        if not reset_free:                             # reset_free == Track F (inject without reset)
            for q in range(n_input):                   # measure+reset input block == engine reset
                for qb in qudit_qubits(q):
                    qc.reset(qb)
        ge = UnitaryGate(encode_gate(d, float(x)), label="enc")
        for q in range(n_input):
            qc.append(ge, qudit_qubits(q))
        for _ in range(trotter_steps):
            for (i, j) in pairs:
                qc.append(Ucoup, qudit_qubits(i) + qudit_qubits(j))
            for q in range(Q):
                qc.append(Utrans, qudit_qubits(q))
    if measure:
        qc.measure(range(nq), range(nq))
    return qc


def features_from_counts(counts, d, Q, FV):
    """Estimate the feature vector from shot counts {bitstring: n}. qiskit bitstrings are
    big-endian (qubit nq-1 first); convert to an integer basis index and accumulate FV."""
    nq = Q * qpq_for(d)
    F = FV.shape[0]
    acc = np.zeros(F)
    total = 0
    for bits, n in counts.items():
        b = int(bits.replace(" ", ""), 2)              # qiskit string is qubit_{nq-1}..qubit_0
        # qiskit count bitstrings are big-endian; our basis index uses qubit0 as LSB:
        # int(bits,2) already gives qubit0 as LSB because qiskit prints q_{n-1}..q_0.
        acc += n * FV[:, b]
        total += n
    return acc / max(1, total)


def exact_features_via_density(d, n_input, n_memory, J, h, tau, trotter_steps, angles, FV):
    """EXACT reservoir features (no shot noise) via Aer density-matrix simulation of the SAME
    circuit -- used only for validation against the local engine."""
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    Q = n_input + n_memory
    qc = build_perforecast_circuit(d, n_input, n_memory, J, h, tau, trotter_steps, angles,
                                   measure=False)
    qc.save_density_matrix()
    sim = AerSimulator(method="density_matrix")
    res = sim.run(transpile(qc, sim)).result()
    rho = res.data()["density_matrix"]
    pops = np.real(np.diag(np.asarray(rho)))
    return pops @ FV.T


# --------------------------------------------------------------------- validation --
def _validate():
    """Prove the circuit reproduces qudit_engine: the exact (density) circuit features must equal
    the engine's K-trajectory features in the K->inf limit (diff shrinks ~1/sqrt(K))."""
    from qudit_engine import QuditReservoir, QuditParams
    rng = np.random.default_rng(0)
    print(f"qrc_circuit v{__version__} validation -- circuit (exact) vs local engine (K-trajectory)")
    print("expect mean|diff| to fall ~1/sqrt(K) toward 0 (circuit == engine's exact limit)\n")
    J, h, tau, trot = 1.0, 1.5, 0.35, 2
    for d, Q in ((2, 3), (2, 4), (4, 3)):
        ni, nm = 2, Q - 2
        angles = rng.uniform(0, 1, size=3)             # one 3-lag per-forecast window
        FV, n_diag, _ = build_feature_value_matrix(d, Q)
        fcirc = exact_features_via_density(d, ni, nm, J, h, tau, trot, angles, FV)
        line = [f"  d={d} Q={Q} (D={d**Q:>4}, {Q*qpq_for(d)} qubits, F={FV.shape[0]}):"]
        prev = None
        for K in (500, 2000, 8000):
            eng = QuditReservoir(QuditParams(ni, nm, d=d, J=J, h=h, tau=tau,
                                             trotter_steps=trot, washout=0, K=K, seed=1))
            feng = eng.run(angles, init="zero", apply_washout=False, correlators=True)[-1]
            diff = float(np.abs(fcirc - feng).mean())
            tag = "" if prev is None else f" (x{prev/max(diff,1e-12):.1f} smaller)"
            line.append(f"K={K:>5} mean|diff|={diff:.4f}{tag}")
            prev = diff
        print("  ".join(line[:1]) + "\n      " + " | ".join(line[1:]))
    print("\nPASS criterion: diff roughly halves each time K x4 -> circuit matches the engine exactly.")


if __name__ == "__main__":
    _validate()
