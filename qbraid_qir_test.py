#!/usr/bin/env python3
"""
qbraid_qir_test.py  --  STEP 1: connect to the qBraid QIR statevector simulator,
confirm it works, and get a first speed reading for a reservoir-style circuit.

What it does, in order:
  1. Prints qbraid / qiskit versions (so we know your SDK).
  2. Bell-state smoke test on 'qbraid:qbraid:sim:qir-sv' (confirms connection).
  3. Times a small UNITARY reservoir circuit (angle re-upload + Trotter-Ising
     layers + end measurement -- no mid-circuit reset, which the QIR Base Profile
     does not support) at N = 5, 8, 10.

Run on qBraid:
    pip install 'qbraid[qiskit]'
    python qbraid_qir_test.py
Then paste the whole console output back.
"""
import time
import numpy as np

print("=" * 64)
print("STEP 1a — versions")
try:
    import qbraid, qiskit
    print(f"  qbraid  {qbraid.__version__}")
    print(f"  qiskit  {qiskit.__version__}")
except Exception as e:
    print(f"  [import error] {e}\n  -> run: pip install 'qbraid[qiskit]'")
    raise SystemExit(1)

from qbraid.runtime import QbraidProvider
from qiskit import QuantumCircuit

DEVICE = "qbraid:qbraid:sim:qir-sv"
provider = QbraidProvider()
device = provider.get_device(DEVICE)
print(f"  device  {DEVICE}  OK")

# ---------------------------------------------------------------- smoke test
print("\n" + "=" * 64)
print("STEP 1b — Bell-state smoke test (connection check)")
bell = QuantumCircuit(2, 2)
bell.h(0); bell.cx(0, 1); bell.measure([0, 1], [0, 1])
t0 = time.time()
res = device.run(bell, shots=200).result()
print(f"  counts: {res.data.get_counts()}   ({time.time()-t0:.1f}s incl. submit)")
print("  (expect ~50/50 between '00' and '11')")

# --------------------------------------------------- reservoir-circuit timing
print("\n" + "=" * 64)
print("STEP 1c — unitary reservoir circuit timing (Option-2 scheme)")
print("  circuit = K timesteps of [Ry re-upload on input qubits + Trotter-Ising")
print("  layer (Rx field + all-pairs Rzz)] then measure all qubits at the end.\n")

def reservoir_circuit(N, K, n_input, rng, J=1.0, h=1.4, tau=0.25):
    qc = QuantumCircuit(N, N)
    dt = tau
    for _ in range(K):
        for q in range(n_input):                  # re-upload input (the temporal drive)
            qc.ry(float(rng.uniform(0, np.pi)), q)
        for q in range(N):                         # transverse field e^{-i h X dt}
            qc.rx(2 * h * dt, q)
        for i in range(N):                         # all-pairs ZZ coupling
            for j in range(i + 1, N):
                qc.rzz(2 * J * dt, i, j)
    qc.measure(range(N), range(N))
    return qc

K = 10  # timesteps simulated (extrapolate x816 for a full financial run)
rng = np.random.default_rng(0)
print(f"  {'N':>3} {'n_in':>5} {'2q-gates':>9} {'shots':>6} {'wall_s':>8} {'-> full(816) est':>18}")
for N in (5, 8, 10):
    n_input = max(1, N // 3)
    qc = reservoir_circuit(N, K, n_input, rng)
    twoq = K * (N * (N - 1) // 2)
    t0 = time.time()
    try:
        r = device.run(qc, shots=100).result()
        _ = r.data.get_counts()
        wall = time.time() - t0
        full_est = wall / K * 816
        print(f"  {N:>3} {n_input:>5} {twoq:>9} {100:>6} {wall:>8.1f} "
              f"{full_est:>15.1f}s")
    except Exception as e:
        print(f"  {N:>3}  FAILED: {type(e).__name__}: {str(e)[:80]}")

print("\n" + "=" * 64)
print("Done. Paste the full output. We are looking for:")
print("  - does the wall-time stay flat or blow up as N grows? (entanglement vs sparse sim)")
print("  - is it faster than the density-matrix engine (which was 1521 ms/step at N=10)?")
print("  - per-job submit overhead (matters because a full run = 816 sequential steps).")
