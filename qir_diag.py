#!/usr/bin/env python3
"""
qir_diag.py -- isolate WHY device features differ from the local simulation.
Runs tiny, unambiguous circuits on the device and compares to the exact local
result. Pinpoints: (A) qubit/bit ordering, (B/C/D) whether mid-circuit `reset`
actually resets to |0> on qir-sv.

  python qir_diag.py --device     # the real test (and prints local expecteds)
  python qir_diag.py              # local only
"""
import sys, argparse
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix

def local_probs(qc):
    qcn = qc.remove_final_measurements(inplace=False)
    p = np.real(np.diag(DensityMatrix.from_instruction(qcn).data))
    N = qcn.num_qubits
    return {format(i, f"0{N}b"): round(float(pi), 3) for i, pi in enumerate(p) if pi > 1e-6}

def make_tests():
    t = []
    qc = QuantumCircuit(3, 3); qc.x(0); qc.measure(range(3), range(3))
    t.append(("A endianness: X(qubit0) of 3, measure all", qc, "the '1' marks where qubit0 lands"))
    qc = QuantumCircuit(1, 1); qc.x(0); qc.reset(0); qc.measure(0, 0)
    t.append(("B reset no-op: X;reset -> EXPECT all '0'", qc, "if mostly '1' => reset BROKEN"))
    qc = QuantumCircuit(1, 1); qc.x(0); qc.reset(0); qc.x(0); qc.measure(0, 0)
    t.append(("C reset+prep: X;reset;X -> EXPECT all '1'", qc, "if mostly '0' => reset BROKEN"))
    qc = QuantumCircuit(2, 2); qc.h(0); qc.cx(0, 1); qc.reset(0); qc.measure(range(2), range(2))
    t.append(("D reset in context: h;cx;reset(q0) -> EXPECT q0=0, q1~50/50", qc, "tests reset on entangled qubit"))
    return t

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", action="store_true")
    a = ap.parse_args()
    tests = make_tests()
    print("=" * 64); print("LOCAL (exact) expectations:")
    for name, qc, note in tests:
        print(f"  {name}\n     local: {local_probs(qc)}   [{note}]")
    if not a.device:
        print("\n(run with --device to compare against qir-sv)"); return

    from qbraid.runtime import QbraidProvider
    dev = QbraidProvider().get_device("qbraid:qbraid:sim:qir-sv")
    jb = dev.run([qc for _, qc, _ in tests], shots=2000)
    jobs = list(jb) if isinstance(jb, (list, tuple)) else [jb]
    print("\n" + "=" * 64); print("DEVICE (qir-sv) results:")
    verdict = {}
    for (name, qc, note), j in zip(tests, jobs):
        c = j.result().data.get_counts(); tot = sum(c.values())
        cf = {k: round(v / tot, 3) for k, v in sorted(c.items(), key=lambda x: -x[1])}
        print(f"  {name}\n     device: {cf}")
        if name.startswith("B"):
            ones = sum(v for k, v in c.items() if k.replace(" ", "")[-1] == "1") / tot
            verdict["B_reset_clears"] = ones < 0.1
        if name.startswith("C"):
            ones = sum(v for k, v in c.items() if k.replace(" ", "")[-1] == "1") / tot
            verdict["C_reset_then_prep"] = ones > 0.9
    reset_ok = verdict.get("B_reset_clears") and verdict.get("C_reset_then_prep")
    print("\n" + "=" * 64)
    print(f"[qir_diag] SO WHAT: reset semantics on qir-sv = "
          f"{'WORKS' if reset_ok else 'BROKEN (mid-circuit reset not honored)'}.")
    if not reset_ok:
        print("  -> the reset-and-write reservoir cannot run natively here; switch the DEVICE")
        print("     circuit to spatial unrolling (one fresh input qubit per step, NO reset).")
    else:
        print("  -> reset is fine; the mismatch is elsewhere (check bit-order in test A).")

if __name__ == "__main__":
    main()
