#!/usr/bin/env python3
"""
qir_qudit_device.py  --  run the spin-s QUDIT reservoir on the qBraid QIR device
================================================================================
A d-level qudit is emulated by m = log2(d) qubits (d a power of two). Qudit q
owns qubits [q*m .. q*m+m-1]. The reservoir's per-step operators become qubit
gates on those blocks:

    encode  exp(-i (x*pi/2) Sy)       -> m-qubit UnitaryGate on the input qudit
    mixer   exp(-i h dt clock_shift)  -> m-qubit UnitaryGate on every qudit
    couple  exp(-i J dt Sz_a Sz_b)    -> 2m-qubit Diagonal gate per qudit pair
    reset   qc.reset on the m input-qudit qubits (-> |0>, the reset channel)

So the ENTIRE iso-D=4096 ladder is 12-qubit circuits ((d=2,Q=12) ... (d=64,Q=2),
all m*Q = log2(4096) = 12), and the headline (Q=10, d=8) is a 30-qubit circuit --
exactly the free qBraid QIR device. The simulator runs qubits; the qudit DESIGN is
what makes 10 nodes == 30 qubits of reservoir on native qudit hardware.

This mirrors qir_t1_device.py (the validated qubit runner): one circuit per readout
step, batch submit device.run([...]), persist ids, reload by id, big-endian counts
fix on device. --local sanity-checks the SAME circuits against qudit_engine for free.

Examples:
  python qir_qudit_device.py --local --d 8 --Q 4            # free sanity (qiskit)
  python qir_qudit_device.py --qbraidapi --d 8 --Q 4           # real qBraid submit
  python qir_qudit_device.py --qbraidapi --d 8 --Q 10          # 30-qubit headline cell
  python qir_qudit_device.py --qbraidapi --resume --d 8 --Q 4  # collect after disconnect
"""
import sys, json, time, argparse
from pathlib import Path
import numpy as np

_ROOT = Path(__file__).resolve().parent
for p in ("reservoir", "experiments", "config"):
    sys.path.insert(0, str(_ROOT / p))
from qudit_ops import level_diag, encode_gate, transverse_gate    # noqa: E402
from qudit_engine import QuditReservoir, QuditParams               # noqa: E402
try:
    from xai_report import write_xai
except Exception:
    write_xai = None

DEVICE = "qbraid:qbraid:sim:qir-sv"
IDS_FILE = "qir_qudit_jobids.json"


def _m(d):
    m = int(round(np.log2(d)))
    if 2 ** m != d:
        raise ValueError(f"d={d} must be a power of two")
    return m


def couple_diag(d, J, dt):
    """Diagonal of exp(-i J dt Sz_a Sz_b) over the 2m-qubit pair block (size d*d)."""
    lev = level_diag(d)
    out = np.empty(d * d, dtype=complex)
    for ja in range(d):
        for jb in range(d):
            out[ja * d + jb] = np.exp(-1j * J * dt * lev[ja] * lev[jb])
    return out


def build_circuit(seq_upto, d, Q, n_in, J, h, tau, S, measure=True):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UnitaryGate, Diagonal
    m = _m(d); N = m * Q; dt = tau / S
    blk = lambda q: list(range(q * m, q * m + m))           # qubits of qudit q
    pairs = [(i, j) for i in range(Q) for j in range(i + 1, Q)]
    mix = UnitaryGate(transverse_gate(d, h, dt), label="mix")
    cpl = {p: Diagonal(couple_diag(d, J, dt)) for p in pairs}
    qc = QuantumCircuit(N, N)
    for ang in seq_upto:                                    # ang: per-input-qudit scalar in [0,1]
        for q in range(n_in):
            for qb in blk(q):
                qc.reset(qb)
            qc.append(UnitaryGate(encode_gate(d, float(ang[q])), label="enc"), blk(q))
        for _ in range(S):
            for (i, j) in pairs:
                qc.append(cpl[(i, j)], blk(i) + blk(j))
            for q in range(Q):
                qc.append(mix, blk(q))
    if measure:
        qc.measure(range(N), range(N))
    return qc, N, m


def counts_to_features(counts, d, Q, m, big_endian=False):
    """Bitstring -> per-qudit level j -> Sz^k moments + pairwise Sz_i Sz_j.
    qiskit local counts are little-endian (rightmost = qubit 0); qir-sv device counts
    are big-endian. Normalize so bits[p] = physical qubit p either way."""
    lev = level_diag(d); N = m * Q
    kmax = d - 1
    pairs = [(i, j) for i in range(Q) for j in range(i + 1, Q)]
    diag = np.zeros((Q, kmax)); corr = np.zeros(len(pairs)); tot = 0
    for b, n in counts.items():
        b = b.replace(" ", "")[-N:]
        if not big_endian:
            b = b[::-1]                                     # little-endian -> index by qubit p
        bits = [int(c) for c in b]                          # bits[p] = physical qubit p
        zt = np.empty(Q)
        for q in range(Q):
            j = 0
            for k in range(m):
                j |= bits[q * m + k] << k                   # qubit q*m+k = bit k of level (LSB k=0)
            zt[q] = lev[j]
        tot += n
        for q in range(Q):
            for k in range(kmax):
                diag[q, k] += n * zt[q] ** (k + 1)
        for pi, (i, j) in enumerate(pairs):
            corr[pi] += n * zt[i] * zt[j]
    diag /= tot; corr /= tot
    return np.concatenate([diag.reshape(-1), corr])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--qbraidapi", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--d", type=int, default=8)
    ap.add_argument("--Q", type=int, default=4)
    ap.add_argument("--n_in", type=int, default=1)
    ap.add_argument("--g", type=float, default=4.0)
    ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--S", type=int, default=2)
    ap.add_argument("--L", type=int, default=24, help="washout-window length")
    ap.add_argument("--W", type=int, default=4, help="readout steps (= circuits/jobs)")
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--reps", type=int, default=1, help="jobs/step; merge to beat 2000-shot cap")
    ap.add_argument("--Kref", type=int, default=4000, help="trajectories for engine ground truth")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if not (a.local or a.qbraidapi):
        a.local = True
    d, Q, n_in, J, g, tau, S, L, W = a.d, a.Q, a.n_in, 1.0, a.g, a.tau, a.S, a.L, a.W
    m = _m(d); N = m * Q
    print("=" * 70)
    print(f"qir_qudit_device  d={d} Q={Q} -> N={N} qubits (D={d**Q})  "
          f"g={g} tau={tau} S={S}  L={L} W={W}  mode={'device' if a.qbraidapi else 'local'}")

    # ---- engine ground-truth features (trajectory, high K) ----------------
    rng = np.random.default_rng(a.seed)
    inp = rng.uniform(0, 1, size=(L + W, n_in))
    eng = QuditReservoir(QuditParams(n_in, Q - n_in, d=d, J=J, h=g, tau=tau,
                                     trotter_steps=S, washout=0, K=a.Kref))
    f_eng = eng.run(inp[:, 0], "zero", apply_washout=False)     # engine drive = column 0
    read_pos = list(range(L, L + W))

    DEV_MAX = 2000
    if a.qbraidapi and a.shots > DEV_MAX:
        print(f"  shots {a.shots}>{DEV_MAX}; clamping (use --reps)"); a.shots = DEV_MAX
    circuits, group = [], []
    for k, p in enumerate(read_pos):
        qc, _, _ = build_circuit(inp[:p + 1], d, Q, n_in, J, g, tau, S, measure=True)
        for _ in range(a.reps):
            circuits.append(qc); group.append(k)
    eff = a.shots * a.reps
    print(f"  built {W} readout steps x {a.reps} reps = {len(circuits)} circuits; eff shots/step={eff}")

    # ---- counts: local qiskit OR device scatter-gather --------------------
    if a.local:
        from qiskit.quantum_info import DensityMatrix
        raw = []
        for qc in circuits:
            dm = DensityMatrix.from_instruction(qc.remove_final_measurements(inplace=False))
            raw.append(dm.sample_counts(a.shots, qargs=range(N)))
        src = "local qiskit DensityMatrix sampling"
    else:
        from qbraid.runtime import QbraidProvider
        import qbraid.runtime as qrt
        dev = QbraidProvider().get_device(DEVICE)
        if a.resume and Path(IDS_FILE).exists():
            ids = json.loads(Path(IDS_FILE).read_text())["ids"]
            print(f"  resuming {len(ids)} jobs"); jobs = [qrt.load_job(i) for i in ids]
        else:
            t0 = time.time(); jb = dev.run(circuits, shots=a.shots)
            jobs = list(jb) if isinstance(jb, (list, tuple)) else [jb]
            ids = [getattr(j, "id", None) for j in jobs]
            Path(IDS_FILE).write_text(json.dumps({"device": DEVICE, "ids": ids,
                                                  "d": d, "Q": Q, "read_pos": read_pos}, indent=2))
            print(f"  submitted in {time.time()-t0:.1f}s; ids -> {IDS_FILE}")
        t0 = time.time(); raw = [j.result().data.get_counts() for j in jobs]
        print(f"  collected in {time.time()-t0:.1f}s"); src = DEVICE

    def _merge(ds):
        o = {}
        for dd in ds:
            for kk, vv in dd.items(): o[kk] = o.get(kk, 0) + vv
        return o
    counts = [_merge([raw[i] for i in range(len(raw)) if group[i] == k]) for k in range(W)]

    # ---- compare device/local features to engine -------------------------
    print(f"\n  step  max|dev-eng|   corr(dev,eng)   (features = <Sz^k> + <Sz_i Sz_j>)")
    errs, corrs = [], []
    for k, p in enumerate(read_pos):
        fd = counts_to_features(counts[k], d, Q, m, big_endian=bool(a.qbraidapi)); fe = f_eng[p]
        e = float(np.abs(fd - fe).max()); c = float(np.corrcoef(fd, fe)[0, 1])
        errs.append(e); corrs.append(c)
        print(f"  {p:>4}  {e:>11.4f}   {c:>13.4f}")
    me, mc = float(np.mean(errs)), float(np.mean(corrs))
    noise = 1.0 / np.sqrt(eff) + 1.0 / np.sqrt(a.Kref)
    ok = me < 6 * noise and mc > 0.98
    so = (f"{src}: d={d} Q={Q} ({N} qubits) features {'MATCH' if ok else 'DIFFER from'} the "
          f"qudit engine -- mean max-err {me:.4f} (combined noise ~{noise:.4f}), mean corr {mc:.4f} "
          f"over {W} steps. The qudit reservoir runs as a {N}-qubit QIR circuit; "
          f"Q=10,d=8 would be the full 30-qubit free device.")
    print(f"\n[qir_qudit] SO WHAT: {so}")

    if write_xai is not None:
        write_xai(
            str(Path(__file__)), "Spin-s qudit reservoir on qBraid QIR device",
            headline=so,
            purpose=("Validate that the qudit reservoir, emulated as log2(d) qubits per node, "
                     "computes the same features on the QIR device as the qudit engine, and "
                     "establish the qudit->qubit circuit for the 30-qubit headline cell."),
            inputs={"source": src, "d": d, "Q": Q, "qubits N": N, "g": g, "tau": tau,
                    "L": L, "W": W, "shots": a.shots, "Kref": a.Kref},
            method=["Embed each qudit as m=log2(d) qubits; encode/mixer = m-qubit UnitaryGate, "
                    "Sz-Sz coupling = 2m-qubit Diagonal, reset = qc.reset on input-qudit qubits.",
                    "One circuit per readout step; batch device.run([...]); persist/reload ids.",
                    "Counts -> per-qudit level -> Sz^k moments + pairwise; big-endian fix on device."],
            outputs={IDS_FILE: "job ids (resume)", "qir_qudit_device_xai.txt": "this file"},
            results_table="  step  max|dev-eng|  corr\n" +
                          "\n".join(f"  {p:<5} {e:.4f}      {c:.4f}" for p, e, c in zip(read_pos, errs, corrs)),
            interpretation=[so, "corr ~1 and max-err within a few x combined (shot+trajectory) noise "
                            "=> the device reproduces the qudit reservoir; the qudit advantage is the "
                            "physical node/connectivity count on native hardware, demonstrated via tasks."],
            caveats=["Sparse statevector favors low entanglement; all-to-all coupling may strain it as "
                     "N grows toward 30 -> prefer fewer/local couplings for the headline cell.",
                     "Mid-history is approximated by a washout window via fading memory (raise L if drift)."])
        print("[qir_qudit] wrote qir_qudit_device_xai.txt")


if __name__ == "__main__":
    main()
