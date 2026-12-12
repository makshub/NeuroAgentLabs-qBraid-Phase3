#!/usr/bin/env python3
"""
sv_smoketest.py  --  statevector engine smoke test (Option B1) + GPU/speed probe.
Runs on ANY machine with the repo (8-vCPU qBraid box AND your laptop).

Phase G : detect GPU (cupy / torch / nvidia-smi).
Phase 0 : CORRECTNESS -- statevector measurement & Trotter evolution must match the
          density-matrix engine at N=6 (proves the new evolver is right).
Phase 1 : B1 ESP -- does the unitary re-upload reservoir FORGET its initial state in
          the readout features? (the key go/no-go for the simple path).
Phase 3 : SCALING -- time one statevector reservoir step at N=10/15/18/20.

Run from the repo root:  python sv_smoketest.py
"""
import sys, time, shutil
import numpy as np
sys.path.insert(0, "experiments")
import forecast_lib as F   # density engine for the correctness comparison
S = F.S

# ----------------------------------------------------------------- GPU probe
def detect_gpu():
    out = {}
    try:
        import cupy as cp
        out["cupy_devices"] = int(cp.cuda.runtime.getDeviceCount())
    except Exception as e:
        out["cupy_devices"] = f"none ({type(e).__name__})"
    try:
        import torch
        out["torch_cuda"] = bool(torch.cuda.is_available())
    except Exception:
        out["torch_cuda"] = "no torch"
    out["nvidia_smi_on_path"] = bool(shutil.which("nvidia-smi"))
    return out

# ------------------------------------------------------ statevector primitives
def patterns(N):
    idx = np.arange(2 ** N)
    Zpat = np.stack([1.0 - 2.0 * ((idx >> (N - 1 - q)) & 1) for q in range(N)]).astype(float)
    pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
    ZZpat = (np.stack([Zpat[i] * Zpat[j] for i, j in pairs]) if pairs
             else np.zeros((0, 2 ** N)))
    return Zpat, pairs, ZZpat

def apply_1q(psi, q, G, N):
    psi = psi.reshape(2 ** q, 2, 2 ** (N - 1 - q))
    psi = np.tensordot(G, psi, axes=([1], [1]))   # (2, 2^q, 2^r)
    return np.moveaxis(psi, 0, 1).reshape(-1)

def ry_gate(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)

def rx_gate(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)

def measure_sv(psi, Zpat, ZZpat):
    probs = np.abs(psi) ** 2
    return np.concatenate([Zpat @ probs, ZZpat @ probs])

class SVReservoir:
    """Option B1: unitary re-upload reservoir on a statevector (2^N)."""
    def __init__(self, n_input, n_memory, J=1.0, h=1.4, tau=0.25, trotter_steps=1):
        self.N = n_input + n_memory; self.n_input = n_input
        self.J, self.h, self.tau, self.steps = J, h, tau, max(1, trotter_steps)
        self.Zpat, self.pairs, self.ZZpat = patterns(self.N)
        zz_sum = np.zeros(2 ** self.N)
        for i, j in self.pairs:
            zz_sum += self.Zpat[i] * self.Zpat[j]
        dt = tau / self.steps
        self.zz_phase = np.exp(-1j * J * dt * zz_sum)
        self.Rx = rx_gate(2 * h * dt)

    def _evolve(self, psi):
        for _ in range(self.steps):
            psi = psi * self.zz_phase
            for q in range(self.N):
                psi = apply_1q(psi, q, self.Rx, self.N)
        return psi

    def step(self, psi, angles):
        for q in range(self.n_input):
            psi = apply_1q(psi, q, ry_gate(float(angles[q])), self.N)
        return self._evolve(psi)

    def run(self, seq, init="zero", correlators=True):
        psi = np.zeros(2 ** self.N, dtype=complex)
        psi[0 if init == "zero" else (2 ** self.N - 1)] = 1.0  # |0..0> or |1..1>
        feats = []
        for ang in seq:
            psi = self.step(psi, ang)
            feats.append(measure_sv(psi, self.Zpat, self.ZZpat) if correlators
                         else self.Zpat @ np.abs(psi) ** 2)
        return np.array(feats)



class B2Reservoir(SVReservoir):
    """Option B2: stochastic measure+reset trajectory (faithful FN reset on a
    statevector). One trajectory is pure; average K to recover expectations."""
    def run_traj(self, seq, rng, correlators=True):
        N, ni, nm = self.N, self.n_input, self.N - self.n_input
        psi = np.zeros(2 ** N, dtype=complex); psi[0] = 1.0
        out = []
        for ang in seq:
            P = psi.reshape(2 ** ni, 2 ** nm)            # reset block = input qubits
            pin = (np.abs(P) ** 2).sum(axis=1); pin /= pin.sum()
            o = int(rng.choice(2 ** ni, p=pin))          # measure input qubits
            mem = P[o] / np.sqrt(pin[o])                 # collapse
            psi = np.zeros(2 ** N, dtype=complex)
            psi.reshape(2 ** ni, 2 ** nm)[0] = mem       # reset -> |0>
            for q in range(ni):
                psi = apply_1q(psi, q, ry_gate(float(ang[q])), N)
            psi = self._evolve(psi)
            out.append(measure_sv(psi, self.Zpat, self.ZZpat) if correlators
                       else self.Zpat @ np.abs(psi) ** 2)
        return np.array(out)
    def run_avg(self, seq, K, rng, correlators=True):
        acc = 0.0
        for _ in range(K):
            acc = acc + self.run_traj(seq, rng, correlators)
        return acc / K


def main():
    print("=" * 64); print("PHASE G — GPU probe (this machine)")
    for k, v in detect_gpu().items():
        print(f"  {k:>20}: {v}")

    # ---------------------------------------------------------- PHASE 0
    print("=" * 64); print("PHASE 0 — correctness vs density-matrix engine (N=6)")
    N = 6; n_in, n_mem = 2, 4
    res = S.build(n_in, n_mem, 0.25, 1.4)          # density engine, exact U
    U = res._to_cpu(res.U)
    Zpat, pairs, ZZpat = patterns(N)
    rng = np.random.default_rng(0)
    psi = rng.standard_normal(2 ** N) + 1j * rng.standard_normal(2 ** N)
    psi /= np.linalg.norm(psi)
    # statevector: apply exact U, measure
    z_sv = measure_sv(U @ psi, Zpat, ZZpat)
    # density: same U on rho=|psi><psi|, measure with engine
    rho2 = U @ np.outer(psi, psi.conj()) @ U.conj().T
    z_dm = res._to_cpu(res._measure(res._to_x(rho2), correlators=True))
    err = float(np.max(np.abs(z_sv - z_dm)))
    print(f"  max |z_sv - z_dm| = {err:.2e}   ->  {'PASS' if err < 1e-9 else 'FAIL'}")
    # trotter vs exact (statevector), small N
    sv = SVReservoir(n_in, n_mem, J=1.0, h=1.4, tau=0.25, trotter_steps=40)
    psiT = psi.copy()
    psiT = psiT * 1.0
    for _ in range(sv.steps):
        psiT = psiT * sv.zz_phase
        for q in range(N):
            psiT = apply_1q(psiT, q, sv.Rx, N)
    errT = float(np.max(np.abs(measure_sv(psiT, Zpat, ZZpat) - z_sv)))
    print(f"  trotter(40) vs exact U: max feat diff = {errT:.2e}  "
          f"({'close' if errT < 5e-3 else 'LOOSE -> raise trotter_steps'})")

    # ---------------------------------------------------------- PHASE 1
    print("=" * 64); print("PHASE 1 — B1 echo-state test (does it forget the init?)")
    print("  drive the SAME input from init |0..0> vs |1..1>; measure feature")
    print("  divergence after washout. Lower = better fading memory.\n")
    for (ni, nm) in [(2, 4), (3, 5)]:
        Nl = ni + nm
        sv = SVReservoir(ni, nm, J=1.0, h=1.4, tau=0.25, trotter_steps=1)
        T = 220; wash = 60
        seq = rng.uniform(0, np.pi, size=(T, ni))
        fa = sv.run(seq, init="zero"); fb = sv.run(seq, init="ones")
        maxdiff = float(np.abs(fa[wash:] - fb[wash:]).max())
        meandiff = float(np.abs(fa[wash:] - fb[wash:]).mean())
        verdict = "VALID (B1 has fading memory)" if maxdiff < 0.10 else "INVALID (B1 does NOT forget)"
        print(f"  N={Nl} (in={ni},mem={nm}): ESP max-diff={maxdiff:.3f} mean={meandiff:.3f}  -> {verdict}")

    # ---------------------------------------------------------- PHASE 2
    print("=" * 64); print("PHASE 2 — B2 stochastic measure+reset: convergence to EXACT engine")
    print("  one trajectory is a pure statevector; average K to recover expectations.")
    print("  compare to the density engine (matched Trotter) at N=6.\n")
    from reservoir.qrc_engine import QRCParams, QRCReservoir
    ni2, nm2, TS = 2, 4, 2
    res2 = QRCReservoir(QRCParams(n_input=ni2, n_memory=nm2, J=1.0, h=1.4,
                                  tau=0.25, trotter_steps=TS, washout=0))
    T2 = 80; seq2 = rng.uniform(0, np.pi, size=(T2, ni2))
    f_dm = res2.run(seq2, "zero", apply_washout=False, correlators=True)
    b2 = B2Reservoir(ni2, nm2, J=1.0, h=1.4, tau=0.25, trotter_steps=TS)
    print(f"  {'K':>6} {'max_err':>9} {'mean_err':>9} {'time_s':>8}")
    for K in (100, 500, 2000):
        t0 = time.time()
        fb = b2.run_avg(seq2, K, np.random.default_rng(7), correlators=True)
        dt = time.time() - t0
        print(f"  {K:>6} {np.abs(fb - f_dm).max():>9.3f} {np.abs(fb - f_dm).mean():>9.4f} {dt:>8.1f}")
    print("  -> err ~ 1/sqrt(K); B2 VIABLE if it converges to the exact features.")

    # ---------------------------------------------------------- PHASE 3
    print("=" * 64); print("PHASE 3 — statevector scaling (time one reservoir step)")
    print(f"  {'N':>3} {'state_MB':>9} {'ms/step':>9} {'-> full(816)':>14}")
    for N in (10, 15, 18, 20):
        ni = max(1, N // 3); nm = N - ni
        sv = SVReservoir(ni, nm, trotter_steps=1)
        psi = np.zeros(2 ** N, dtype=complex); psi[0] = 1
        ang = rng.uniform(0, np.pi, size=ni)
        sv.step(psi, ang)                              # warm
        t0 = time.time()
        reps = 20
        for _ in range(reps):
            psi = sv.step(psi, ang)
        per = (time.time() - t0) / reps
        mb = (2 ** N) * 16 / 1e6
        print(f"  {N:>3} {mb:>9.1f} {per*1000:>9.1f} {per*816:>12.1f}s")
    print("=" * 64)
    print("Read: Phase 0 PASS = evolver correct. Phase 1 = is B1 viable (ESP<0.10?).")
    print("Phase 3 = statevector speed/reach. Paste all of it.")


if __name__ == "__main__":
    main()
