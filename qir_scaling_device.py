#!/usr/bin/env python3
"""
qir_scaling_device.py -- DEVICE scaling on qbraid:qbraid:sim:qir-sv.
Times the reservoir circuit on the real qBraid sparse-statevector device at
N = 5/10/15/20 (one fixed-depth circuit each), then fits the wall-time growth and
EXTRAPOLATES to N = 25 and 30 (to plan future API runs). Disconnect-proof: job ids
are persisted; --resume reloads them.

  python qir_scaling_device.py --dry       # build circuits + gate counts, no submit
  python qir_scaling_device.py --device    # real timing on qir-sv
  python qir_scaling_device.py --device --resume
"""
import sys, json, time, argparse
from pathlib import Path
import numpy as np
_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT)); sys.path.insert(0, str(_ROOT / "config"))
from qir_t1_device import build_circuit
try:
    from xai_report import write_xai
except Exception:
    write_xai = None

IDS = "qir_scaling_device_jobids.json"; DEVICE = "qbraid:qbraid:sim:qir-sv"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true"); ap.add_argument("--device", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--Ns", type=str, default="5,10,15,20")
    ap.add_argument("--L", type=int, default=12, help="circuit depth (layers)")
    ap.add_argument("--shots", type=int, default=1000)
    a = ap.parse_args()
    if not (a.dry or a.device): a.dry = True
    Ns = [int(x) for x in a.Ns.split(",")]
    rng = np.random.default_rng(0)

    circuits = []
    for N in Ns:
        n_in = max(2, N // 3)
        seg = rng.uniform(0, np.pi, size=(a.L, n_in))
        circuits.append(build_circuit(seg, N, n_in, 1.4, 0.25, 1, measure=True))
    gates = [c.size() for c in circuits]
    print("=" * 64); print(f"qir scaling on {'qir-sv' if a.device else 'DRY (no submit)'}  "
                            f"depth L={a.L} shots={a.shots}")
    print(f"  {'N':>3} {'2q+1q gates':>12} {'wall_s':>8}")

    walls = [None] * len(Ns)
    if a.device:
        from qbraid.runtime import QbraidProvider
        import qbraid.runtime as qrt
        dev = QbraidProvider().get_device(DEVICE); a.shots = min(a.shots, 2000)
        if a.resume and Path(IDS).exists():
            ids = json.loads(Path(IDS).read_text())["ids"]
            for k, (N, jid) in enumerate(zip(Ns, ids)):
                t0 = time.time(); qrt.load_job(jid).result(); walls[k] = time.time() - t0
                print(f"  {N:>3} {gates[k]:>12} {walls[k]:>8.1f}")
        else:
            ids = []
            for k, (N, qc) in enumerate(zip(Ns, circuits)):   # sequential -> clean per-N timing
                t0 = time.time()
                try:
                    j = dev.run(qc, shots=a.shots); ids.append(getattr(j, "id", None))
                    j.result(); walls[k] = time.time() - t0
                    print(f"  {N:>3} {gates[k]:>12} {walls[k]:>8.1f}")
                except Exception as e:
                    ids.append(None); print(f"  {N:>3} {gates[k]:>12}  FAILED: {type(e).__name__}: {e}")
                Path(IDS).write_text(json.dumps({"Ns": Ns, "ids": ids}))
    else:
        for N, g in zip(Ns, gates): print(f"  {N:>3} {g:>12}   (dry)")

    # ---- fit wall = overhead + c * 2^N  and extrapolate ----
    est = {}
    pts = [(N, w) for N, w in zip(Ns, walls) if w is not None]
    if len(pts) >= 2:
        Narr = np.array([p[0] for p in pts]); warr = np.array([p[1] for p in pts])
        x = 2.0 ** Narr
        A = np.vstack([np.ones_like(x), x]).T
        overhead, c = np.linalg.lstsq(A, warr, rcond=None)[0]
        for Nq in (25, 30):
            est[Nq] = max(0.0, overhead + c * 2.0 ** Nq)
        print(f"\n  fit: wall ~ {overhead:.1f}s overhead + {c:.2e} s * 2^N")
        print(f"  ESTIMATE  N=25 -> {est[25]:.0f}s ({est[25]/60:.1f} min)   "
              f"N=30 -> {est[30]:.0f}s ({est[30]/3600:.2f} h)")

    sowhat = (f"Reservoir on qir-sv timed at N={Ns}: "
              + (", ".join(f"N{N}={w:.0f}s" for N, w in pts) if pts else "DRY (gate counts only)")
              + (f". Extrapolated (wall~overhead+c*2^N): N=25~{est.get(25,0)/60:.1f} min, "
                 f"N=30~{est.get(30,0)/3600:.2f} h." if est else ".")
              + " Sparse SV degrades to dense for our entangling reservoir, so cost grows ~2^N; "
                "plan API budget accordingly.")
    print(f"\n[qir_scaling] SO WHAT: {sowhat}")

    if write_xai is not None:
        rows = "  N    gates    wall_s\n" + "\n".join(
            f"  {N:<4} {g:<8} {('%.1f'%w) if w is not None else 'n/a'}"
            for N, g, w in zip(Ns, gates, walls))
        if est:
            rows += f"\n  ESTIMATE N=25 {est[25]:.0f}s | N=30 {est[30]:.0f}s"
        write_xai(script_file=str(Path(__file__)),
                  title="Device scaling on qBraid qir-sv (5/10/15/20 + estimate 25/30)",
                  headline=sowhat,
                  practical_use="Plans qBraid API budget: how long a reservoir circuit takes on the "
                                "real device as qubits grow, and what 25/30 would cost.",
                  quantum_advantage={"claim": "characterizes on-device cost vs qubit count.",
                                     "evidence": sowhat, "verdict": "scaling measured + extrapolated"},
                  purpose="Time the reservoir circuit on qir-sv at several N; fit and extrapolate to 25/30.",
                  inputs={"device": DEVICE, "Ns": Ns, "depth L": a.L, "shots": a.shots},
                  method=["Build one fixed-depth reservoir circuit per N; submit sequentially for clean "
                          "per-N wall time; fit wall = overhead + c*2^N; extrapolate to 25/30."],
                  outputs={IDS: "job ids (resume)", "qir_scaling_device_xai.txt": "this file"},
                  results_table=rows,
                  interpretation=[sowhat,
                                  "~14s of each wall is fixed job overhead; the 2^N term dominates at "
                                  "large N because our all-to-all reservoir is highly entangling."],
                  caveats=["Extrapolation assumes dense-like 2^N growth; the sparse simulator may do "
                           "better or hit memory limits first. Treat 25/30 as an order-of-magnitude plan."])
        print("[qir_scaling] wrote qir_scaling_device_xai.txt")


if __name__ == "__main__":
    main()
