#!/usr/bin/env python3
"""
qir_parallel_probe.py  --  decide the JOB ARCHITECTURE for QIR-sv.

One run answers: do multiple jobs run CONCURRENTLY (so scatter-gather buys real
wall-clock speedup) or SERIALLY (so scatter-gather still wins on robustness /
disconnect-proofing, but not speed)? It also (a) confirms `reset` works on the
device -- our whole reset-and-write reservoir depends on it -- (b) persists job
IDs to disk so a disconnect cannot lose work, and (c) discovers the retrieve-by-id
API we will use in the gather step.

Run (laptop via saved key, or qBraid terminal):
    python qir_parallel_probe.py
Paste the whole output back.
"""
import time, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "config"))
try:
    from xai_report import write_xai
except Exception:
    write_xai = None

print("=" * 64); print("qir_parallel_probe -- job architecture decision")
import qbraid, qiskit
print(f"  qbraid {qbraid.__version__} | qiskit {qiskit.__version__}")
from qbraid.runtime import QbraidProvider
import qbraid.runtime as qrt
from qiskit import QuantumCircuit

DEVICE = "qbraid:qbraid:sim:qir-sv"
provider = QbraidProvider()
device = provider.get_device(DEVICE)
print(f"  device {DEVICE} OK")

# ---- a small reservoir circuit that USES reset (the key op to validate) ------
def reservoir_circuit(N, layers, n_in, rng, J=1.0, h=1.4, tau=0.25):
    qc = QuantumCircuit(N, N)
    for _ in range(layers):
        for q in range(n_in):
            qc.reset(q)                              # <-- reset-and-write
            qc.ry(float(rng.uniform(0, np.pi)), q)
        for q in range(N):
            qc.rx(2 * h * tau, q)
        for i in range(N):
            for j in range(i + 1, N):
                qc.rzz(2 * J * tau, i, j)
    qc.measure(range(N), range(N))
    return qc

N, layers, n_in, shots, M = 6, 4, 2, 100, 5
rng = np.random.default_rng(0)
circs = [reservoir_circuit(N, layers, n_in, rng) for _ in range(M)]
print(f"  {M} circuits, N={N}, {layers} layers (with reset), shots={shots}\n")

def jid(j): return getattr(j, "id", None)

# ---- TEST A: single job (baseline + reset-works check) -----------------------
print("A) single job (baseline; also checks reset works):")
t = time.time()
try:
    jA = device.run(circs[0], shots=shots); rA = jA.result()
    cA = rA.data.get_counts(); tA = time.time() - t
    print(f"   {tA:.1f}s | reset_works={'YES' if cA else 'UNCLEAR'} | id={jid(jA)}")
except Exception as e:
    tA = float("nan")
    print(f"   FAILED: {type(e).__name__}: {e}\n   -> if this is a reset error, the device "
          "rejects mid-circuit reset; we fall back to unitary circuits.")

# ---- TEST B: batch device.run([list]) ----------------------------------------
print("B) batch  device.run([5 circuits]):")
t = time.time()
jb = device.run(circs, shots=shots)
jobsB = list(jb) if isinstance(jb, (list, tuple)) else [jb]
rB = [j.result() for j in jobsB]
tB = time.time() - t
print(f"   {tB:.1f}s total | {tB/M:.1f}s/circ | njobs={len(jobsB)}")

# ---- TEST C: async scatter (submit ALL, then collect) ------------------------
print("C) scatter (submit all non-blocking, then collect):")
t = time.time()
jobsC = [device.run(c, shots=shots) for c in circs]
t_sub = time.time() - t
idsC = [jid(j) for j in jobsC]
t = time.time()
rC = [j.result() for j in jobsC]
t_col = time.time() - t
print(f"   submit {t_sub:.1f}s + collect {t_col:.1f}s = {t_sub + t_col:.1f}s total")
print(f"   job ids: {idsC}")
Path("qir_probe_jobids.json").write_text(json.dumps(
    {"device": DEVICE, "N": N, "shots": shots, "ids": idsC}, indent=2))
print("   wrote qir_probe_jobids.json  (resume after disconnect from these ids)")

# ---- TEST D: discover the retrieve-by-id API (for the gather step) -----------
print("D) retrieve-by-id API discovery (for the gather/resume step):")
target = next((i for i in idsC if i), None)
found = None
cands = []
if hasattr(provider, "load_job"): cands.append(("provider.load_job", provider.load_job))
if hasattr(qrt, "load_job"):      cands.append(("qbraid.runtime.load_job", qrt.load_job))
if hasattr(provider, "get_job"):  cands.append(("provider.get_job", provider.get_job))
for name, fn in cands:
    try:
        jj = fn(target); st = jj.status(); found = name
        print(f"   {name}(id) -> OK (status={st})"); break
    except Exception as e:
        print(f"   {name}(id) -> {type(e).__name__}")
if not found:
    print("   none of the direct loaders worked; gather will use get_jobs() listing.")

# ---- SO WHAT -----------------------------------------------------------------
ratio = (tB / tA) if tA == tA and tA > 0 else float("nan")
if ratio == ratio and ratio < 2.0:
    arch = ("CONCURRENT: 5 jobs ran in ~the time of 1 -> scatter-gather gives a real "
            "wall-clock speedup. Split the window across jobs, submit all, collect.")
elif ratio == ratio:
    arch = ("SERIAL/QUEUE: batch ~= sum of single jobs -> scatter-gather does NOT speed "
            "wall-clock, but STILL wins: job ids on disk make it disconnect-proof and "
            "resumable. Keep windows small; submit, persist ids, collect later.")
else:
    arch = "single-job baseline failed (see A); resolve reset support before architecture."
sowhat = (f"reset on device: {'works' if (tA==tA) else 'check A'}; "
          f"single {tA:.1f}s vs batch-of-{M} {tB:.1f}s (ratio {ratio:.1f}); "
          f"resume API: {found or 'get_jobs fallback'}. {arch}")
print(f"\n[qir_probe] SO WHAT: {sowhat}")

if write_xai is not None:
    write_xai(
        script_file=str(Path(__file__)),
        title="QIR-sv job architecture probe (scatter-gather feasibility)",
        headline=sowhat,
        practical_use=("Running the volatility reservoir on a real qBraid device is a competition "
                       "credibility win, but per-timestep readout needs many circuits. This probe "
                       "decides whether to fan them out as parallel jobs (scatter-gather) and "
                       "confirms the device supports the reset our reservoir needs."),
        quantum_advantage={"claim": "n/a (infrastructure probe)",
                           "evidence": f"reset circuits return counts: {'yes' if tA==tA else 'no'}.",
                           "verdict": arch},
        purpose=("Measure single-job vs batch vs async-scatter wall time on QIR-sv; confirm reset; "
                 "persist job ids; discover the retrieve-by-id API for the gather step."),
        inputs={"device": DEVICE, "circuits": M, "N": N, "layers": layers, "shots": shots},
        method=["Build M reservoir circuits using reset+ry+rzz+rx+measure.",
                "A: time one job. B: time device.run([all]). C: submit all (non-blocking) then "
                "collect, timing each phase. D: try loaders to retrieve a job by id.",
                "Persist job ids to qir_probe_jobids.json for disconnect-proof resume."],
        outputs={"qir_probe_jobids.json": "submitted job ids (for gather/resume)",
                 "qir_parallel_probe_xai.txt": "this file"},
        results_table=(f"  A single      : {tA:.1f}s\n"
                       f"  B batch({M})    : {tB:.1f}s ({tB/M:.1f}s/circ)\n"
                       f"  C scatter     : submit {t_sub:.1f}s + collect {t_col:.1f}s\n"
                       f"  batch/single  : {ratio:.2f}\n"
                       f"  resume API    : {found or 'get_jobs fallback'}"),
        interpretation=[sowhat,
                        "ratio < 2 => jobs run concurrently => scatter-gather speeds wall-clock.",
                        "ratio ~ M => serial queue => scatter-gather still gives robustness/resume."],
        caveats=["QIR-sv sparse SV favors low entanglement; our fully-connected reservoir is "
                 "highly entangling, so validate at N~9-12, not 64.",
                 "Shots add sampling noise to features (like B2 trajectories)."])
    print("[qir_probe] wrote qir_parallel_probe_xai.txt")
