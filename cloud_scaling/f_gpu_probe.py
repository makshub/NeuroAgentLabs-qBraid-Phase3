#!/usr/bin/env python
"""
FULL PATH: C:/Users/milan/code/neuroagent_qrc/cloud_scaling/f_gpu_probe.py

f_gpu_probe.py -- minimal, scientific CPU-vs-GPU timing probe for the reset-free reservoir circuit.

PURPOSE (measurement, NOT forecasting)
  Our GPU stall is a per-circuit COST-BREAKDOWN question, so this probe strips QRC down to ONE circuit and
  times the three stages SEPARATELY, on BOTH devices, across a size ladder:
      [1] build     QASM string -> qiskit circuit           (qasm3.loads)
      [2] transpile circuit -> backend basis                (transpile, opt-level 0)  <- suspected CPU wall
      [3] run       statevector evolve + sample             (AerSimulator.run)        <- the GPU stage
  If [2] dominates at Q16, the fix is batch + fuse-once. If [3] dominates, it is genuinely GPU-bound.

WHAT IT IS AND IS NOT
  - ONE month (one injection window) -> ONE circuit per size. No anchor, no window, no ridge, no scoring.
  - Faithful: builds the REAL reservoir via FC.reset_free_qasm(d,Q,g,tau,angles) + TC._angles(...), the same
    circuit the paper scores -- so the timing table reflects production cost, not a stand-in.
  - Sweeps d=4 Q = 4, 8, 12, 16 by default. d=4 Q16 = 4^16 = 2^32 = ~4.29e9 amplitudes = 64 GB statevector:
    the regime where cuStateVec is expected to WIN and where CPU is infeasible. A VRAM/RAM guard skips a size
    if the projected statevector would not fit, so a big size can never OOM-kill the probe mid-run.
  - Runs each size on CPU and GPU (same circuit, flip device) -> a build/transpile/run x {CPU,GPU} table:
    the crossover point where the GPU starts to win is read directly off it. That table is a methods figure.

REDUCED FOR SPEED (nothing that changes the timing signal)
  - shots small (default 256): sampling is not the bottleneck; we are timing evolve+launch, not statistics.
  - --L short option: run at real L=22 AND a shallow L=2 to see how transpile/run scale with depth (depth is
    what gate fusion attacks). Default sweeps both.
  - single month index (--month) so the circuit is a real one but we pay for exactly one.

ONE-LINE RUNS
  python cloud_scaling/f_gpu_probe.py                                  # d4, Q4/8/12/16, CPU+GPU, L2+L22
  python cloud_scaling/f_gpu_probe.py --q 4,8,12 --devices cpu,gpu     # skip the 64 GB Q16
  python cloud_scaling/f_gpu_probe.py --q 16 --devices gpu --L 22      # just the headline size, GPU only

version 1.1.3  (2026-07-09)  Added --batch-test N: compares N sequential sim.run() calls vs ONE
                             sim.run([N circuits]) batched call at a given (d,Q,L), using N real
                             different months (not N copies). Answers empirically whether the production
                             ladder's device.run_batch() (batch size 25 by default, no CLI override
                             currently exists) gives any real speedup at large Q on a single GPU with
                             --max-inflight 1, or only removes per-month checkpointing for no speed
                             benefit -- BEFORE changing any production code, per project rule (probe
                             first, small scale, then decide architecture).
version 1.1.2  (2026-07-08)  ELIMINATE the QASM round-trip for local timing: stage [1] now calls
                             f_cloud_check.reset_free_circuit() directly (native QuantumCircuit via
                             qrc_circuit.build_perforecast_circuit, UnitaryGate.append -- NO qasm3.dumps
                             + NO qasm3.loads + NO second transpile). This is the SAME construction
                             f_cloud_check's --local-only path already validates against the engine
                             (~5e-14); we did not invent a new circuit. Root cause found: build cost was
                             qasm3.loads() re-parsing text that had JUST been dumped from an equivalent
                             circuit object one call earlier -- pure round-trip waste for local runs
                             (QASM text is only needed for actual cloud-API submission). Added
                             --precision {double,single} (single halves VRAM/RAM for the Q16 fit) and
                             CB.register() on exit per project convention.
version 1.1.1  (2026-07-08)  first cut -- per-stage CPU/GPU timing, one circuit per size, VRAM-guarded.
"""
from __future__ import annotations

import os
import sys
import time
import argparse
import platform
from pathlib import Path

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))                 # cloud_scaling
for extra in ("config", "experiments", "reservoir"):  # repo layout: reach the shared modules + builders
    p = _HERE.parents[1] / extra
    if p.exists():
        sys.path.insert(0, str(p))

import numpy as np                                    # noqa: E402

__version__ = "1.1.3"


def ts():
    return time.strftime("[%H:%M:%S]")


def log(m="", ind=0):
    print(f"{ts()} {'  ' * ind}{m}", flush=True)


def _sizes(s):
    return [int(x) for x in str(s).split(",") if x.strip()]


def _fmt_bytes(nbytes):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if nbytes < 1024 or unit == "TB":
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024


def _state_bytes(d, Q, complex_bytes=16):
    """Statevector size = d^Q amplitudes x complex_bytes (16=complex128 double, 8=complex64 single)."""
    return (d ** Q) * complex_bytes


def _gpu_free_bytes():
    """Best-effort free VRAM in bytes via nvidia-smi; None if unavailable."""
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10)
        return int(out.stdout.strip().split("\n")[0]) * 1024 * 1024
    except Exception:
        return None


def _host_free_bytes():
    try:
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        return None


def _make_sim(device, method="statevector", precision="double"):
    """Build an AerSimulator for CPU or GPU. precision='single' halves VRAM/RAM (complex64) -- needed
    to fit Q16 (2^32 states) in 80GB; 'double' is the default, exact-precision reference."""
    from qiskit_aer import AerSimulator
    if device == "gpu":
        avail = AerSimulator().available_devices()
        if "GPU" not in avail:
            raise RuntimeError(f"GPU requested but Aer reports devices={avail} (no GPU build / not linked)")
        return AerSimulator(method=method, device="GPU", precision=precision)
    return AerSimulator(method=method, device="CPU", precision=precision)


def _time_one(sim, circuit_fn, shots, warmup=False):
    """Time build (construct native QuantumCircuit, NO qasm text) / transpile (once) / run.
    circuit_fn() returns a fresh, untranspiled QuantumCircuit for this month's angles."""
    from qiskit import transpile

    t0 = time.perf_counter()
    circ = circuit_fn()
    t1 = time.perf_counter()
    tcirc = transpile(circ, sim, optimization_level=0)
    t2 = time.perf_counter()
    res = sim.run(tcirc, shots=int(shots)).result()
    t3 = time.perf_counter()

    counts = res.get_counts()
    n_gates = sum(dict(tcirc.count_ops()).values())
    if warmup:
        return None
    return (t1 - t0, t2 - t1, t3 - t2, n_gates, len(counts))


def build_circuit(prep, d, Q, g, tau, L, inj_scale, month):
    """Build ONE real reservoir circuit NATIVELY (qrc_circuit via f_cloud_check.reset_free_circuit) --
    no QASM text, no re-parse. This is the SAME construction f_cloud_check's --local-only path already
    uses (build->transpile->run), just wired into the timing probe."""
    import track_c_common as TC
    import f_cloud_check as FCC
    me = int(prep["month_end"][month])
    angles = TC._angles(prep, me, L, inj_scale)
    return FCC.reset_free_circuit(d, Q, g, tau, angles, measure=True)


def load_prep(npz):
    """Load the prepared monthly data exactly as the ladder does (TC.prep_once), for real angles."""
    import track_c_common as TC
    return TC.prep_once(npz)


def _run_batch_test(a, prep):
    """Answer ONE question: at this (d,Q,L), does batching N circuits into a single sim.run([...]) call
    (what the production ladder's device.run_batch() does for large-Q GPU rungs) actually run them
    concurrently/faster, or does it process them sequentially inside Aer with no speed benefit -- only
    losing per-month checkpointing (no partial written until the WHOLE batch returns)? Uses N different
    real months (like the ladder does), not N copies of one circuit."""
    d, Q, L, N = a.d, a.q[0], a.L[0], a.batch_test
    sv = _state_bytes(d, Q, 8 if a.precision == "single" else 16)
    log("=" * 96)
    log(f"BATCH TEST  d={d}  Q={Q}  L={L}  N={N} circuits  precision={a.precision}", 0)
    log(f"statevector/circuit = {_fmt_bytes(sv)}  ->  total if Aer held all N at once = {_fmt_bytes(sv*N)}", 1)
    log("XAI> if BATCHED total <= SEQUENTIAL total, Aer is doing something beneficial with the list; if "
        "they're roughly equal, Aer is just looping internally and batching only removes per-month "
        "checkpointing for zero speed gain.", 1)

    free = _gpu_free_bytes()
    if free is not None and sv * a.headroom > free:
        log(f"ABORT: a single circuit already needs ~{_fmt_bytes(int(sv*a.headroom))} but only "
            f"{_fmt_bytes(free)} free. Cannot safely test at this size right now.", 1)
        return

    months = list(range(a.month, a.month + N))
    if prep is not None:
        T = prep["T"]
        months = [m if m < T else T - 1 for m in months]
        circuits = [build_circuit(prep, d, Q, a.g, a.tau, L, a.inj_scale, m) for m in months]
    else:
        import f_cloud_check as FCC
        rng = np.random.default_rng(42)
        circuits = [FCC.reset_free_circuit(d, Q, a.g, a.tau, rng.uniform(-1, 1, size=L), measure=True)
                    for _ in range(N)]

    from qiskit import transpile
    sim = _make_sim("gpu", precision=a.precision)
    tcircs = [transpile(c, sim, optimization_level=0) for c in circuits]

    # warmup (charge kernel/JIT init to this, not the timed runs)
    sim.run(tcircs[0], shots=min(a.shots, 32)).result()

    log("-" * 96)
    t0 = time.perf_counter()
    for tc in tcircs:
        sim.run(tc, shots=a.shots).result()
    t_seq = time.perf_counter() - t0
    log(f"SEQUENTIAL: {N} x sim.run(one circuit)  ->  total {t_seq*1e3:10.1f} ms  "
        f"({t_seq/N*1e3:.1f} ms/circuit)", 1)

    t0 = time.perf_counter()
    sim.run(tcircs, shots=a.shots).result()
    t_batch = time.perf_counter() - t0
    log(f"BATCHED:    1 x sim.run([{N} circuits])  ->  total {t_batch*1e3:10.1f} ms  "
        f"({t_batch/N*1e3:.1f} ms/circuit)", 1)

    log("-" * 96)
    ratio = t_seq / t_batch if t_batch > 0 else float("nan")
    log(f"RESULT: batched is {ratio:.2f}x the speed of sequential "
        f"({'FASTER -- batching helps' if ratio > 1.15 else 'NO real benefit -- Aer is looping internally'}).", 0)
    log("If NO real benefit: recommend --batch-size 1 for GPU rungs at this scale (per-month "
        "checkpointing, same wall time, far lower risk per crash/kill).", 0)


def main():
    ap = argparse.ArgumentParser(description="CPU-vs-GPU per-stage timing probe for the reservoir circuit")
    ap.add_argument("--d", type=int, default=4, help="qudit dimension (default 4 = ququart)")
    ap.add_argument("--q", type=_sizes, default=[4, 8, 12, 16], help="node counts to sweep, e.g. 4,8,12,16")
    ap.add_argument("--devices", type=lambda s: [x.strip().lower() for x in s.split(",")],
                    default=["cpu", "gpu"], help="cpu,gpu")
    ap.add_argument("--L", type=_sizes, default=[2, 22], help="injection depths to sweep, e.g. 2,22")
    ap.add_argument("--g", type=float, default=1.5)
    ap.add_argument("--tau", type=float, default=0.30)
    ap.add_argument("--inj-scale", dest="inj_scale", type=float, default=0.44)
    ap.add_argument("--shots", type=int, default=256, help="small on purpose; sampling is not the bottleneck")
    ap.add_argument("--month", type=int, default=100, help="which month's real angles to use")
    ap.add_argument("--npz", default="data/processed/sp500_clean_v3.npz", help="prep data (ladder default)")
    ap.add_argument("--headroom", type=float, default=1.6, help="require free_mem >= headroom x statevector")
    ap.add_argument("--precision", default="double", choices=["double", "single"],
                    help="single (complex64) halves VRAM/RAM -- needed to fit Q16 (2^32) in 80GB")
    ap.add_argument("--batch-test", dest="batch_test", type=int, default=0,
                    help="if >0, skip the normal sweep and instead compare N SEQUENTIAL sim.run() calls "
                         "vs ONE sim.run([N circuits]) batched call, at the FIRST --d/--q/--L given. "
                         "Answers: does device.run_batch() (used by the production ladder for large-Q GPU "
                         "rungs) give any real speedup at this scale, or does it only cost checkpointing "
                         "(no partial written until the whole batch returns)?")
    a = ap.parse_args()

    log("=" * 96)
    log(f"F GPU PROBE  v{__version__}   d={a.d}  Q={a.q}  devices={a.devices}  L={a.L}  shots={a.shots}")
    log("=" * 96)
    log(f"python {platform.python_version()}  ({sys.executable})", 1)
    try:
        import qiskit, qiskit_aer
        log(f"qiskit {qiskit.__version__} | aer {qiskit_aer.__version__} | "
            f"aer devices {qiskit_aer.AerSimulator().available_devices()}", 1)
    except Exception as e:
        log(f"could not import qiskit/aer: {type(e).__name__}: {e}", 1); return

    log("XAI> ONE real reservoir circuit per (Q, L); we time BUILD / TRANSPILE / RUN separately on each "
        "device. If TRANSPILE dominates at large Q, the fix is batch+fuse-once (Phase 1); if RUN dominates, "
        "it is genuinely GPU-bound. d=4 Q16 = 2^32 = 64 GB: GPU-only, CPU infeasible.", 1)

    try:
        prep = load_prep(a.npz)
        T = prep["T"]
        if a.month >= T:
            a.month = T // 2
        log(f"prep loaded: T={T} months (using month index {a.month})", 1)
    except Exception as e:
        log(f"could not load prep ({type(e).__name__}: {e}); falling back to random angles for pure "
            "circuit-cost timing.", 1)
        prep = None

    if a.batch_test > 0:
        _run_batch_test(a, prep)
        return

    rows = []
    complex_bytes = 8 if a.precision == "single" else 16
    for Q in a.q:
        sv = _state_bytes(a.d, Q, complex_bytes)
        log("-" * 96)
        log(f"d={a.d}  Q={Q}   Hilbert dim = {a.d}^{Q} = {a.d**Q:,}   statevector = {_fmt_bytes(sv)} "
            f"({a.precision})", 1)
        for L in a.L:
            # ONE circuit_fn per (Q,L), reused for cpu and gpu -- native QuantumCircuit, no QASM text.
            try:
                if prep is not None:
                    circuit_fn = lambda: build_circuit(prep, a.d, Q, a.g, a.tau, L, a.inj_scale, a.month)
                else:
                    import f_cloud_check as FCC
                    rng = np.random.default_rng(42)
                    ang = rng.uniform(-1, 1, size=L)
                    circuit_fn = lambda: FCC.reset_free_circuit(a.d, Q, a.g, a.tau, ang, measure=True)
                circuit_fn()   # construction smoke-test before timing loop (fails fast, cheap)
            except Exception as e:
                log(f"L={L}: circuit BUILD failed: {type(e).__name__}: {str(e)[:200]}", 2)
                continue

            for dev in a.devices:
                # memory guard -- never OOM-kill the probe
                free = _gpu_free_bytes() if dev == "gpu" else _host_free_bytes()
                need = int(sv * a.headroom)
                if free is not None and need > free:
                    log(f"L={L} {dev.upper():3}: SKIP -- needs ~{_fmt_bytes(need)} but only "
                        f"{_fmt_bytes(free)} free (statevector won't fit).", 2)
                    rows.append((Q, L, dev, None, None, None, None, "skip:oom"))
                    continue
                try:
                    sim = _make_sim(dev, precision=a.precision)
                    _time_one(sim, circuit_fn, min(a.shots, 32), warmup=True)   # charge kernel/JIT init
                    b, tr, rn, ng, nc = _time_one(sim, circuit_fn, a.shots)
                    total = b + tr + rn
                    log(f"L={L:>2} {dev.upper():3}: build {b*1e3:8.1f} ms | transpile {tr*1e3:8.1f} ms | "
                        f"run {rn*1e3:9.1f} ms | total {total*1e3:9.1f} ms | gates {ng:,} | counts {nc}", 2)
                    rows.append((Q, L, dev, b, tr, rn, ng, "ok"))
                except Exception as e:
                    log(f"L={L} {dev.upper():3}: FAILED -- {type(e).__name__}: {str(e)[:200]}", 2)
                    rows.append((Q, L, dev, None, None, None, None, f"err:{type(e).__name__}"))

    # ---- summary table (the methods figure) ----
    log("=" * 96)
    log("SUMMARY  (ms; build / transpile / run)  -- crossover = where GPU run beats CPU run", 0)
    log(f"{'d':>2} {'Q':>3} {'L':>3} {'dev':>4} {'build':>10} {'transpile':>11} {'run':>11} "
        f"{'total':>11} {'status':>10}", 1)
    for (Q, L, dev, b, tr, rn, ng, st) in rows:
        if b is None:
            log(f"{a.d:>2} {Q:>3} {L:>3} {dev:>4} {'-':>10} {'-':>11} {'-':>11} {'-':>11} {st:>10}", 1)
        else:
            log(f"{a.d:>2} {Q:>3} {L:>3} {dev:>4} {b*1e3:>10.1f} {tr*1e3:>11.1f} {rn*1e3:>11.1f} "
                f"{(b+tr+rn)*1e3:>11.1f} {st:>10}", 1)
    log("=" * 96)
    log("READ IT: if TRANSPILE >> RUN at large Q -> Phase 1 (batch + fuse-once, transpile once per rung). "
        "If GPU RUN << CPU RUN at Q>=12 -> GPU crossover confirmed; Q16 (64 GB) is GPU-only. Paste this table.", 0)

    # csv for the record
    try:
        import csv
        out = _HERE.parents[1] / "logs" / "gpu_probe_timing.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        new = not out.exists()
        with open(out, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["ts", "d", "Q", "L", "device", "build_s", "transpile_s", "run_s", "gates", "status"])
            for (Q, L, dev, b, tr, rn, ng, st) in rows:
                w.writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), a.d, Q, L, dev, b, tr, rn, ng, st])
        log(f"wrote {out}", 1)
    except Exception as e:
        log(f"(csv write skipped: {type(e).__name__}: {e})", 1)

    try:
        import config_baseline_db as CB
        CB.register(__file__, __version__,
                    "per-stage CPU/GPU timing via native reset_free_circuit (no QASM round-trip)")
    except Exception:
        pass


if __name__ == "__main__":
    main()
