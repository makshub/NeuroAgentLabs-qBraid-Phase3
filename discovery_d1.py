#!/usr/bin/env python3
"""
discovery_d1.py  --  MEASURE the real performance baselines of the d1 reservoir
                     on THIS machine, then project accurate campaign ETAs.

WHY THIS EXISTS
    No honest ETA is possible until three things are measured on the actual
    hardware: (1) how long one reservoir run costs at each Q, (2) how badly
    parallel workers fight for memory bandwidth once the statevector spills
    cache, and (3) whether BLAS is really pinned to 1 thread in the workers.
    This script measures exactly those and prints a projected-ETA table built
    from YOUR numbers -- no guessing.

WHAT IT DOES NOT DO
    It changes nothing in the pipeline. It imports d1_qudit and only TIMES it.
    Read-only, safe to run any time.

RUN
    python discovery_d1.py                          # Q<=6, widths 1,2,4,8
    python discovery_d1.py --qmax 5 --widths 1,4    # lighter
Output: live progress + ETA to the console, and discovery_xai.txt in this folder.
"""
from __future__ import annotations
import os, sys, time, argparse, platform
import multiprocessing as mp

# --- replicate d1_qudit's BLAS guard EXACTLY, BEFORE numpy is imported, so the
#     pinning probe reflects what the real pipeline workers do (d1 sets these at
#     its module top, before `import numpy`). If this guard is wrong, the test lies.
if os.environ.get("D1_BLAS1") == "1":
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_v] = "1"
from pathlib import Path
import numpy as np
import d1_qudit as Q1

# the real campaign parameters (so costs/ETAs reflect the actual jobs)
CFG = dict(K_sel=200, sel_len=200, esp_len=120, kmax=25, K_final=300, final_len=520,
           grid_g=[2.0, 3.0, 4.0, 6.0], grid_tau=[0.40, 0.60])
CONT_K, CONT_LEN = 200, 200          # contention-probe drive size (spills L3 at Q6)
L3_SPILL_MB = 8.0                    # arrays bigger than this leave typical L3 cache


# ----------------------------------------------------------------- helpers ----
def hms(s):
    if s < 90:    return f"{s:.1f}s"
    if s < 5400:  return f"{s / 60:.1f}min"
    return f"{s / 3600:.2f}h"

def now():  return time.strftime("%H:%M:%S")
def log(m): print(f"[{now()}] {m}", flush=True)
def mb_of(d, Q, K): return K * (d ** Q) * 16 / 1e6


# --------------------------------------------------- spawn-safe workers --------
def _drive_once(args):
    """Build a reservoir and TIME one drive (serial in this process). Returns the
    elapsed seconds. Each call uses an independent int seed."""
    d, Q, K, length, seed = args
    eng = Q1.QuditReservoir(Q1.QP(n_input=1, n_memory=Q - 1, d=d, h=4.0, tau=0.6,
                                  washout=40, K=K, seed=seed))
    seq = np.random.default_rng(seed).uniform(0, 1, length)
    t = time.time()
    eng._run_avg_core(seq, K, "zero", "feat", seed, 0, K)
    return time.time() - t


def _blas_seen(_):
    """Report, from INSIDE a spawned worker, what thread settings are in effect."""
    import os as _os
    info = {v: _os.environ.get(v, "UNSET") for v in
            ("D1_BLAS1", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    try:
        from threadpoolctl import threadpool_info
        info["runtime"] = ", ".join(f"{i['internal_api']}={i['num_threads']}t"
                                    for i in threadpool_info()) or "(none found)"
    except Exception:
        info["runtime"] = "(threadpoolctl not installed -- env vars above are the signal)"
    return info


# --------------------------------------------------------------- probes --------
def probe_A_cost_curve(d, qs):
    log("=" * 70)
    log("PROBE A  per-Q cost of ONE final-size drive (K=300, len=520), serial")
    log("  so-what: the atomic cost t(Q); every ETA is built from this, and the")
    log("           Q where the jump exceeds ~4x is your cache cliff.")
    t_final, prev = {}, None
    for i, Q in enumerate(qs):
        mb = mb_of(d, Q, CFG["K_final"])
        est = f"   est ~{hms(prev * 4.5)}" if prev else ""
        spill = "  <- spills L3" if mb > L3_SPILL_MB else ""
        log(f"  [{i+1}/{len(qs)}] Q={Q}  D={d**Q}  ({mb:.1f}MB{spill}){est}  running...")
        t = _drive_once((d, Q, CFG["K_final"], CFG["final_len"], 42))
        mult = f"   [{t/prev:.1f}x prev]" if prev else ""
        log(f"        Q={Q}: {hms(t)}{mult}")
        t_final[Q] = t; prev = t
    return t_final


def probe_B_split(d, Q):
    log("=" * 70)
    log(f"PROBE B  selection vs final split at Q={Q}, serial")
    log("  so-what: confirms selection is the bulk (so 'select-once' really saves);")
    log("           gives R = selection/final used in the ETA model.")
    val_ss, grid_ss, drv_ss, traj_ss = np.random.SeedSequence(42).spawn(4)
    log("        running 8-point grid selection ...")
    tA = time.time()
    sel = Q1.select_point(d, Q, CFG["grid_g"], CFG["grid_tau"], CFG["K_sel"], CFG["sel_len"],
                          CFG["esp_len"], CFG["kmax"], seed=val_ss, traj_seed=grid_ss, pool=None)
    tA = time.time() - tA
    log(f"        selection: {hms(tA)}   (picked g={sel.get('g')}, tau={sel.get('tau')})")
    log("        running 1 final drive ...")
    tB = _drive_once((d, Q, CFG["K_final"], CFG["final_len"], 7))
    R = tA / tB if tB else float("nan")
    log(f"        final: {hms(tB)}   ->  selection is {100*tA/(tA+tB):.0f}% of a cell,  R=sel/final={R:.2f}")
    return tA, tB, R


def probe_C_contention(d, Q, widths):
    log("=" * 70)
    log(f"PROBE C  parallel contention at Q={Q} (K={CONT_K}, {mb_of(d,Q,CONT_K):.1f}MB/run)")
    log("  so-what: THE number that turned 3h into 19h. If 4 copies each run ~4x")
    log("           slower, the workers are useless at this Q -> use fewer workers.")
    res = {}
    base = None
    for w in widths:
        jobs = [(d, Q, CONT_K, CONT_LEN, 100 + k) for k in range(w)]
        est = f"   est ~{hms(base * (w if w <= 4 else w*1.3) / min(w,4))}" if base else ""
        log(f"        width {w}: launching {w} simultaneous run(s){est} ...")
        t0 = time.time()
        if w == 1:
            per = [_drive_once(jobs[0])]
        else:
            os.environ["D1_BLAS1"] = "1"
            with mp.get_context("spawn").Pool(w) as pool:
                per = pool.map(_drive_once, jobs)
        wall = time.time() - t0
        mean_run = float(np.mean(per))
        if base is None: base = mean_run
        slow = mean_run / base
        thru = (base * w) / wall          # effective speedup vs 1 run (ideal = w)
        eff = thru / w                    # parallel efficiency (ideal = 1.0)
        res[w] = dict(wall=wall, mean_run=mean_run, slow=slow, thru=thru, eff=eff)
        log(f"        width {w}: each run {hms(mean_run)} ({slow:.2f}x solo)   "
            f"throughput {thru:.2f}x   efficiency {eff*100:.0f}%")
    return res


def probe_D_blas():
    log("=" * 70)
    log("PROBE D  is BLAS actually pinned to 1 thread inside a spawned worker?")
    log("  so-what: if NOT pinned, oversubscription is part of the slowdown and is")
    log("           a one-line fix; if pinned, we rule it out.")
    os.environ["D1_BLAS1"] = "1"
    with mp.get_context("spawn").Pool(1) as pool:
        info = pool.map(_blas_seen, [0])[0]
    pinned = info.get("OMP_NUM_THREADS") == "1"
    log(f"        worker sees: D1_BLAS1={info['D1_BLAS1']}  OMP={info['OMP_NUM_THREADS']}  "
        f"OPENBLAS={info['OPENBLAS_NUM_THREADS']}  MKL={info['MKL_NUM_THREADS']}")
    log(f"        runtime threadpools: {info['runtime']}")
    log(f"        VERDICT: BLAS pinning {'CONFIRMED (1 thread)' if pinned else 'NOT in effect (!)'}")
    return info, pinned


def probe_E_memory(d, qs_ext, widths):
    log("=" * 70)
    log("PROBE E  memory headroom -> highest Q/D before swapping")
    try:
        import psutil
        ram = psutil.virtual_memory().total / 1e9
        ram_src = "psutil"
    except Exception:
        ram = None; ram_src = "unknown (psutil not installed)"
    log(f"        total RAM: {f'{ram:.1f} GB' if ram else 'unknown'} ({ram_src})")
    rows = []
    for Q in qs_ext:
        per_worker = mb_of(d, Q, CFG["K_final"]) * 3 / 1000   # ~3x for intermediates, GB
        rows.append((Q, d ** Q, per_worker))
        warn = ""
        if ram:
            for w in widths:
                if per_worker * w > 0.8 * ram:
                    warn = f"  <- {w} workers would exceed 80% RAM"; break
        log(f"        Q={Q}: D={d**Q:>7}  ~{per_worker:.2f} GB/worker (peak){warn}")
    return ram, rows


# ----------------------------------------------------- ETA projection ----------
def project_eta(d, t_final, R, cont, qs_campaign, n_seeds, widths):
    """Project campaign wall-time from measured pieces.
    ASSUMPTIONS (stated so the projection is honest):
      * per-cell work: end-to-end = N*(R+1)*t_final ; select-once = (R+N)*t_final
      * R (selection/final) measured at one Q, assumed ~constant across Q
      * parallel throughput from Probe C applied at cache-spilling Q; near-ideal
        (= min(w, cores)) where the array fits cache. t_final extrapolated for any
        Q beyond Probe A using the last measured per-Q multiplier.
    """
    qs = sorted(t_final)
    tf = dict(t_final)
    # extrapolate t_final for campaign Qs beyond what Probe A measured
    if len(qs) >= 2:
        last_mult = tf[qs[-1]] / tf[qs[-2]]
    else:
        last_mult = 4.5
    for Q in qs_campaign:
        if Q not in tf:
            base_q = max(q for q in tf if q < Q)
            v = tf[base_q]
            for _ in range(Q - base_q):
                v *= last_mult
            tf[Q] = v
    out = {}
    for w in widths:
        # throughput at spilling Q from Probe C; near-ideal where it fits cache
        thru_spill = cont.get(w, {}).get("thru", min(w, 4))
        e2e_wall = once_wall = 0.0
        for Q in qs_campaign:
            spills = mb_of(d, Q, CFG["K_final"]) > L3_SPILL_MB
            thru = thru_spill if spills else min(w, 4)
            e2e_work = n_seeds * (R + 1) * tf[Q]
            once_work = (R + n_seeds) * tf[Q]
            e2e_wall += e2e_work / max(thru, 1e-9)
            once_wall += once_work / max(thru, 1e-9)
        out[w] = (e2e_wall, once_wall)
    return tf, out


# ------------------------------------------------------------- report ----------
def write_report(path, d, qs, t_final, split, cont, blas, mem, eta_tf, eta, qs_campaign,
                 n_seeds, widths):
    tA, tB, R = split
    blas_info, pinned = blas
    ram, mem_rows = mem
    L = []
    P = L.append
    P("=" * 92)
    P("DISCOVERY REPORT  --  d1 reservoir performance baselines (this machine)")
    P(f"run at : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    P(f"machine: {platform.processor() or platform.machine()}  |  "
      f"{os.cpu_count()} logical CPUs  |  RAM {f'{ram:.1f} GB' if ram else 'unknown'}")
    P("=" * 92)
    P("")
    P("Pure measurement of the existing pipeline (nothing changed). Read like a lab")
    P("panel: each number has a meaning and a so-what. The final table projects")
    P("campaign wall-times from these measurements -- the basis for honest ETAs.")
    P("")
    # bottom line
    cliff = next((qs[i] for i in range(1, len(qs))
                  if t_final[qs[i]] / t_final[qs[i-1]] > 6), None)
    w4 = cont.get(4, {})
    P("-" * 92); P("0. BOTTOM LINE"); P("-" * 92)
    if cliff:
        P(f"  - Cache cliff at Q={cliff}: per-run cost jumps "
          f"{(t_final[cliff]/t_final[cliff-1]):.1f}x there.")
    else:
        P("  - No sharp cache cliff seen in the measured range.")
    if w4:
        verdict = ("workers help little here; use fewer workers / serialize the spilling cells"
                   if w4["eff"] < 0.5 else "parallelism still pays at this width")
        P(f"  - 4 parallel workers run at {w4['eff']*100:.0f}% efficiency "
          f"(each {w4['slow']:.1f}x slower than solo)  ->  {verdict}.")
    P(f"  - BLAS pinning in workers: {'CONFIRMED' if pinned else 'NOT IN EFFECT -- fix this first'}.")
    best = min(eta, key=lambda w: eta[w][1])
    P(f"  - Projected d=4 Q={qs_campaign[0]}-{qs_campaign[-1]} {n_seeds}-seed campaign, select-once @ {best} workers: "
      f"~{hms(eta[best][1])}  (vs end-to-end ~{hms(eta[best][0])}).")
    P("")
    # probe A
    P("-" * 92); P("1. PER-Q COST  (one final-size drive, K=300 len=520)"); P("-" * 92)
    P(f"  {'Q':>3} {'D':>8} {'MB':>8} {'time':>10} {'x prev':>8}")
    prev = None
    for Q in qs:
        mult = f"{t_final[Q]/prev:.1f}x" if prev else "-"
        P(f"  {Q:>3} {d**Q:>8} {mb_of(d,Q,CFG['K_final']):>8.1f} {hms(t_final[Q]):>10} {mult:>8}")
        prev = t_final[Q]
    P("  meaning: a >4x step is the cache cliff (statevector left L3). Below it,")
    P("           cost scales ~4x/step (the d=4 dimension growth) -- that's normal.")
    P("")
    # probe B
    P("-" * 92); P("2. SELECTION vs FINAL SPLIT"); P("-" * 92)
    P(f"  selection (8-point grid): {hms(tA)}   ({100*tA/(tA+tB):.0f}% of a cell)")
    P(f"  final (1 drive)         : {hms(tB)}   ({100*tB/(tA+tB):.0f}% of a cell)")
    P(f"  R = selection/final     : {R:.2f}")
    P("  meaning: multi-seed currently re-runs SELECTION for every seed. Selecting")
    P(f"           once and measuring {n_seeds} seeds cuts work from N*(R+1) to (R+N) units.")
    P("")
    # probe C
    P("-" * 92); P("3. PARALLEL CONTENTION  (Q6, the spilling regime)"); P("-" * 92)
    P(f"  {'width':>6} {'each run':>10} {'vs solo':>9} {'throughput':>11} {'efficiency':>11}")
    for w in sorted(cont):
        c = cont[w]
        P(f"  {w:>6} {hms(c['mean_run']):>10} {c['slow']:>8.2f}x {c['thru']:>10.2f}x {c['eff']*100:>10.0f}%")
    P("  meaning: efficiency = throughput / width. 100% = perfect scaling; if it")
    P("           collapses as width grows, the cells are memory-bandwidth-bound and")
    P("           adding workers mostly adds heat. The peak-efficiency width is best.")
    P("")
    # probe D
    P("-" * 92); P("4. BLAS PINNING  (inside a spawned worker)"); P("-" * 92)
    P(f"  D1_BLAS1={blas_info['D1_BLAS1']}  OMP={blas_info['OMP_NUM_THREADS']}  "
      f"OPENBLAS={blas_info['OPENBLAS_NUM_THREADS']}  MKL={blas_info['MKL_NUM_THREADS']}")
    P(f"  runtime: {blas_info['runtime']}")
    P(f"  VERDICT: {'PASS -- 1 thread/worker, no oversubscription' if pinned else 'FAIL -- workers not pinned; 4 workers x N BLAS threads oversubscribe'}")
    P("")
    # probe E
    P("-" * 92); P("5. MEMORY HEADROOM"); P("-" * 92)
    P(f"  total RAM: {f'{ram:.1f} GB' if ram else 'unknown'}")
    P(f"  {'Q':>3} {'D':>8} {'GB/worker(peak)':>16}")
    for Q, D, g in mem_rows:
        P(f"  {Q:>3} {D:>8} {g:>16.2f}")
    P("  meaning: peak ~ 3x the statevector (intermediates). At W workers multiply")
    P("           by W; staying under ~80% RAM avoids swapping (which is catastrophic).")
    P("")
    # ETA table
    P("-" * 92); P(f"6. PROJECTED CAMPAIGN ETA  (d=4, Q={qs_campaign[0]}-{qs_campaign[-1]}, {n_seeds} seeds)"); P("-" * 92)
    P("  Built from the measurements above. Assumptions stated in project_eta().")
    P(f"  {'workers':>7} {'end-to-end (now)':>18} {'select-once':>14} {'speedup':>9}")
    for w in sorted(eta):
        e2e, once = eta[w]
        P(f"  {w:>7} {hms(e2e):>18} {hms(once):>14} {e2e/once:>8.1f}x")
    P("")
    P("  Q used (extrapolated beyond Probe A with last per-Q multiplier):")
    P("   " + "  ".join(f"Q{Q}={hms(eta_tf[Q])}" for Q in qs_campaign))
    P("")
    P("NEXT: with these numbers I will write the fix plan (select-once + worker count")
    P("      + any BLAS fix), with a grounded ETA, for your approval -- then build small.")
    Path(path).write_text("\n".join(L), encoding="utf-8")
    return "\n".join(L)


# ===================================================================== LOCAL ===
def run_local_discovery(a):
    """Measure the LOCAL numpy engine: per-Q cost, parallel contention, BLAS
    pinning, memory headroom -> projected campaign ETA. These are CPU concepts
    (cache, memory bandwidth, threads); they do not exist on qBraid."""
    d = a.d
    qs = list(range(3, a.qmax + 1))
    widths = [int(x) for x in a.widths.split(",") if x.strip()]
    qs_campaign = list(range(3, a.campaign_qmax + 1))
    cont_Q = min(6, a.qmax)

    t0 = time.time()
    log(f"DISCOVERY [LOCAL engine]  d={d}  cost-curve Q=3..{a.qmax}  "
        f"contention@Q{cont_Q} widths={widths}")
    log(f"machine: {os.cpu_count()} logical CPUs  |  measuring on THIS hardware (no estimates)")
    log("")
    t_final = probe_A_cost_curve(d, qs)
    split = probe_B_split(d, min(5, a.qmax))
    cont = probe_C_contention(d, cont_Q, widths)
    blas = probe_D_blas()
    mem = probe_E_memory(d, qs_campaign, widths)
    eta_tf, eta = project_eta(d, t_final, split[2], cont, qs_campaign, a.seeds, widths)
    out = Path(__file__).resolve().parent / "discovery_local_xai.txt"
    log(""); log(f"writing report -> {out}")
    report = write_report(out, d, qs, t_final, split, cont, blas, mem, eta_tf, eta,
                          qs_campaign, a.seeds, widths)
    log(""); log(f"DONE in {hms(time.time() - t0)}.  Full report in discovery_local_xai.txt"); log("")
    print("\n".join(report.split("\n")[:200]))


# ==================================================================== QBRAID ===
# Focus: the FREE qBraid QIR statevector simulator (qbraid_qir_simulator).
# Facts (from qBraid) that drive this budget -- the constraint is WALL-TIME and
# the qubit ceiling, NOT credits (the QIR sim is 0 credits):
#   * cost          : FREE (0 credits / shot / task / minute)
#   * exact expvals : NOT available remotely -> only sampled counts (shot noise)
#   * max shots     : 2000 per job
#   * qubit ceiling : 30 (N = log2(d) * Q)
#   * max batch     : 10 circuits per device.run([...]) call -> must chunk
#   * rate limit    : 100 API requests / minute
#   * no queue      : on-demand; ~3-8s round-trip for a 20q depth-200 circuit
# Per-circuit wall-time grows steeply near the ceiling (qBraid's own estimates):
#   N<=20 ~5s, 24q ~10s, 28q ~180s, 30q ~900s (memory-timeout risk).
DEVICE = "qbraid:qbraid:sim:qir-sv"      # QRN used by d1_qudit (alias: "qbraid_qir_simulator")
QB_CEILING = 30
QB_MAX_BATCH = 10
QB_MAX_SHOTS = 2000
QB_RATE_PER_MIN = 100


def qb_sec_per_circuit(N):
    """qBraid's wall-time estimate per circuit at N qubits (override via --calibrate)."""
    pts = [(20, 5.0), (24, 10.0), (28, 180.0), (30, 900.0)]
    if N <= pts[0][0]:  return pts[0][1]
    if N >= pts[-1][0]: return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= N <= x1:
            f = (N - x0) / (x1 - x0)
            return y0 * (y1 / y0) ** f          # geometric interpolation
    return pts[-1][1]


def shot_noise(shots):
    """Worst-case 1-sigma sampling error on a <Z> estimate from `shots` shots."""
    return 1.0 / (shots ** 0.5)


def _parse_qcells(s):
    out = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok: continue
        dd, qq = tok.split(":"); out.append((int(dd), int(qq)))
    return out


def _qb_balance():
    """Read credit balance via qbraid_core (qBraid's documented call). Returns
    float credits or None. The QIR sim is free, so this is mainly a sanity check
    (and useful later for paid backends like SV1)."""
    try:
        from qbraid_core import QbraidSessionV1
        session = QbraidSessionV1()
        user = session.get("/user").json()
        org = user["user"]["lastOrganizationId"]
        return float(user["organizations"][org]["wallet"]["qbraidCredits"])
    except Exception:
        return None


def qb_cell_budget(d, Q, a, sec_per_circuit=None):
    """DRY RUN: build this cell's circuits locally and budget WALL-TIME on the
    free QIR sim. Submits nothing. The cost model is batches-of-10 run in parallel
    cloud-side, sequential across batches."""
    m = Q1._m(d); N = m * Q
    rng = np.random.default_rng(a.seed)
    inp = rng.uniform(0, 1, size=(a.L + a.W, a.n_in))
    read_pos = list(range(a.L, a.L + a.W))
    depths, gates, cxs = [], [], []
    for p in read_pos:
        qc, _, _ = Q1.build_circuit(inp[:p + 1], d, Q, a.n_in, 1.0, a.g, a.tau, a.S,
                                    measure=True, to_basis=True)
        ops = qc.count_ops()
        depths.append(qc.depth()); gates.append(sum(ops.values())); cxs.append(ops.get("cx", 0))
    circuits = a.W * a.reps
    shots = min(a.shots, QB_MAX_SHOTS)
    batches = -(-circuits // QB_MAX_BATCH)               # ceil: chunks of 10
    spc = sec_per_circuit if sec_per_circuit else qb_sec_per_circuit(N)
    # batches run sequentially; within a batch up to 10 circuits run in parallel
    est_wall = batches * spc
    return dict(d=d, Q=Q, N=N, over_ceiling=N > QB_CEILING, circuits=circuits, shots=shots,
                total_shots=circuits * shots, batches=batches, est_wall=est_wall,
                max_depth=max(depths), max_gates=max(gates), max_cx=max(cxs),
                noise=shot_noise(shots * a.reps))


def qb_ping(a):
    log("PROBE Q1  qBraid connectivity + device metadata (no job submitted)")
    try:
        from qbraid.runtime import QbraidProvider
        dev = QbraidProvider().get_device(DEVICE)
    except Exception as e:
        log(f"  could NOT reach qBraid: {type(e).__name__}: {e}")
        log("  (check your qBraid credentials / that the qbraid package is installed)")
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    info = {"ok": True, "device": DEVICE}
    for attr in ("num_qubits", "status", "profile", "metadata"):
        try:
            v = getattr(dev, attr); v = v() if callable(v) else v
            info[attr] = str(v)[:160]
        except Exception:
            continue
    bal = _qb_balance(); info["balance"] = bal
    log(f"  device reachable: {DEVICE}")
    for k in ("num_qubits", "status", "profile", "metadata"):
        if k in info: log(f"    {k}: {info[k]}")
    log(f"  credit balance: {bal if bal is not None else '(not auto-readable -- see dashboard)'}")
    return info


def qb_calibrate(a):
    log("PROBE Q3  LIVE calibration -- submits ONE tiny job (spends a few credits)")
    try:
        from qbraid.runtime import QbraidProvider
        dev = QbraidProvider().get_device(DEVICE)
    except Exception as e:
        log(f"  could not reach qBraid: {e}"); return None
    bal0 = _qb_balance()
    inp = np.random.default_rng(0).uniform(0, 1, size=(2, 1))
    qc, _, _ = Q1.build_circuit(inp, 2, 2, 1, 1.0, a.g, a.tau, a.S, measure=True, to_basis=True)
    shots = min(a.cal_shots, 200)
    log(f"  submitting 1 circuit x {shots} shots (2 qubits) ...")
    t0 = time.time()
    try:
        jb = dev.run([qc], shots=shots)
    except Exception as e:
        log(f"  submit FAILED: {e}"); return None
    jobs = list(jb) if isinstance(jb, (list, tuple)) else [jb]
    sub = time.time() - t0
    log(f"  submitted in {sub:.1f}s; polling for result (live ETA below) ...")
    t1 = time.time()
    try:
        Q1.collect_with_progress(jobs, "discovery_caljob.json", max_wait=600, poll=10)
        ok = True
    except Exception as e:
        log(f"  collect failed: {e}"); ok = False
    rt = time.time() - t1
    bal1 = _qb_balance()
    delta = (bal0 - bal1) if (bal0 is not None and bal1 is not None) else None
    per_shot = (delta / shots) if delta else None
    per_circuit = sub + rt
    log(f"  round-trip: submit {sub:.1f}s + queue/run {rt:.1f}s = {per_circuit:.1f}s for 1 circuit")
    log(f"  credits used: {delta if delta is not None else '(balance not auto-readable)'}"
        + (f"  ({per_shot:.4f}/shot)" if per_shot else ""))
    return dict(ok=ok, submit=sub, run=rt, per_circuit=per_circuit,
                credit_delta=delta, per_shot=per_shot)


def write_qbraid_report(path, a, cells, budgets, ping, cal):
    spc_cal = cal["per_circuit"] if (cal and cal.get("per_circuit")) else None
    L = []; P = L.append
    P("=" * 92)
    P("DISCOVERY REPORT  --  qBraid FREE QIR simulator budget (dry run unless --calibrate)")
    P(f"run at : {time.strftime('%Y-%m-%d %H:%M:%S')}    device: {DEVICE}  (qbraid:qbraid:sim:qir-sv)")
    P("=" * 92); P("")
    P("The QIR simulator is FREE (0 credits). The real constraints are WALL-TIME, the")
    P(f"{QB_CEILING}-qubit ceiling, {QB_MAX_SHOTS} shots/job, max {QB_MAX_BATCH} circuits/call, and")
    P(f"{QB_RATE_PER_MIN} requests/min. It returns sampled counts only (no exact expvals), so")
    P("features carry shot noise ~1/sqrt(shots). This budget builds circuits LOCALLY and")
    P("submits nothing. Per-circuit wall-times are qBraid's estimates"
      + (f" (calibrated: {spc_cal:.1f}s/circuit)." if spc_cal else ", refine with --calibrate."))
    P("")
    tot_circ = sum(b["circuits"] for b in budgets)
    tot_batch = sum(b["batches"] for b in budgets)
    tot_wall = sum(b["est_wall"] for b in budgets)
    over = [f"d{b['d']}/Q{b['Q']} ({b['N']}q)" for b in budgets if b["over_ceiling"]]
    chunk = [f"d{b['d']}/Q{b['Q']} ({b['circuits']} circ)" for b in budgets if b["circuits"] > QB_MAX_BATCH]
    P("-" * 92); P("0. BOTTOM LINE"); P("-" * 92)
    P(f"  - Cells: {len(budgets)}   circuits: {tot_circ}   batches(of {QB_MAX_BATCH}): {tot_batch}   "
      f"est wall: {hms(tot_wall)}   COST: FREE")
    if over:
        P(f"  - OVER the {QB_CEILING}-qubit ceiling (cannot run on QIR sim): {', '.join(over)}")
    else:
        P(f"  - All cells within the {QB_CEILING}-qubit ceiling.")
    if chunk:
        P(f"  - >{QB_MAX_BATCH} circuits/cell -> MUST chunk device.run into 10s: {', '.join(chunk)}")
        P(f"    (your d1_qudit.run_device currently submits all at once -- needs chunking)")
    P(f"  - Shot-noise floor on <Z> at {budgets[0]['shots']} shots: ~{budgets[0]['noise']:.3f} "
      f"(this is the feature-accuracy limit; cannot beat it remotely)")
    if ping is not None:
        P(f"  - Connectivity: {'reachable' if ping.get('ok') else 'NOT reachable -- ' + ping.get('error','')}")
        if ping.get("balance") is not None:
            P(f"  - Credit balance: {ping['balance']:.0f} (${ping['balance']/100:.2f}) -- unaffected by QIR sim")
    P("")
    P("-" * 92); P("1. PER-CELL BUDGET  (W=%d, reps=%d, shots=%d, L=%d, S=%d)"
                   % (a.W, a.reps, min(a.shots, QB_MAX_SHOTS), a.L, a.S)); P("-" * 92)
    P(f"  {'d':>3} {'Q':>3} {'qubits':>7} {'circuits':>9} {'batches':>8} {'depth':>6} {'2q':>5} "
      f"{'shotnoise':>10} {'est wall':>10} {'ceiling':>8}")
    for b in budgets:
        ceil = "OVER" if b["over_ceiling"] else "ok"
        P(f"  {b['d']:>3} {b['Q']:>3} {b['N']:>7} {b['circuits']:>9} {b['batches']:>8} "
          f"{b['max_depth']:>6} {b['max_cx']:>5} {b['noise']:>10.3f} {hms(b['est_wall']):>10} {ceil:>8}")
    P("  meaning: qubits=log2(d)xQ (ceiling 30). batches=ceil(circuits/10), run")
    P("           sequentially; within a batch up to 10 circuits run parallel cloud-side.")
    P("           est wall grows steeply past ~24q (sparse statevector loses sparsity).")
    P("")
    if ping is not None and ping.get("ok"):
        P("-" * 92); P("2. CONNECTIVITY / DEVICE"); P("-" * 92)
        for k in ("num_qubits", "status", "profile", "metadata", "balance"):
            if k in ping and ping[k] is not None: P(f"  {k}: {ping[k]}")
        P("")
    if cal is not None:
        P("-" * 92); P("3. LIVE CALIBRATION (1 tiny job -- confirms free + real latency)"); P("-" * 92)
        P(f"  submit {cal['submit']:.1f}s + run {cal['run']:.1f}s = {cal['per_circuit']:.1f}s / circuit")
        P(f"  credit delta: {cal['credit_delta'] if cal.get('credit_delta') is not None else '(read failed)'} "
          f"(expected 0 -- QIR sim is free)")
        P("  -> per-circuit time above replaces qBraid's estimate in the budget.")
        P("")
    P("NEXT: cells over 30q can't run on the QIR sim (laptop+select-once is the path");
    P("      there). For cells that fit, the device run needs run_device chunked into")
    P("      10-circuit batches; then it's free, just wall-time-bound. We'll wire that next.")
    Path(path).write_text("\n".join(L), encoding="utf-8")
    return "\n".join(L)


def run_qbraid_discovery(a):
    cells = _parse_qcells(a.qcells)
    t0 = time.time()
    mode = "CALIBRATE" if a.calibrate else ("PING" if a.ping else "DRY-RUN")
    log(f"DISCOVERY [qBraid FREE QIR sim]  cells={a.qcells}  W={a.W} reps={a.reps} "
        f"shots={min(a.shots, QB_MAX_SHOTS)}  mode={mode}")
    log("  the QIR sim is FREE; dry-run budget submits NOTHING; --ping/--calibrate are opt-in")
    log("")
    ping = qb_ping(a) if (a.ping or a.calibrate) else None
    cal = qb_calibrate(a) if a.calibrate else None
    spc = a.sec_per_circuit or (cal["per_circuit"] if (cal and cal.get("per_circuit")) else None)
    log("PROBE Q2  per-cell WALL-TIME budget (DRY RUN -- circuits built locally, 0 credits)")
    budgets = []
    for i, (d, Q) in enumerate(cells):
        log(f"  [{i+1}/{len(cells)}] building d={d} Q={Q} circuits ...")
        b = qb_cell_budget(d, Q, a, sec_per_circuit=spc); budgets.append(b)
        flags = (("  OVER 30q CEILING" if b["over_ceiling"] else "")
                 + (f"  >10 circ -> {b['batches']} batches" if b["circuits"] > QB_MAX_BATCH else ""))
        log(f"        {b['N']} qubits, {b['circuits']} circuits, depth {b['max_depth']} "
            f"(2q {b['max_cx']}), est wall {hms(b['est_wall'])}{flags}")
    out = Path(__file__).resolve().parent / "discovery_qbraid_xai.txt"
    log(""); log(f"writing report -> {out}")
    report = write_qbraid_report(out, a, cells, budgets, ping, cal)
    log(""); log(f"DONE in {hms(time.time()-t0)}.  Full report in discovery_qbraid_xai.txt"); log("")
    print("\n".join(report.split("\n")[:200]))


# --------------------------------------------------------------- main ----------
def main():
    ap = argparse.ArgumentParser(description="d1 discovery: --local (CPU engine) or "
                                             "--qbraidapi (device budget, DEFAULT)")
    ap.add_argument("--local", action="store_true", help="measure the local numpy engine")
    ap.add_argument("--qbraidapi", action="store_true", help="qBraid device budget (DEFAULT)")
    # shared / local
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--qmax", type=int, default=6, help="[local] cost-curve Q=3..qmax")
    ap.add_argument("--widths", default="1,2,4,8", help="[local] contention widths")
    ap.add_argument("--seeds", type=int, default=8, help="[local] seeds for ETA projection")
    ap.add_argument("--campaign-qmax", type=int, default=7, help="[local] ETA projects Q=3..this")
    # qBraid
    ap.add_argument("--qcells", default="4:6,2:12", help="[qbraid] cells d:Q,d:Q to budget")
    ap.add_argument("--ping", action="store_true", help="[qbraid] check connectivity/metadata (no job)")
    ap.add_argument("--calibrate", action="store_true", help="[qbraid] submit ONE tiny job to measure rate (spends credits)")
    ap.add_argument("--credit-per-shot", type=float, default=0.0, dest="credit_per_shot",
                    help="[qbraid] credits per shot for the dry-run estimate (0=unknown)")
    ap.add_argument("--sec-per-circuit", type=float, default=0.0, dest="sec_per_circuit",
                    help="[qbraid] seconds per circuit for the time estimate (0=unknown)")
    ap.add_argument("--cal-shots", type=int, default=100, dest="cal_shots")
    # device circuit params (match d1_qudit defaults)
    ap.add_argument("--g", type=float, default=4.0); ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--n_in", type=int, default=1); ap.add_argument("--S", type=int, default=2)
    ap.add_argument("--L", type=int, default=6); ap.add_argument("--W", type=int, default=2)
    ap.add_argument("--shots", type=int, default=2000); ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    # normalise rate defaults (0 -> None so the report says "unknown")
    a.credit_per_shot = a.credit_per_shot or None
    a.sec_per_circuit = a.sec_per_circuit or None
    if a.local:
        run_local_discovery(a)
    else:
        run_qbraid_discovery(a)               # qBraid is the DEFAULT


if __name__ == "__main__":
    main()
