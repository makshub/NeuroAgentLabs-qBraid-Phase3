#!/usr/bin/env python3
"""
d1_qudit.py  --  DESIGN 1 (spin-s qudit reservoir), single self-contained file
===============================================================================
Two execution backends, one cell specification:

  --local        run the reservoir LOCALLY (exact numpy trajectory engine) and
                 report Design-1 capacity metrics. With no cell given, runs the
                 full iso-D capacity LADDER (the Design-1 science). With --d/--Q,
                 reports capacity for that one cell.
  --qbraidapi    run the cell on the qBraid QIR device (DEFAULT) as a real
                 circuit (each d-level qudit = log2(d) qubits) and check that the
                 device features match the engine. Circuits are transpiled to
                 basis gates (u, cx) before submit, so qBraid's QASM3 exporter
                 accepts them (fixes the "non-unitary subroutine / Diagonal" error).

Model (all reduce to Pauli at d=2, so the d=2 cell == our qubit Ising reservoir):
  coupling  spin Sz_i Sz_j   (diagonal, fast)        == Z_i Z_j
  encoding  spin Sy : exp(-i (x pi/2) Sy)            == Ry(x pi)
  mixing    clock shift (X+X^dag)/2                   == X
  Sz normalized to [-1,1] for every d.

Examples:
  python d1_qudit.py --local                         # capacity ladder (full science)
  python d1_qudit.py --local --probe                 # fast ladder
  python d1_qudit.py --local --d 4 --Q 6             # one cell, local capacity
  python d1_qudit.py --qbraidapi --d 4 --Q 6         # one cell on qBraid (default)
  python d1_qudit.py --d 4 --Q 6                      # same (qBraid is default)
  python d1_qudit.py --qbraidapi --resume --d 4 --Q 6  # collect after a disconnect
"""
from __future__ import annotations
import os, sys, json, time, argparse
import multiprocessing as mp
# Spawned parallel workers re-import this module; pin their BLAS/OpenMP threads to 1
# so W workers use W cores cleanly instead of W x (BLAS threads) oversubscribing.
# The parent (serial paths) is unaffected -- it keeps full BLAS threading.
if os.environ.get("D1_BLAS1") == "1":
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[_v] = "1"
import builtins as _bi
from pathlib import Path
import numpy as np
from scipy.linalg import expm
from scipy.stats import t as _student_t


def print(*args, **kwargs):                                  # timestamp every echo (standard)
    _bi.print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]", *args, **kwargs)


# optional XAI companion writer (no-op if not on path)
try:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "config"))
    from xai_report import write_xai
except Exception:
    write_xai = None

DEVICE = "qbraid:qbraid:sim:qir-sv"
IDS_FILE = "d1_qudit_jobids.json"
ESP_OK = 0.10

# ---------------------------------------------------------------------------
# SEED METHODOLOGY  (--seeds N  ->  seeds SEED_BASE, SEED_BASE+1, ..., +N-1)
# ---------------------------------------------------------------------------
# We use a FIXED, CONTIGUOUS block of seeds declared in advance, anchored at the
# conventional seed 42, rather than seeds drawn at random. Rationale:
#   * Multiple seeds turn a single point estimate into a distribution: measured
#     capacity reflects random weight/drive draws as well as the reservoir, so we
#     report mean, std and a 95% CI (Student's t) over the seed set. N is the
#     sample size of the comparison.
#   * A fixed, declared, contiguous range eliminates seed-selection bias
#     ("seed-fishing"): "the next N integers from 42" makes it impossible to have
#     silently run extra seeds and hidden the failures, and lets any reader
#     reproduce the exact runs. This is the zero-bias standard reviewers look for.
#   * 42 is the established ML reproducibility convention (Adams 1979). Contiguous
#     integers (42,43,44,...) visibly leave no room for cherry-picking.
#   * Recommended counts: 8 seeds (42-49, ~2.82x SEM reduction) for main campaigns;
#     16 seeds (42-57, ~4.0x) for high-variance benchmarks. SEM = std / sqrt(N).
# Refs: Bouthillier et al. 2021; Picard 2021 (arXiv:2109.08203); Dietterich 1998;
#       Demsar 2006 (JMLR); Maksimovic & Maksymov 2025b; Adams 1979.
# Within each cell the master seed is expanded into four INDEPENDENT sub-streams
# via numpy SeedSequence.spawn (validation drive, selection trajectories, test
# drive, test trajectories) -- no hand-picked offset seeds.
SEED_BASE = 42

# ============================ spin-s qudit operators ==========================
def level_diag(d):
    s = (d - 1) / 2.0
    return ((s - np.arange(d)) / s).astype(float)            # descending +1..-1


def _spin(d):
    s = (d - 1) / 2.0; m = s - np.arange(d)
    Sp = np.zeros((d, d), complex); Sm = np.zeros((d, d), complex)
    for j in range(d):
        mj = m[j]
        if j - 1 >= 0: Sp[j - 1, j] = np.sqrt(s * (s + 1) - mj * (mj + 1))
        if j + 1 < d:  Sm[j + 1, j] = np.sqrt(s * (s + 1) - mj * (mj - 1))
    return Sp, Sm, s


def Sy(d):
    Sp, Sm, s = _spin(d); return (Sp - Sm) / (2.0j * s)


def mixer(d):
    X = np.zeros((d, d), complex)
    for j in range(d): X[(j + 1) % d, j] = 1.0
    return (X + X.conj().T) / 2.0                             # clock shift; == X at d=2


def encode_gate(d, x):
    return expm(-1j * (x * np.pi / 2.0) * Sy(d))              # == Ry(x pi) at d=2


def transverse_gate(d, h, dt):
    return expm(-1j * h * dt * mixer(d))                      # == exp(-i h dt X) at d=2


# ============================ local trajectory engine =========================
def coupling_pairs(Q, coupling="all"):
    if coupling in ("all", "full", None):
        return [(i, j) for i in range(Q) for j in range(i + 1, Q)]
    if coupling in ("chain", "line", "nn"):
        return [(i, i + 1) for i in range(Q - 1)]
    if coupling == "ring":
        return [(i, (i + 1) % Q) for i in range(Q)] if Q > 2 else [(i, i + 1) for i in range(Q - 1)]
    raise ValueError(coupling)


class QP:
    def __init__(self, n_input, n_memory, d, J=1.0, h=1.0, tau=0.3, trotter_steps=2,
                 washout=40, K=200, coupling="all", seed=0, workers=1, rich=False):
        self.n_input, self.n_memory, self.d = n_input, n_memory, d
        self.J, self.h, self.tau = J, h, tau
        self.trotter_steps, self.washout, self.K = trotter_steps, washout, K
        self.coupling, self.seed = coupling, seed
        self.workers, self.rich = workers, rich
    @property
    def Q(self): return self.n_input + self.n_memory


def _apply_1q_batch(psi, q, G, Q, d):
    # Apply gate G to qudit q across the batch of K states. Formulated as a batched
    # BLAS matmul (G @ v over the d-axis), which is ~1.2x faster than the equivalent
    # einsum and routes to optimized GEMM. Bit-identical to the einsum form.
    K = psi.shape[0]; pre = d ** q; post = d ** (Q - 1 - q)
    return np.matmul(G, psi.reshape(K * pre, d, post)).reshape(K, -1)


def _grid_eval(args):
    """Evaluate ONE (g, tau) operating point fully (ESP + MC) in a worker process.
    Coarse-grained: one substantial task per call -> amortises the Windows spawn cost.
    Trajectory randomness comes from qpk['seed'] so different cell seeds differ here too."""
    qpk, g, tau, K, sel, esp_len, kmax = args
    eng = QuditReservoir(QP(**{**qpk, "h": g, "tau": tau, "K": K, "workers": 1}))
    esp = eng.esp_maxdiff(drive_len=esp_len, Kesp=max(60, K // 2))
    mc = _mc(eng, sel, kmax)[0] if esp < ESP_OK else float("nan")
    return (g, tau, float(esp), float(mc))


def _drive_sum(args):
    """Run trajectory columns [k_start : k_start+K_chunk] of one drive (out of K_total
    total, all sharing one global RNG so the split is reproducible). Return feature SUMS."""
    qpk, seq, k_start, K_chunk, K_total, seed = args
    eng = QuditReservoir(QP(**qpk))
    return eng._run_avg_core(np.asarray(seq, float), K_chunk, "zero", "feat",
                             seed, k_start, K_total)


class QuditReservoir:
    def __init__(self, p):
        self.p = p; d, Q = p.d, p.Q
        self.Q, self.d, self.ni, self.nm = Q, d, p.n_input, p.n_memory
        self.D = d ** Q
        Ztval = np.empty((Q, self.D))
        diag = level_diag(d)
        for q in range(Q):
            blk, reps = d ** (Q - 1 - q), d ** q
            Ztval[q] = np.tile(np.repeat(diag, blk), reps)
        self.Ztval = Ztval
        steps = max(1, p.trotter_steps); self.steps = steps; dt = p.tau / steps
        zz = np.zeros(self.D)
        for i, j in coupling_pairs(Q, p.coupling):
            zz += Ztval[i] * Ztval[j]
        self.zz_phase = np.exp(-1j * p.J * dt * zz)
        self.Tg = transverse_gate(d, p.h, dt)
        rows, self.kmoms = [], []
        self.fpairs = [(i, j) for i in range(Q) for j in range(i + 1, Q)]
        for q in range(Q):
            for k in range(1, d):
                rows.append(Ztval[q] ** k); self.kmoms.append((q, k))
        self.n_diag = len(rows)
        self.rich = getattr(p, "rich", False)
        for i, j in self.fpairs:
            if self.rich:
                for a in range(1, d):
                    for b in range(1, d):
                        rows.append((Ztval[i] ** a) * (Ztval[j] ** b))
            else:
                rows.append(Ztval[i] * Ztval[j])
        self.FV = np.stack(rows) if rows else np.zeros((0, self.D))
        self.F = self.FV.shape[0]
        self.first_moment_idx = [r for r, (q, k) in enumerate(self.kmoms) if k == 1]
        self.workers = getattr(p, "workers", 1)
        self._qpk = dict(n_input=p.n_input, n_memory=p.n_memory, d=d, J=p.J, h=p.h,
                         tau=p.tau, trotter_steps=p.trotter_steps, washout=p.washout,
                         K=p.K, coupling=p.coupling, seed=p.seed, workers=1, rich=self.rich)

    def _run_avg_core(self, seq, K, init, measure, seed, k_start=0, k_total=None):
        # Randomness (the measure-and-reset outcome) is drawn from ONE global array
        # of shape (T, k_total) seeded by `seed`; this chunk uses columns
        # [k_start : k_start+K]. Because every trajectory's draws are fixed by its
        # GLOBAL column index, splitting K across workers and re-aggregating gives
        # the SAME result as a single serial run -- workers change speed, not numbers.
        d, Q, ni, nm, D = self.d, self.Q, self.ni, self.nm, self.D
        Din, Dmem = d ** ni, d ** nm
        T = len(seq); k_total = k_total or K
        Rk = np.random.default_rng(seed).random((T, k_total))[:, k_start:k_start + K]
        psi = np.zeros((K, D), complex); psi[:, (D - 1) if init == "top" else 0] = 1.0
        FVsel = self.FV if measure == "feat" else self.FV[self.first_moment_idx]
        out = np.empty((T, FVsel.shape[0])); ar = np.arange(K)
        for t in range(T):
            P = psi.reshape(K, Din, Dmem)
            pin = (np.abs(P) ** 2).sum(axis=2); pin = pin / pin.sum(axis=1, keepdims=True)
            c = np.cumsum(pin, axis=1); o = (Rk[t][:, None] < c).argmax(axis=1)
            mem = P[ar, o] / np.sqrt(pin[ar, o])[:, None]
            psi = np.zeros((K, D), complex); psi.reshape(K, Din, Dmem)[:, 0] = mem
            if np.ndim(seq) == 1:
                G = encode_gate(d, float(seq[t]))
                for q in range(ni): psi = _apply_1q_batch(psi, q, G, Q, d)
            else:
                for q in range(ni):
                    psi = _apply_1q_batch(psi, q, encode_gate(d, float(seq[t, q])), Q, d)
            for _ in range(self.steps):
                psi = psi * self.zz_phase[None, :]
                for q in range(Q): psi = _apply_1q_batch(psi, q, self.Tg, Q, d)
            out[t] = (np.abs(psi) ** 2 @ FVsel.T).sum(axis=0)   # SUM over K (mean done by caller)
        return out

    def _run_avg(self, seq, K, init="zero", measure="feat"):
        # serial; trajectory/grid parallelism is orchestrated one level up (measure_cell)
        return self._run_avg_core(seq, K, init, measure, self.p.seed, 0, K) / K

    def run(self, sequence, init="zero", apply_washout=True):
        seq = np.asarray(sequence, float)
        f = self._run_avg(seq, self.p.K, init=init, measure="feat")
        return f[self.p.washout:] if apply_washout else f

    def esp_maxdiff(self, drive_len=140, Kesp=None, seed=123):
        K = Kesp or self.p.K
        seq = np.random.default_rng(seed).uniform(0, 1, size=drive_len)
        a = self._run_avg(seq, K, "zero", "esp"); b = self._run_avg(seq, K, "top", "esp")
        w = self.p.washout
        return float(np.abs(a[w:] - b[w:]).max())


# ============================ capacity metrics ================================
def _r2_delayed(X, tgt, k, split=0.6):
    Xk, yk = X[k:], tgt[: len(X) - k]
    if len(yk) < 30: return 0.0
    n = int(len(Xk) * split)
    b, *_ = np.linalg.lstsq(np.column_stack([np.ones(n), Xk[:n]]), yk[:n], rcond=None)
    pred = np.column_stack([np.ones(len(Xk) - n), Xk[n:]]) @ b
    ss = np.sum((yk[n:] - yk[n:].mean()) ** 2)
    return 0.0 if ss < 1e-12 else max(0.0, 1 - np.sum((yk[n:] - pred) ** 2) / ss)


def mc_profile(X, u, kmax=20):
    return np.array([_r2_delayed(X, u, k) for k in range(1, kmax + 1)])


def c2_capacity(X, u):
    v = 2 * u - 1; P2 = (3 * v ** 2 - 1) / 2.0
    sq = [_r2_delayed(X, P2, k) for k in range(0, 6)]
    def prod(k1, k2):
        pr = v.copy(); pr[k2:] = v[k2:] * v[:-k2]; return _r2_delayed(X, pr, k1)
    return float(np.clip(sq, 0, None).sum() + np.clip([prod(1, 2), prod(1, 3), prod(2, 3)], 0, None).sum())


def eff_rank(X, rel=1e-3):
    Xc = X - X.mean(0, keepdims=True)
    sv = np.linalg.svd(Xc, compute_uv=False)
    return int((sv > rel * sv[0]).sum()) if sv.size and sv[0] > 0 else 0


# ============================ LOCAL: capacity sweep ===========================
def iso_d_ladder(D):
    cells, d = [], 2
    while d <= D:
        Q = round(np.log(D) / np.log(d))
        if d ** Q == D and Q >= 2: cells.append((d, Q))
        d *= 2
    return cells


def _mc(eng, drive, kmax):
    f = eng.run(drive, "zero", True); u = drive[eng.p.washout:]
    return float(mc_profile(f, u, kmax=kmax).sum()), f, u


def _feature_count(d, Q, rich):
    n_diag = Q * (d - 1); pairs = Q * (Q - 1) // 2
    return n_diag + pairs * ((d - 1) ** 2 if rich else 1)


def select_point(d, Q, grid_g, grid_tau, K, sel_len, esp_len, kmax, seed=0,
                 traj_seed=1, rich=False, pool=None, verbose=False):
    """Pick the operating point by max MC among ESP-valid grid points. The grid
    points are independent -> evaluated in parallel when a pool is provided
    (one coarse task per point, which amortises the spawn cost on Windows).
    `seed` seeds the validation drive; `traj_seed` seeds the measurement trajectories.
    verbose=True prints each grid point as it finishes, with a wave-aware ETA."""
    rng = np.random.default_rng(seed); sel = rng.uniform(0, 1, sel_len)
    qpk = dict(n_input=1, n_memory=Q - 1, d=d, washout=40, rich=rich, seed=traj_seed)
    tasks = [(qpk, g, tau, K, sel, esp_len, kmax) for g in grid_g for tau in grid_tau]
    n = len(tasks)
    if verbose:
        print(f"    STEP A  finding the reservoir's operating point  (2 knobs: g = field")
        print(f"            strength, tau = evolve-time per input).  Testing {n} settings;")
        print(f"            keeping the one with the most memory that stays stable (ESP<{ESP_OK}).")

    def _show(i, r, t0, weff):
        g, tau, esp, mc = r
        stable = "yes" if esp < ESP_OK else "NO "
        mems = f"memory {mc:4.2f}" if not np.isnan(mc) else "memory  -  "
        el = time.time() - t0
        done_waves = i // weff
        wave_done = (i % weff == 0) or (i == n)
        if not wave_done:
            tail = f"wave of {weff} in progress"
        elif done_waves >= 1:
            tot_waves = -(-n // weff)
            tail = f"~{(tot_waves - done_waves) * (el / done_waves):.0f}s left"
        else:
            tail = "estimating..."
        print(f"      grid {i}/{n}  g={g:<3} tau={tau:<4} -> {mems}  stable {stable}  ({tail})")

    t0 = time.time(); results = []
    if pool is not None:
        weff = max(1, min(getattr(pool, "_processes", 1), n))
        for i, r in enumerate(pool.imap_unordered(_grid_eval, tasks), 1):
            results.append(r)
            if verbose: _show(i, r, t0, weff)
    else:
        for i, t in enumerate(tasks, 1):
            r = _grid_eval(t); results.append(r)
            if verbose: _show(i, r, t0, 1)

    best_esp = min((esp, (g, tau)) for (g, tau, esp, mc) in results)
    valid = [(mc, g, tau, esp) for (g, tau, esp, mc) in results
             if esp < ESP_OK and not np.isnan(mc)]
    if not valid:
        return {"feasible": False, "best_esp": best_esp[0], "best_esp_pt": best_esp[1]}
    mc, g, tau, esp = max(valid)
    return {"feasible": True, "g": g, "tau": tau, "esp": esp}


def _run_drive(qpk, drive, K, washout, pool, W):
    """Run the full drive at K trajectories, returning the washout-trimmed feature
    trajectory. Parallel over K-column chunks when a pool is given; all chunks share
    one global RNG (same seed, different column slices) so the aggregate is
    BIT-IDENTICAL to the serial run regardless of W."""
    if pool is None or K < 2 * W:
        eng = QuditReservoir(QP(**{**qpk, "K": K}))
        return eng.run(drive, "zero", True)
    base, rem = divmod(K, W); chunks = [base + (1 if w < rem else 0) for w in range(W)]
    seed0 = qpk.get("seed", 7); off = 0; args = []
    seqd = np.asarray(drive, float)
    for kc in chunks:
        if kc > 0:
            args.append((qpk, seqd, off, kc, K, seed0)); off += kc
    sums = pool.map(_drive_sum, args)
    return (np.sum(sums, axis=0) / K)[washout:]


def _cell(d, Q, cfg, seed, pool, W):
    """Measure one cell for ONE seed. All sub-randomness (validation drive, grid
    trajectories, final drive, final trajectories) is derived from `seed`, so
    different seeds are independent realisations of the same experiment."""
    t0 = time.time(); R = cfg.get("rich", False)
    # Expand the master seed into 4 independent sub-streams (no magic offsets):
    #   val  -> validation drive used to pick (g, tau)
    #   grid -> measurement trajectories during selection
    #   drv  -> held-out test drive
    #   traj -> measurement trajectories at test
    val_ss, grid_ss, drv_ss, traj_ss = np.random.SeedSequence(seed).spawn(4)
    sel = select_point(d, Q, cfg["grid_g"], cfg["grid_tau"], cfg["K"], cfg["sel_len"],
                       cfg["esp_len"], cfg["kmax"], seed=val_ss, traj_seed=grid_ss,
                       rich=R, pool=pool)
    D = d ** Q; row = {"d": d, "Q": Q, "D": D, "seed": seed}
    if not sel["feasible"]:
        bp = sel["best_esp_pt"] or ("-", "-")
        row.update({"feasible": False, "esp": sel["best_esp"], "g": bp[0], "tau": bp[1],
                    "MC": 0.0, "C2": 0.0, "rank": 0, "F": 0, "cap_node": 0.0,
                    "cap_dim": 0.0, "secs": time.time() - t0})
        return row
    qpk = dict(n_input=1, n_memory=Q - 1, d=d, h=sel["g"], tau=sel["tau"], washout=40,
               K=cfg["K_final"], seed=traj_ss, rich=R)
    drive = np.random.default_rng(drv_ss).uniform(0, 1, cfg["final_len"])
    f = _run_drive(qpk, drive, cfg["K_final"], 40, pool, W); u = drive[40:]
    mc = float(mc_profile(f, u, kmax=cfg["kmax"]).sum())
    c2 = float(c2_capacity(f, u)); cap = mc + c2
    row.update({"feasible": True, "g": sel["g"], "tau": sel["tau"], "esp": sel["esp"],
                "MC": mc, "C2": c2, "rank": eff_rank(f), "F": _feature_count(d, Q, R),
                "cap_node": cap / Q, "cap_dim": cap / np.log2(D), "secs": time.time() - t0})
    return row


def _seed_worker(args):
    d, Q, cfg, seed = args
    return _cell(d, Q, cfg, seed, None, 1)          # serial inside the worker


def _infeasible_row(d, Q, sel, seed):
    """Build an ESP-infeasible row (same shape _cell returns when no point passes)."""
    bp = sel.get("best_esp_pt") or ("-", "-")
    return {"d": d, "Q": Q, "D": d ** Q, "seed": seed, "feasible": False,
            "esp": sel.get("best_esp", 1.0), "g": bp[0], "tau": bp[1], "MC": 0.0, "C2": 0.0,
            "rank": 0, "F": 0, "cap_node": 0.0, "cap_dim": 0.0, "secs": 0.0}


def _final_cell(d, Q, cfg, seed, g, tau, esp, pool, W):
    """Measure ONE seed's TEST metrics at a FIXED operating point (g, tau) -- i.e.
    the final-drive half of _cell, with NO grid search. Each seed still derives its
    own independent test drive + trajectories from `seed`, so the spread across
    seeds is the honest measurement error bar at the chosen architecture. This is
    bit-identical to _cell's final half when _cell happens to pick the same (g,tau)."""
    t0 = time.time(); R = cfg.get("rich", False)
    val_ss, grid_ss, drv_ss, traj_ss = np.random.SeedSequence(seed).spawn(4)
    D = d ** Q
    qpk = dict(n_input=1, n_memory=Q - 1, d=d, h=g, tau=tau, washout=40,
               K=cfg["K_final"], seed=traj_ss, rich=R)
    drive = np.random.default_rng(drv_ss).uniform(0, 1, cfg["final_len"])
    f = _run_drive(qpk, drive, cfg["K_final"], 40, pool, W); u = drive[40:]
    mc = float(mc_profile(f, u, kmax=cfg["kmax"]).sum())
    c2 = float(c2_capacity(f, u)); cap = mc + c2
    return {"d": d, "Q": Q, "D": D, "seed": seed, "feasible": True, "g": g, "tau": tau,
            "esp": esp, "MC": mc, "C2": c2, "rank": eff_rank(f), "F": _feature_count(d, Q, R),
            "cap_node": cap / Q, "cap_dim": cap / np.log2(D), "secs": time.time() - t0}


def _final_seed_worker(args):
    d, Q, cfg, seed, g, tau, esp = args
    return _final_cell(d, Q, cfg, seed, g, tau, esp, None, 1)   # serial inside the worker


def _seed_stats(vals):
    """mean, sample std, SEM, and 95% CI half-width (Student's t) over a seed set."""
    v = np.asarray(vals, float); n = len(v)
    mean = float(v.mean())
    if n < 2:
        return mean, 0.0, 0.0, 0.0
    std = float(v.std(ddof=1)); sem = std / np.sqrt(n)
    ci = float(_student_t.ppf(0.975, n - 1) * sem)
    return mean, std, sem, ci


def _aggregate_seeds(d, Q, rows, n_seeds):
    """Combine per-seed rows into one cell row with mean, std, SEM and 95% CI
    (Student's t) for each metric."""
    from collections import Counter
    feas = [r for r in rows if r["feasible"]]
    D = d ** Q
    agg = {"d": d, "Q": Q, "D": D, "n_seeds": n_seeds, "n_feasible": len(feas),
           "secs": sum(r["secs"] for r in rows)}
    keys = ["esp", "MC", "C2", "cap_node", "cap_dim"]
    if not feas:
        agg.update({"feasible": False, "g": "-", "tau": "-",
                    "esp": float(np.mean([r["esp"] for r in rows]))})
        for k in keys:
            agg[k] = 0.0
            for s in ("_std", "_sem", "_ci95"): agg[k + s] = 0.0
        agg["esp"] = float(np.mean([r["esp"] for r in rows])); agg["F"] = 0
        return agg
    agg["feasible"] = True
    for k in keys:
        mean, std, sem, ci = _seed_stats([r[k] for r in feas])
        agg[k] = mean; agg[k + "_std"] = std; agg[k + "_sem"] = sem; agg[k + "_ci95"] = ci
    agg["total"] = agg["MC"] + agg["C2"]
    (g, tau), _cnt = Counter((r["g"], r["tau"]) for r in feas).most_common(1)[0]
    agg["g"], agg["tau"] = g, tau
    agg["op_stable"] = (len({(r["g"], r["tau"]) for r in feas}) == 1)
    agg["F"] = feas[0]["F"]
    return agg


# ------------------------------------------------- checkpoint / resume --------
# Patterns from sister-project KT: a JSONL ledger of finished UNITS (one record
# per seed) + a prerun checkpoint of the selected operating point. Atomic writes
# (tmp -> os.replace) so "file present" == "complete". A signature of the result-
# affecting cfg lives INSIDE the files, so stale checkpoints (changed params) are
# IGNORED rather than silently reused. Loader returns {} on failure (degrade).
CKPT_DIR = "d1_checkpoints"
CKPT_VERSION = "1.0"
_SIGKEYS = ("grid_g", "grid_tau", "K", "K_final", "sel_len", "esp_len",
            "final_len", "kmax", "rich")


def _json_default(o):
    return o.item() if hasattr(o, "item") else str(o)


def _ckpt_sig(cfg):
    return json.dumps({k: cfg.get(k) for k in _SIGKEYS}, sort_keys=True, default=_json_default)


def _ckpt_paths(tag, d, Q):
    base = os.path.join(CKPT_DIR, f"{tag}_d{d}_Q{Q}")
    return base + "_op.json", base + "_seeds.jsonl"


def _atomic_write_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, default=_json_default)
    os.replace(tmp, path)                       # atomic: "exists" implies "complete"


def _load_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {}                               # missing/corrupt -> degrade, don't crash


def _append_ledger(path, rec):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=_json_default) + "\n")
        f.flush(); os.fsync(f.fileno())         # durable: a kill cannot lose a finished seed


def _load_ledger(path, sig):
    """Return {seed: row} for finished seeds whose signature matches the current run."""
    done = {}
    if not os.path.exists(path):
        return done
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("_sig") == sig:      # ignore records computed with other params
                    done[int(rec["seed"])] = rec
    except Exception:
        pass                                    # a half-written last line: keep what parsed
    return done


def _wipe(*paths):
    for p in paths:
        try:
            os.remove(p)
        except OSError:
            pass


# --- persistent capacity CURVE: one record per measured Q, so the table and the
#     verdict always read the FULL curve (across runs), not just the cells run
#     this invocation. This is what fixes the "MC peaks at Q=7" single-point bug. ---
_CURVE_KEYS = ("Q", "D", "qubits", "g", "tau", "feasible", "n_seeds", "n_feasible",
               "esp", "esp_std", "MC", "MC_std", "MC_ci95", "C2", "C2_std", "C2_ci95",
               "cap_node", "cap_node_std", "cap_dim", "secs")


def _curve_path(tag, d):
    return os.path.join(CKPT_DIR, f"{tag}_d{d}_curve.jsonl")


def _load_curve(tag, d):
    """Return {Q: record} for every Q ever measured for this (tag, d)."""
    out = {}
    path = _curve_path(tag, d)
    if not os.path.exists(path):
        return out
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    out[int(rec["Q"])] = rec
    except Exception:
        pass
    return out


def _save_curve_point(tag, d, row, sig, select_once):
    """Upsert one cell's aggregate into the persistent curve (atomic rewrite)."""
    cur = _load_curve(tag, d)
    rec = {k: row[k] for k in _CURVE_KEYS if k in row}
    rec["Q"] = int(row["Q"]); rec["_sig"] = sig
    rec["select_once"] = bool(select_once); rec["ts"] = time.time()
    cur[int(row["Q"])] = rec
    path = _curve_path(tag, d)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        for q in sorted(cur):
            f.write(json.dumps(cur[q], default=_json_default) + "\n")
    os.replace(tmp, path)


def measure_cell(d, Q, cfg, seeds=None):
    """Measure a cell. seeds=None or [s] -> single run (parallelised WITHIN the cell
    over grid points + trajectories). seeds=[s0,s1,...] -> multi-seed error bars.

    Multi-seed has two modes (cfg['select_once'], default True):
      * SELECT-ONCE (default): pick the operating point once on the first seed's
        validation data, then measure every seed's TEST metrics at that fixed point.
        ~ (R+N)/(N*(R+1)) the work of end-to-end (measured R~2.4 -> ~2.4x faster),
        and cleaner: validation selects, test reports error bars (standard practice).
      * END-TO-END (--reselect-per-seed): every seed re-runs the whole grid search.
    """
    W = cfg.get("workers", 1)
    seeds = seeds or [0]
    if len(seeds) == 1:
        s = seeds[0]
        if W > 1:
            os.environ["D1_BLAS1"] = "1"
            pool = mp.get_context("spawn").Pool(W)
            try:
                return _cell(d, Q, cfg, s, pool, W)
            finally:
                pool.close(); pool.join()
        return _cell(d, Q, cfg, s, None, 1)

    cfg_s = {**cfg, "workers": 1}
    if cfg.get("select_once", True):
        tag = cfg.get("ckpt_tag", "d1"); force = cfg.get("force", False)
        sig = _ckpt_sig(cfg); op_path, led_path = _ckpt_paths(tag, d, Q)
        if force:
            _wipe(op_path, led_path)
        R = cfg.get("rich", False); s0 = seeds[0]
        n_grid = len(cfg["grid_g"]) * len(cfg["grid_tau"])

        # ---- prerun checkpoint: the selected operating point ----
        op = {} if force else _load_json(op_path)
        op_valid = bool(op.get("done")) and op.get("_sig") == sig
        if op_valid and not op.get("feasible", True):
            print(f"    [resume] cell d={d} Q={Q} cached INFEASIBLE; skipping")
            rows = [_infeasible_row(d, Q, {"best_esp": op.get("esp", 1.0),
                    "best_esp_pt": (op.get("g", "-"), op.get("tau", "-"))}, s) for s in seeds]
            return _aggregate_seeds(d, Q, rows, len(seeds))

        # ---- ledger: which seeds are already finished ----
        done = {} if force else _load_ledger(led_path, sig)
        rows = [done[s] for s in seeds if s in done]
        todo = [s for s in seeds if s not in done]
        need_selection = not op_valid

        pool = None
        if W > 1 and (need_selection or todo):
            os.environ["D1_BLAS1"] = "1"
            pool = mp.get_context("spawn").Pool(min(W, max(len(seeds), n_grid)))
        try:
            # operating point: cached or freshly selected (then checkpointed)
            if op_valid:
                g, tau, esp = op["g"], op["tau"], op["esp"]
                if todo:
                    print(f"    [resume] cached operating point g={g} tau={tau} esp={esp:.3f}")
            else:
                val_ss, grid_ss, _drv, _traj = np.random.SeedSequence(s0).spawn(4)
                tsel = time.time()
                sel = select_point(d, Q, cfg["grid_g"], cfg["grid_tau"], cfg["K"], cfg["sel_len"],
                                   cfg["esp_len"], cfg["kmax"], seed=val_ss, traj_seed=grid_ss,
                                   rich=R, pool=pool, verbose=True)
                tsel = time.time() - tsel
                if not sel["feasible"]:
                    print(f"    -> no stable setting found (best ESP {sel['best_esp']:.3f} > {ESP_OK}); "
                          f"cell INFEASIBLE after {tsel:.0f}s")
                    _atomic_write_json(op_path, {"version": CKPT_VERSION, "_sig": sig, "done": True,
                        "feasible": False, "esp": sel["best_esp"], "d": d, "Q": Q, "tag": tag,
                        "ts": time.time()})
                    rows = [_infeasible_row(d, Q, sel, s) for s in seeds]
                    return _aggregate_seeds(d, Q, rows, len(seeds))
                g, tau, esp = sel["g"], sel["tau"], sel["esp"]
                _atomic_write_json(op_path, {"version": CKPT_VERSION, "_sig": sig, "done": True,
                    "feasible": True, "g": g, "tau": tau, "esp": esp, "d": d, "Q": Q, "tag": tag,
                    "ts": time.time()})
                print(f"    -> picked g={g} tau={tau} (most memory, stable; ESP={esp:.3f}) in {tsel:.0f}s")

            # finals: run only the missing seeds, ledger each as it completes
            if done and todo:
                print(f"    STEP B  measuring memory capacity at the chosen knobs, across seeds")
                print(f"            (each seed = one independent run, for error bars).")
                print(f"    [resume] {len(done)}/{len(seeds)} seeds already done; running {len(todo)}")
            elif done and not todo:
                print(f"    [resume] all {len(seeds)} seeds already done; nothing to run")
            elif todo:
                print(f"    STEP B  measuring memory capacity at the chosen knobs, across "
                      f"{len(todo)} seeds")
                print(f"            (each seed = one independent run, for error bars).")
            if todo:
                tasks = [(d, Q, cfg_s, s, g, tau, esp) for s in todo]
                t0 = time.time(); n_todo = len(todo)
                W_eff = min(W, n_todo) if pool is not None else 1
                if pool is not None:
                    for i, r in enumerate(pool.imap_unordered(_final_seed_worker, tasks), 1):
                        r["_sig"] = sig; _append_ledger(led_path, r); rows.append(r)
                        el = time.time() - t0
                        done_waves = i // W_eff                    # FULL waves completed
                        wave_done = (i % W_eff == 0) or (i == n_todo)
                        if not wave_done:
                            print(f"      seed {i}/{n_todo} done  ({el:.0f}s elapsed; "
                                  f"wave of {W_eff} in progress, ETA at wave end)")
                        elif done_waves >= 1:
                            tot_waves = -(-n_todo // W_eff)
                            eta = (tot_waves - done_waves) * (el / done_waves)
                            print(f"      seed {i}/{n_todo} done  ({el:.0f}s elapsed, ~{eta:.0f}s left)")
                        else:
                            print(f"      seed {i}/{n_todo} done  ({el:.0f}s elapsed, estimating...)")
                else:
                    for i, t in enumerate(tasks, 1):
                        r = _final_seed_worker(t); r["_sig"] = sig
                        _append_ledger(led_path, r); rows.append(r)
                        print(f"      seed {i}/{n_todo} done")
        finally:
            if pool is not None:
                pool.close(); pool.join()
        return _aggregate_seeds(d, Q, rows, len(seeds))

    # END-TO-END: every seed re-runs the full grid search (original behaviour)
    if W > 1:
        os.environ["D1_BLAS1"] = "1"
        ctx = mp.get_context("spawn")
        with ctx.Pool(min(W, len(seeds))) as pool:
            rows = pool.map(_seed_worker, [(d, Q, cfg_s, s) for s in seeds])
    else:
        rows = [_cell(d, Q, cfg, s, None, 1) for s in seeds]
    return _aggregate_seeds(d, Q, rows, len(seeds))


def fmt_table(rows):
    ms = any("MC_std" in r for r in rows)
    ns = next((r.get("n_seeds") for r in rows if r.get("n_seeds")), 1)
    if ms:
        def vc(r, k, p): return f"{r[k]:.{p}f}+/-{r.get(k + '_std', 0.0):.{p}f}"
        h = (f"{'d':>3} {'Q':>3} {'D':>6} {'g':>4} {'tau':>5} {'ESP':>12} {'MC':>12} "
             f"{'C2':>12} {'cap/node':>12} {'s':>6}")
        out = [f"[mean +/- std over {ns} seeds]", h, "-" * len(h)]
        for r in rows:
            if r["feasible"]:
                out.append(f"{r['d']:>3} {r['Q']:>3} {r['D']:>6} {r['g']:>4} {r['tau']:>5} "
                           f"{vc(r,'esp',3):>12} {vc(r,'MC',2):>12} {vc(r,'C2',2):>12} "
                           f"{vc(r,'cap_node',3):>12} {r['secs']:>6.0f}")
            else:
                nf, nss = r.get("n_feasible", 0), r.get("n_seeds", ns)
                out.append(f"{r['d']:>3} {r['Q']:>3} {r['D']:>6} {'-':>4} {'-':>5} "
                           f"{vc(r,'esp',3):>12} {'--':>12} {'--':>12} {'--':>12} {r['secs']:>6.0f}"
                           f"  ESP-infeasible ({nf}/{nss})")
        return "\n".join(out)
    h = (f"{'d':>3} {'Q':>3} {'D':>6} {'g':>4} {'tau':>5} {'ESP':>6} {'MC':>6} {'C2':>6} "
         f"{'rank':>5} {'F':>4} {'cap/node':>8} {'cap/dim':>8} {'s':>5}")
    out = [h, "-" * len(h)]
    for r in rows:
        if r["feasible"]:
            out.append(f"{r['d']:>3} {r['Q']:>3} {r['D']:>6} {r['g']:>4} {r['tau']:>5} "
                       f"{r['esp']:>6.3f} {r['MC']:>6.2f} {r['C2']:>6.2f} {r['rank']:>5} {r['F']:>4} "
                       f"{r['cap_node']:>8.3f} {r['cap_dim']:>8.3f} {r['secs']:>5.0f}")
        else:
            out.append(f"{r['d']:>3} {r['Q']:>3} {r['D']:>6} {str(r['g']):>4} {str(r['tau']):>5} "
                       f"{r['esp']:>6.3f} {'--':>6} {'--':>6} {'--':>5} {'--':>4} "
                       f"{'ESP infeasible':>17} {r['secs']:>5.0f}")
    return "\n".join(out)


def verdict(rows):
    feas = [r for r in rows if r["feasible"]]
    if not feas:
        return "no ESP-valid cell -- reservoir cannot hold fading memory here"
    wide = min(feas, key=lambda r: r["d"]); mc_thr = max(0.10, 0.5 * wide["MC"])
    keepers = [r for r in feas if r["MC"] >= mc_thr]
    sweet = max(keepers, key=lambda r: r["cap_node"]) if keepers else wide
    collapsed = sorted([r["d"] for r in feas if r["MC"] < mc_thr]); thr = collapsed[0] if collapsed else None
    gain = sweet["cap_node"] / max(1e-9, wide["cap_node"])
    if sweet["d"] > wide["d"] and gain >= 1.3:
        v = (f"GREEN: sweet spot d={sweet['d']} (Q={sweet['Q']} nodes) keeps memory MC={sweet['MC']:.2f} "
             f"at {gain:.1f}x the qubit baseline's capacity-per-node, {sweet['Q']} nodes vs {wide['Q']}.")
    elif sweet["d"] == wide["d"]:
        v = "AMBER: no deeper cell preserves memory; qubit (d=2) shape is best here"
    else:
        v = f"AMBER: deeper cells feasible but per-node gain modest ({gain:.1f}x)"
    if thr is not None:
        v += f" Collapse threshold at d>={thr} (ESP-valid but MC~0; large local space over-mixes)."
    return f"sweet spot d={sweet['d']} Q={sweet['Q']} cap/node={sweet['cap_node']:.3f} ({gain:.1f}x). {v}"


def fmt_scale_table(rows, d):
    m = int(round(np.log2(d)))
    feas = [r for r in rows if r["feasible"]]
    peakQ = max(feas, key=lambda r: r["MC"])["Q"] if feas else None
    bestQ = max(feas, key=lambda r: r["cap_node"])["Q"] if feas else None
    ms = any("MC_std" in r for r in rows)
    ns = next((r.get("n_seeds") for r in rows if r.get("n_seeds")), 1)
    title = f"d = {d} fixed   (each node = {m} qubit{'s' if d > 2 else ''})"
    if ms:
        title += f"   [mean +/- std over {ns} seeds]"

        def vc(r, k, p):  # "mean+/-std" cell
            return f"{r[k]:.{p}f}+/-{r.get(k + '_std', 0.0):.{p}f}"
        h = (f"{'Q':>3} {'D':>9} {'qb':>4} {'g':>4} {'tau':>5} {'ESP':>13} {'MC':>13} "
             f"{'C2':>13} {'total':>7} {'cap/node':>13} {'s':>6}  note")
        out = [title, h, "-" * len(h)]
        for r in rows:
            note = []
            if r["Q"] == peakQ: note.append("<- mem peak")
            if r["Q"] == bestQ: note.append("<- best c/node")
            if r.get("op_stable") is False: note.append("(op varied)")
            if r["feasible"]:
                tot = r["MC"] + r["C2"]
                out.append(f"{r['Q']:>3} {r['D']:>9} {r['qubits']:>4} {r['g']:>4} {r['tau']:>5} "
                           f"{vc(r,'esp',3):>13} {vc(r,'MC',2):>13} {vc(r,'C2',2):>13} "
                           f"{tot:>7.2f} {vc(r,'cap_node',3):>13} {r.get('secs',0):>6.0f}  {' '.join(note)}")
            else:
                nf, nss = r.get("n_feasible", 0), r.get("n_seeds", ns)
                out.append(f"{r['Q']:>3} {r['D']:>9} {r['qubits']:>4} {'-':>4} {'-':>5} "
                           f"{vc(r,'esp',3):>13} {'--':>13} {'--':>13} {'--':>7} {'--':>13} "
                           f"{r.get('secs',0):>6.0f}  ESP-infeasible ({nf}/{nss} seeds valid)")
        return "\n".join(out)
    # single-seed (compact)
    h = (f"{'Q':>3} {'D':>9} {'qubits':>6} {'g':>4} {'tau':>5} {'ESP':>6} {'MC':>6} {'C2':>6} "
         f"{'total':>6} {'cap/node':>8} {'cap/dim':>8} {'s':>5}  note")
    out = [title, h, "-" * len(h)]
    for r in rows:
        if r["feasible"]:
            tot = r["MC"] + r["C2"]
            note = []
            if r["Q"] == peakQ: note.append("<- memory peak")
            if r["Q"] == bestQ: note.append("<- best cap/node")
            out.append(f"{r['Q']:>3} {r['D']:>9} {r['qubits']:>6} {r['g']:>4} {r['tau']:>5} "
                       f"{r['esp']:>6.3f} {r['MC']:>6.2f} {r['C2']:>6.2f} {tot:>6.2f} "
                       f"{r['cap_node']:>8.3f} {r['cap_dim']:>8.3f} {r['secs']:>5.0f}  {' '.join(note)}")
        else:
            out.append(f"{r['Q']:>3} {r['D']:>9} {r['qubits']:>6} {str(r['g']):>4} {str(r['tau']):>5} "
                       f"{r['esp']:>6.3f} {'--':>6} {'--':>6} {'--':>6} {'--':>8} {'--':>8} "
                       f"{r['secs']:>5.0f}  ESP infeasible")
    return "\n".join(out)


def scale_verdict(rows, d):
    feas = [r for r in rows if r.get("feasible")]
    if not feas:
        return (f"d={d}: no ESP-valid cell across the swept Q range -- the reservoir cannot "
                f"hold fading memory at any tested size.")
    feas.sort(key=lambda r: r["Q"])

    def _ci(r, k):
        if r.get(k + "_ci95"):
            return f"+/-{r.get(k + '_std', 0):.2f} (95% CI +/-{r[k + '_ci95']:.2f})"
        return f"+/-{r.get(k + '_std', 0):.2f}" if r.get(k + "_std") else ""

    # single point: do NOT claim a peak or a trend
    if len(feas) == 1:
        r = feas[0]; tot = r["MC"] + r["C2"]
        return (f"d={d}, single point Q={r['Q']} (D={d ** r['Q']}, {r.get('qubits','?')} qubits): "
                f"MC={r['MC']:.2f}{_ci(r,'MC')}, C2={r['C2']:.2f}, total={tot:.2f}, "
                f"cap/node={r['cap_node']:.3f}, ESP={r['esp']:.3f}. "
                f"Only one Q measured -- run >=2 Q values to establish a scaling trend "
                f"(no peak/rise/fall can be inferred from a single point).")

    qs = [r["Q"] for r in feas]
    mc = [r["MC"] for r in feas]; cn = [r["cap_node"] for r in feas]
    tot = [r["MC"] + r["C2"] for r in feas]
    peak = max(feas, key=lambda r: r["MC"])             # where MC is highest
    bestcn = max(feas, key=lambda r: r["cap_node"])     # most node-efficient
    lo, hi = feas[0], feas[-1]

    parts = [f"d={d} node-scaling across Q={qs[0]}-{qs[-1]} ({len(feas)} points)."]

    # MC trend (honest: rising / falling / interior peak)
    if peak["Q"] == hi["Q"]:
        parts.append(f"MC rises with Q, highest so far at Q={hi['Q']} "
                     f"(MC={hi['MC']:.2f}{_ci(hi,'MC')}) -- may still be climbing.")
    elif peak["Q"] == lo["Q"]:
        parts.append(f"MC is highest at the smallest Q={lo['Q']} (MC={lo['MC']:.2f}{_ci(lo,'MC')}) "
                     f"and falls as Q grows.")
    else:
        parts.append(f"MC peaks in the interior at Q={peak['Q']} "
                     f"(MC={peak['MC']:.2f}{_ci(peak,'MC')}), lower on either side.")

    # cap/node trend (the efficiency headline)
    if cn[0] == max(cn):
        parts.append(f"cap/node DECLINES monotonically {cn[0]:.3f}->{cn[-1]:.3f}: the smallest "
                     f"reservoir (Q={lo['Q']}) is the most node-efficient; each added node adds less.")
    else:
        parts.append(f"cap/node is best at Q={bestcn['Q']} ({bestcn['cap_node']:.3f}).")

    # total-capacity saturation (MC+C2)
    tmax = max(tot); spread = (max(tot) - min(tot))
    if spread < 0.25 * tmax:
        parts.append(f"TOTAL capacity (MC+C2) saturates ~{min(tot):.2f}-{max(tot):.2f}: adding "
                     f"nodes barely raises total capacity (diminishing returns).")
    else:
        parts.append(f"total capacity (MC+C2) ranges {min(tot):.2f}-{max(tot):.2f}, peak at "
                     f"Q={max(feas, key=lambda r: r['MC']+r['C2'])['Q']}.")

    # ESP stability
    esps = [r["esp"] for r in feas]
    parts.append(f"ESP stays in [{min(esps):.3f},{max(esps):.3f}] (all < {ESP_OK}) -- no collapse; "
                 f"the reservoir stays in the fading-memory regime throughout.")

    # method-mixing caveat (end-to-end vs select-once) -- protects against apples/oranges
    methods = {r.get("select_once") for r in feas if "select_once" in r}
    if len(methods) > 1:
        parts.append("CAVEAT: this curve MIXES select-once and end-to-end measurements "
                     "(error bars not comparable) -- re-run the older points select-once for a "
                     "consistent curve before quoting.")
    return " ".join(parts)


def run_scale(a, d_fixed):
    try:
        q_list = sorted({int(x) for x in a.q.split(",") if x.strip()})
    except Exception:
        print("bad --q; use e.g. --q 3,4,5,6,7,8"); return
    q_list = [q for q in q_list if q >= 2]
    if not q_list:
        print("no valid Q in --q (need integers >= 2)"); return
    m = int(round(np.log2(d_fixed)))
    if a.local:
        cfg = (dict(grid_g=[4.0, 6.0], grid_tau=[0.60], K=80, K_final=160,
                    sel_len=110, esp_len=70, final_len=260, kmax=15) if a.probe else
               dict(grid_g=[2.0, 3.0, 4.0, 6.0], grid_tau=[0.40, 0.60], K=200, K_final=300,
                    sel_len=200, esp_len=120, final_len=520, kmax=25))
        cfg["workers"] = a.workers; cfg["rich"] = a.rich; cfg["select_once"] = not a.reselect_per_seed; cfg["force"] = a.force; cfg["ckpt_tag"] = a.ckpt_tag
        n_seeds = max(1, a.seeds); seeds = [SEED_BASE + i for i in range(n_seeds)]
        sd = (f"   seeds={seeds[0]}-{seeds[-1]} (N={n_seeds}, error bars)"
              if n_seeds > 1 else f"   seed={seeds[0]}")
        print(f"D1 LOCAL  d={d_fixed} NODE-SCALING   Q={q_list}   D=d^Q   "
              f"each node={m} qubit{'s' if d_fixed > 2 else ''}   mode={'probe' if a.probe else 'full'}{sd}")
        print(f"operating point = MAX MC among ESP-valid (ESP<{ESP_OK}); else infeasible\n")
        rows = []
        for Q in q_list:
            r = measure_cell(d_fixed, Q, cfg, seeds=seeds); r["qubits"] = Q * m; rows.append(r)
            _save_curve_point(a.ckpt_tag, d_fixed, r, _ckpt_sig(cfg), cfg["select_once"])
            if not r["feasible"]:
                tag = f"ESP infeasible (best {r['esp']:.3f})"
            elif len(seeds) > 1:
                tag = (f"ESP {r['esp']:.3f} MC {r['MC']:.2f}+/-{r['MC_std']:.2f} "
                       f"C2 {r['C2']:.2f}+/-{r['C2_std']:.2f} "
                       f"cap/node {r['cap_node']:.3f}+/-{r['cap_node_std']:.3f}")
            else:
                tag = (f"ESP {r['esp']:.3f} MC {r['MC']:.2f} C2 {r['C2']:.2f} "
                       f"cap/node {r['cap_node']:.3f}")
            print(f"  done d={d_fixed} Q={Q:>2} (D={d_fixed ** Q}, {r['qubits']} qubits): {tag}  ({r['secs']:.0f}s)")
        # read the FULL persisted curve (this run + every prior Q) so the table and
        # verdict reflect the whole scaling story, not just the cells run just now.
        curve = _load_curve(a.ckpt_tag, d_fixed)
        merged = [curve[q] for q in sorted(curve)] if curve else rows
        table = fmt_scale_table(merged, d_fixed); so = scale_verdict(merged, d_fixed)
        print("\n" + table + f"\n\n[d1_qudit] SO WHAT: {so}")
        if write_xai is not None:
            write_xai(__file__, f"Design 1 -- d={d_fixed} node-scaling (vary Q, D=d^Q)", headline=so,
                      purpose=(f"At fixed d={d_fixed}, how does capacity scale with node count Q? "
                               f"Does memory survive, peak, or collapse as the reservoir grows?"),
                      inputs=f"d={d_fixed}; Q={q_list}; mode={'probe' if a.probe else 'full'}",
                      method=("Per Q: select operating point by max-MC among ESP-valid points (validation "
                              "only); measure MC, C2, capacity-per-node. D=d^Q, qubits=Q*log2(d)."),
                      outputs="node-scaling table + verdict", results_table=table, interpretation=so)
            print("[d1_qudit] wrote d1_qudit_xai.txt")
    else:
        print(f"D1 QBRAID  d={d_fixed} node-scaling DEVICE VALIDATION   Q={q_list}   (per-cell feature match)")
        print("  NOTE: each cell submits its own jobs sequentially; --resume tracks only the most recent cell.\n")
        for Q in q_list:
            print(f"===== d={d_fixed} Q={Q}  (N={Q * m} qubits, D={d_fixed ** Q}) =====")
            a.d = d_fixed; a.Q = Q
            run_device(a, on_device=True)


def run_local(a):
    if a.d and a.Q:
        cells = [(a.d, a.Q)]
    else:
        cells = iso_d_ladder(a.D)
        if a.cells:
            keep = {int(x) for x in a.cells.split(",")}
            cells = [(d, Q) for (d, Q) in cells if d in keep]
    cfg = (dict(grid_g=[2.0, 4.0], grid_tau=[0.40, 0.60], K=80, K_final=160,
                sel_len=110, esp_len=70, final_len=260, kmax=15) if a.probe else
           dict(grid_g=[2.0, 3.0, 4.0], grid_tau=[0.30, 0.40, 0.60], K=200, K_final=300,
                sel_len=200, esp_len=120, final_len=520, kmax=25))
    cfg["workers"] = a.workers; cfg["rich"] = a.rich; cfg["select_once"] = not a.reselect_per_seed; cfg["force"] = a.force; cfg["ckpt_tag"] = a.ckpt_tag
    n_seeds = max(1, a.seeds); seeds = [SEED_BASE + i for i in range(n_seeds)]
    sd = (f"   seeds={seeds[0]}-{seeds[-1]} (N={n_seeds}, error bars)"
          if n_seeds > 1 else f"   seed={seeds[0]}")
    print(f"D1 LOCAL capacity   cells={cells}   mode={'probe' if a.probe else 'full'}{sd}")
    print(f"operating point = MAX MC among ESP-valid (ESP<{ESP_OK}); else infeasible\n")
    rows = []
    for d, Q in cells:
        r = measure_cell(d, Q, cfg, seeds=seeds); rows.append(r)
        if not r["feasible"]:
            tag = f"ESP infeasible (best {r['esp']:.3f})"
        elif len(seeds) > 1:
            tag = (f"ESP {r['esp']:.3f} MC {r['MC']:.2f}+/-{r['MC_std']:.2f} "
                   f"C2 {r['C2']:.2f}+/-{r['C2_std']:.2f} cap/node {r['cap_node']:.3f}+/-{r['cap_node_std']:.3f}")
        else:
            tag = f"ESP {r['esp']:.3f} MC {r['MC']:.2f} C2 {r['C2']:.2f} cap/node {r['cap_node']:.3f}"
        print(f"  done d={d:>2} Q={Q:>2}: {tag}  ({r['secs']:.0f}s)")
    table = fmt_table(rows); so = verdict(rows)
    print("\n" + table + f"\n\n[d1_qudit] SO WHAT: {so}")
    if write_xai is not None:
        write_xai(__file__, "Design 1 -- qudit capacity / shape probe", headline=so,
                  purpose="Does reservoir shape (d,Q) change intrinsic power at fixed D?",
                  inputs=f"cells={cells}; mode={'probe' if a.probe else 'full'}",
                  method="Per cell: select op point by max-MC among ESP-valid; measure MC/C2/rank.",
                  outputs="capacity table + verdict", results_table=table, interpretation=so)
        print("[d1_qudit] wrote d1_qudit_xai.txt")


# ============================ QBRAIDAPI: device run ===========================
def _m(d):
    m = int(round(np.log2(d)))
    if 2 ** m != d: raise ValueError(f"d={d} must be a power of two")
    return m


def couple_diag(d, J, dt):
    lev = level_diag(d); out = np.empty(d * d, complex)
    for ja in range(d):
        for jb in range(d):
            out[ja * d + jb] = np.exp(-1j * J * dt * lev[ja] * lev[jb])
    return out


def build_circuit(seq_upto, d, Q, n_in, J, h, tau, S, measure=True, to_basis=True):
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit.library import UnitaryGate, DiagonalGate
    m = _m(d); N = m * Q; dt = tau / S
    blk = lambda q: list(range(q * m, q * m + m))
    pairs = [(i, j) for i in range(Q) for j in range(i + 1, Q)]
    mix = UnitaryGate(transverse_gate(d, h, dt), label="mix")
    cpl = {p: DiagonalGate(list(couple_diag(d, J, dt))) for p in pairs}
    qc = QuantumCircuit(N, N)
    for ang in seq_upto:
        for q in range(n_in):
            for qb in blk(q): qc.reset(qb)
            qc.append(UnitaryGate(encode_gate(d, float(ang[q])), label="enc"), blk(q))
        for _ in range(S):
            for (i, j) in pairs: qc.append(cpl[(i, j)], blk(i) + blk(j))
            for q in range(Q): qc.append(mix, blk(q))
    if measure: qc.measure(range(N), range(N))
    if to_basis:                                             # <-- the qBraid fix
        qc = transpile(qc, basis_gates=["u", "cx"], optimization_level=1)
    return qc, N, m


def counts_to_features(counts, d, Q, m, big_endian=False, rich=False):
    lev = level_diag(d); N = m * Q; kmax = d - 1
    pairs = [(i, j) for i in range(Q) for j in range(i + 1, Q)]
    diag = np.zeros((Q, kmax))
    corr = np.zeros((len(pairs), kmax, kmax)) if rich else np.zeros(len(pairs))
    tot = 0
    for b, n in counts.items():
        b = b.replace(" ", "")[-N:]
        if not big_endian: b = b[::-1]
        bits = [int(c) for c in b]
        zt = np.empty(Q)
        for q in range(Q):
            j = 0
            for k in range(m): j |= bits[q * m + k] << k
            zt[q] = lev[j]
        tot += n
        for q in range(Q):
            for k in range(kmax): diag[q, k] += n * zt[q] ** (k + 1)
        for pi, (i, j) in enumerate(pairs):
            if rich:
                for a in range(kmax):
                    for bb in range(kmax):
                        corr[pi, a, bb] += n * zt[i] ** (a + 1) * zt[j] ** (bb + 1)
            else:
                corr[pi] += n * zt[i] * zt[j]
    diag /= tot; corr /= tot
    return np.concatenate([diag.reshape(-1), corr.reshape(-1)])


def collect_with_progress(jobs, ids_file, max_wait=1800, poll=15):
    """Poll qBraid job status with timestamped progress instead of blocking silently.
    On timeout, ids are already saved -> rerun with --resume. Falls back to a plain
    blocking result() if the status API is unavailable."""
    n = len(jobs); t0 = time.time()
    while True:
        try:
            sts = [str(j.status()).upper() for j in jobs]
        except Exception as e:
            print(f"  status API unavailable ({type(e).__name__}); blocking on result()")
            return [j.result().data.get_counts() for j in jobs]
        done = sum(("COMPLET" in s or "DONE" in s) for s in sts)
        bad = sum(("FAIL" in s or "CANCEL" in s or "ERROR" in s) for s in sts)
        el = time.time() - t0
        print(f"  qBraid: {done}/{n} completed, {bad} failed  ({el:.0f}s)  states={set(sts)}")
        if done + bad >= n:
            return [j.result().data.get_counts() for j in jobs]
        if el > max_wait:
            print(f"  still running after {max_wait:.0f}s. ids saved in {ids_file}; "
                  f"reconnect later with the SAME command + --resume. exiting cleanly.")
            raise SystemExit(0)
        time.sleep(poll)


def run_device(a, on_device):
    d, Q, n_in, J, g, tau, S, L, W = a.d, a.Q, a.n_in, 1.0, a.g, a.tau, a.S, a.L, a.W
    if not (d and Q):
        print("device run needs --d and --Q (e.g. --d 4 --Q 6)"); return
    m = _m(d); N = m * Q
    print(f"D1 {'QBRAID' if on_device else 'LOCALSIM'}  d={d} Q={Q} -> N={N} qubits (D={d**Q})  "
          f"g={g} tau={tau} S={S}  L={L} W={W}")
    rng = np.random.default_rng(a.seed); inp = rng.uniform(0, 1, size=(L + W, n_in))
    eng = QuditReservoir(QP(n_in, Q - n_in, d, h=g, tau=tau, trotter_steps=S, washout=0, K=a.Kref, rich=a.rich))
    f_eng = eng.run(inp[:, 0], "zero", apply_washout=False)
    read_pos = list(range(L, L + W))
    if on_device and a.shots > 2000:
        print(f"  shots {a.shots}>2000; clamping (use --reps)"); a.shots = 2000
    circuits, group = [], []
    for k, p in enumerate(read_pos):
        qc, _, _ = build_circuit(inp[:p + 1], d, Q, n_in, J, g, tau, S, measure=True, to_basis=True)
        for _ in range(a.reps): circuits.append(qc); group.append(k)
    eff = a.shots * a.reps
    deepest = max(circuits, key=lambda c: c.depth())
    dgates = sum(deepest.count_ops().values()); ddepth = deepest.depth()
    print(f"  built {W}x{a.reps}={len(circuits)} circuits (transpiled to u,cx); eff shots/step={eff}")
    print(f"  deepest circuit: depth={ddepth} gates={dgates} (2q={deepest.count_ops().get('cx',0)})")
    if on_device and dgates > 4000:
        print(f"  NOTE: large circuit -> slow qBraid submit. Reduce with smaller --L/--W or --S 1.")
    if not on_device:
        from qiskit.quantum_info import DensityMatrix
        raw = [DensityMatrix.from_instruction(qc.remove_final_measurements(inplace=False)
                                              ).sample_counts(a.shots, qargs=range(N)) for qc in circuits]
        src = "local qiskit sim"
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
        t0 = time.time(); raw = collect_with_progress(jobs, IDS_FILE)
        print(f"  collected in {time.time()-t0:.1f}s"); src = DEVICE

    def merge(ds):
        o = {}
        for dd in ds:
            for kk, vv in dd.items(): o[kk] = o.get(kk, 0) + vv
        return o
    counts = [merge([raw[i] for i in range(len(raw)) if group[i] == k]) for k in range(W)]
    print(f"\n  step  max|dev-eng|   corr(dev,eng)")
    errs, corrs = [], []
    for k, p in enumerate(read_pos):
        fd = counts_to_features(counts[k], d, Q, m, big_endian=on_device, rich=a.rich); fe = f_eng[p]
        e = float(np.abs(fd - fe).max()); c = float(np.corrcoef(fd, fe)[0, 1])
        errs.append(e); corrs.append(c); print(f"  {p:>4}  {e:>11.4f}   {c:>13.4f}")
    me, mc = float(np.mean(errs)), float(np.mean(corrs))
    noise = 1.0 / np.sqrt(eff) + 1.0 / np.sqrt(a.Kref); ok = me < 6 * noise and mc > 0.98
    so = (f"{src}: d={d} Q={Q} ({N} qubits) features {'MATCH' if ok else 'DIFFER from'} the engine -- "
          f"mean max-err {me:.4f} (noise ~{noise:.4f}), mean corr {mc:.4f}. Q=10,d=8 = 30-qubit device.")
    print(f"\n[d1_qudit] SO WHAT: {so}")
    if write_xai is not None:
        write_xai(__file__, "Design 1 -- qudit reservoir on qBraid QIR device", headline=so,
                  purpose="Run the qudit reservoir as a qubit circuit on qBraid and match engine features.",
                  inputs={"source": src, "d": d, "Q": Q, "qubits": N, "g": g, "tau": tau,
                          "L": L, "W": W, "shots": a.shots},
                  method="qudit->log2(d) qubits; UnitaryGate/DiagonalGate; transpiled to u,cx; "
                         "scatter-gather batch submit; big-endian counts fix on device.",
                  outputs={IDS_FILE: "job ids"},
                  results_table="  step  max-err  corr\n" + "\n".join(
                      f"  {p:<5} {e:.4f}   {c:.4f}" for p, e, c in zip(read_pos, errs, corrs)),
                  interpretation=so)
        print("[d1_qudit] wrote d1_qudit_xai.txt")


# ================================== main ======================================
def main():
    ap = argparse.ArgumentParser(description="Design 1 qudit reservoir (local capacity OR qBraid device)")
    ap.add_argument("--local", action="store_true", help="run locally (capacity)")
    ap.add_argument("--qbraidapi", action="store_true", help="run on qBraid device (DEFAULT)")
    ap.add_argument("--localsim", action="store_true", help="run the device CIRCUIT locally (qiskit) for a free check")
    # cell / sweep
    ap.add_argument("--d", type=int, default=0, help="local dimension (power of 2)")
    ap.add_argument("--Q", type=int, default=0, help="number of qudits")
    ap.add_argument("--D", type=int, default=4096, help="ladder dimension for the full local sweep")
    ap.add_argument("--cells", type=str, default="", help="filter ladder by d (e.g. 2,4,8)")
    ap.add_argument("--probe", action="store_true", help="fast local sweep")
    ap.add_argument("--workers", type=int, default=1, help="parallel worker processes (splits K trajectories; ~Nx speedup on N cores)")
    ap.add_argument("--seeds", type=int, default=1, help="N seeds, contiguous from 42 (e.g. --seeds 8 -> 42..49); reports mean/std/95%-CI. Use 8 for campaigns, 16 for high-variance.")
    ap.add_argument("--rich", action="store_true", help="rich readout: cross-moment correlators <Sz_i^a Sz_j^b> (a,b=1..d-1)")
    ap.add_argument("--reselect-per-seed", dest="reselect_per_seed", action="store_true", help="multi-seed: re-run the full grid search for EVERY seed (slow, ~2.4x). Default = select once on seed 42, then measure all seeds at that fixed point.")
    ap.add_argument("--force", action="store_true", help="ignore checkpoints and recompute from scratch (default: resume from d1_checkpoints/)")
    ap.add_argument("--ckpt-tag", dest="ckpt_tag", default="d1", help="checkpoint label, e.g. v1/v2/v3 for Ising/Heisenberg/Grover (keeps runs separate)")
    # node-scaling at fixed d (vary Q, D = d^Q)
    ap.add_argument("--scale-d4", dest="scale_d4", action="store_true", help="node-scaling at fixed d=4 (vary Q, D=4^Q)")
    ap.add_argument("--scale-d2", dest="scale_d2", action="store_true", help="node-scaling at fixed d=2 (vary Q, D=2^Q)")
    ap.add_argument("--q", type=str, default="3,4,5,6,7,8", help="comma list of Q values for --scale-d4/--scale-d2")
    # operating point + device
    ap.add_argument("--g", type=float, default=4.0); ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--n_in", type=int, default=1); ap.add_argument("--S", type=int, default=2)
    ap.add_argument("--L", type=int, default=6); ap.add_argument("--W", type=int, default=2)
    ap.add_argument("--shots", type=int, default=2000); ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--Kref", type=int, default=4000); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    if a.scale_d4:
        run_scale(a, 4)
    elif a.scale_d2:
        run_scale(a, 2)
    elif a.local:
        run_local(a)
    elif a.localsim:
        run_device(a, on_device=False)
    else:
        run_device(a, on_device=True)          # qBraid API is the DEFAULT


if __name__ == "__main__":
    main()
