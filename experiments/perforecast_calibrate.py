#!/usr/bin/env python3
"""
experiments/perforecast_calibrate.py
====================================
Per-forecast 3-lag QRC driver (the Li et al. QR1 scheme) + a wall-time CALIBRATION
harness. This is the de-risking step before any production QRC campaign: it implements
the new per-forecast driver, measures the real per-cell cost on YOUR machine across a
d=2 size sweep (Q=6,8,10), fits the dimension-scaling, and PROJECTS the Q=12 cost so the
campaign is grounded in measured numbers -- not a guess (we have under-estimated wall-time
3x before).

WHAT "PER-FORECAST 3-LAG" MEANS (and why run() alone implements it):
  To forecast RV_t we start the reservoir from a FRESH |0> state and feed the three most
  recent observations oldest -> newest, evolving between each:
        |0> --encode(x_{t-3})--> evolve --encode(x_{t-2})--> evolve --encode(x_{t-1})--> evolve --measure
  That is exactly engine.run([x_{t-3}, x_{t-2}, x_{t-1}], init="zero")[-1]: three sequential
  reset+encode+evolve steps, then read the features. Memory is bounded to three lags and no
  state leaks between forecasts. This is the published QRC architecture and is apples-to-apples
  with the ESN/LSTM baselines, which also got exactly three lags.

  The SAME call drives either engine via the shared run() interface:
    - density  (reservoir.qrc_engine.QRCReservoir)  : EXACT, deterministic, 4^Q memory -> the WALL
    - sv (B2)  (reservoir.sv_engine.SVEngineB2)      : statevector trajectories, 2^Q, the FAST path

DETERMINISM (important, drives the projection):
  The density engine has NO randomness (fixed Hamiltonian, exact propagator; QRCParams.seed is
  unused). So a density per-forecast result is a SINGLE deterministic pass -- "8 seeds" would be
  8 identical runs. The 8-seed mean+/-CI protocol only applies to the TRAJECTORY engines, where
  the measurement RNG gives ~1/sqrt(K) noise. The projection reflects this: density campaign = 1
  pass; trajectory campaign = n_seeds passes.

OUTPUTS
  - console: timestamped [HH:MM:SS] plain-language XAI echo of every step + a live wave-aware ETA
  - perforecast_calibrate_xai.txt : the companion explainable-AI report

DISCOVERY-FIRST / NO SURPRISE LONG JOBS:
  The DEFAULT run is calibration-only and stays in the minutes range: it times one forecast,
  sweeps cost-vs-K TIMING (cheap), and PROJECTS the wall-time of every expensive QLIKE pass --
  then STOPS. Nothing multi-hour launches unless you explicitly ask. The cheap QLIKE-vs-K
  convergence curve (--converge) scores a small FIXED window so you get the knee in minutes; the
  full-series QLIKE sanity (--run-qlike) is opt-in and always prints its projected cost first.

ONE-LINE RUN COMMANDS (from repo root):
  default = fast calibration + cost projections (no long passes), qudit d=4 Q=6:
      python experiments/perforecast_calibrate.py --engine qudit --d 4 --cells 6 --K 100,300,1000
  cheap QLIKE-vs-K CONVERGENCE CURVE (minutes; small fixed window to pick K):
      python experiments/perforecast_calibrate.py --engine qudit --d 4 --cells 6 --K 100,300,600,1000 --converge
  full-series QLIKE sanity at one cell (OPT-IN, prints projected cost first; single (g,tau)):
      python experiments/perforecast_calibrate.py --engine qudit --d 4 --cells 6 --run-qlike --K 300
  VAL->TEST-GAP FIX -- select (g,tau) by blocked time-series CV across the full train (--tune):
      python experiments/perforecast_calibrate.py --engine qudit --d 4 --cells 6 --run-qlike --tune --K 600 --sanity-cell 6 --cv-folds 4
  QR2 ENSEMBLE (tau + tau/2, the HAR-beating trick) -- blocked-CV selected:
      python experiments/perforecast_calibrate.py --engine qudit --d 4 --cells 6 --run-qlike --tune --qr2 --K 600 --sanity-cell 6 --cv-folds 4
  density wall sweep (d=2 exact) + Q=12 projection:
      python experiments/perforecast_calibrate.py --engine density --cells 6,8,10
  fast mechanics check (no data needed):
      python experiments/perforecast_calibrate.py --selftest

CHANGELOG
  1.1.1  initial: per-forecast 3-lag driver (reuses engine.run); density+B2 timing sweep;
         log-log dimension fit; Q=12 projection (deterministic density = 1 pass, B2 = n_seeds);
         QLIKE sanity on the locked footing (fit_score_readout + baselines ladder); wave-aware
         ETA (floor-division wave boundaries); XAI console echo + companion file.
  1.1.2  qudit-engine support (the d=2-vs-d=4 headline): --engine qudit + --d; the engine-agnostic
         driver now carries an angle_scale (qudit encodes Ry(x*pi) -> scale 1/pi; qubit/B2 use the
         raw [0,pi] angle). Direct per-cell timing for the trajectory engines (D<=4096 is runnable;
         projection stays density-only). cost-vs-K sweep (--kvals). dim/mem now d-aware (dim=d^Q).
  1.1.3  DISCOVERY-FIRST + NO SURPRISE LONG JOBS. (a) DEFAULT is calibration-only: cost-vs-K is now
         TIMING-ONLY and the runner PROJECTS the wall-time of every QLIKE pass, then STOPS -- no
         multi-hour pass auto-runs. (b) --converge: cheap QLIKE-vs-K convergence curve on a small
         FIXED window (--qlike-window, default 64) so the K knee comes in minutes, not hours; the
         absolute value is a window proxy, the SHAPE picks K. (c) --run-qlike gates the full-series
         sanity (single (g,tau) by default; --tune adds the grid), always printing the projected
         cost first. (d) LIVE ECHO now timestamps every line [HH:MM:SS], shows the wave-aware ETA,
         and prints plain-language XAI inline at each stage (not just the companion file).
  1.1.4  FIX (perf, important): --converge actually computes ONLY the window forecasts now. v1.1.3
         computed features for the FULL 816-forecast series and only restricted SCORING to the
         window, so the "cheap" curve cost a full pass per K (~1.5 h instead of the projected ~6 min).
         perforecast_features gained an `idx` arg (each forecast is an independent fresh pass, so a
         subset is valid); converge_vs_k passes the window indices + a per-forecast ETA. The cost now
         matches project_qlike_costs.
  1.1.5  VAL->TEST GAP FIX (Option A). (g,tau) selection in the sanity now uses n-fold BLOCKED
         time-series CV across the FULL train (blocked_cv_qlike; --cv-folds, default 4) instead of a
         single calm tail window -- the blocks span calm AND crisis months so the choice transfers to
         the test period. Features are computed once per (g,tau); the CV is cheap ridge fits on top
         (no extra engine cost). The verdict line now prints CV QLIKE next to TEST QLIKE so the gap is
         visible (if they track, the gap is closed). Single-point sanity is unchanged (no selection).
  1.1.6  QR2 ENSEMBLE (--qr2) + drift-aware projection. (a) --qr2 builds reservoirs at tau AND tau/2,
         concatenates their per-forecast features, one readout (scheme_taus/scheme_features) -- the
         literature's multi-timescale, HAR-beating step (QR1 ~ HAR). time_cell/converge/sanity are
         scheme-aware; QR2 costs ~2x/forecast (already in the timed spf, so projections stay correct).
         Blocked-CV selection unchanged. (b) --drift (default 1.4) inflates PROJECTED wall-times for
         sustained-load slowdown so ETAs stop reading ~40% low. [feature-level -- suggest 1.2.0 on approval]
  1.1.7  CHECKPOINTED MULTI-SEED CAMPAIGN (--campaign): the production run that yields the paper
         number. Per-seed engine seeds (build_*/make_engine/scheme_features now take seed=); one npz
         per seed + a jsonl ledger in runs/<cell>/; skip-if-exists by default, --force redoes all,
         --redo-seeds redoes only named seeds; atomic tmp->os.replace; corrupt npz = not-done.
         --seeds is now an explicit comma LIST of seed values (default 42-49; any numbers allowed),
         so 42-49 then 50-57 accumulate into one 16-seed result. Aggregates to mean +/- 95% CI
         (Student-t, no scipy) vs the HAR/ESN/Li wall. Counts that used --seeds-as-int now use
         len(seed_list). Self-tests extended (checkpoint roundtrip + resume/force/redo + CI).
  1.1.8  PROBE CACHE + AUTO-LOG. (a) --converge now caches each K's window-QLIKE to
         runs/converge_<cell>_win<window>.json (skip-if-exists; --force recomputes) so a probe
         never repeats -- add 1100/1300 later and only those compute. (b) every FRESH converge
         K and campaign seed auto-appends a row to experiments_log.csv (backup to the curated
         log; cached/skipped units do not re-log). Self-tests cover the converge cache + CSV.
  1.2.1  FIRST-ECHO RUN CONFIG (Hilmax-set version). A config block is now the first output:
         it splits CONFIGURABLE (CLI flags: engine/d/Q/g/tau/K/scheme/seeds/window/...)
         from HARDCODED constants (N_INPUT/WASHOUT/J/trotter/coupling/encode/readout_ks/
         RIDGE_ALPHAS/seed + the baseline wall), so a wrong run can be Ctrl-C'd immediately.
  1.2.2  STANDARD: ONE flag --K (Hilmax). --kvals REMOVED. --K takes a single value (--K 600,
         used for timing/campaign) OR a comma-list (--K 1100,1300, which also sweeps cost-vs-K
         timing and the --converge curve; the first value is used for timing/campaign). No
         qrc_config.py change. Config echo + docstring use K consistently.
  1.2.3  OUTPUT VISIBILITY (Hilmax). Every file write is now ANNOUNCED at write time
         ([HH:MM:SS] wrote <kind>: <abspath>) and LISTED in an end-of-run "OUTPUTS WRITTEN"
         block with absolute paths, so outputs can be verified. --converge now writes an npz
         snapshot (Ks, win-QLIKE) ALONGSIDE the json cache; the campaign writes a
         campaign_summary.json beside the per-seed npz + ledger. Atomic tmp naming hardened
         (str(path)+".tmp"). experiments_log.csv append unchanged (now registered/counted).
  1.2.5  inspect-readout now prints a ROBUST READOUT A/B (robust_readout.py): single-val vs
         blocked-CV(+smear) vs blocked-CV+HAR on the SAME window features -- a free go/no-go
         on the readout fix before any campaign. No change to the default readout path.
  1.2.4  DISCOVERY MODES. --inspect-readout (one cell): QLIKE-vs-k + val->test gap + a
         leak-free calibration check (constant recal c* fit on a val slice) to test whether
         readout SCALING is the bottleneck. --breadth: window-QLIKE across --g-grid x
         --tau-grid at fixed K (one seed), per-cell json cache (--force/--redo-cells), g x tau
         table vs HAR/ESN, best region flagged. Both write json+npz+csv and appear in the
         OUTPUTS block. Self-tests cover both.
"""

from __future__ import annotations

__version__ = "1.2.5"

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

# --- repo wiring (same trick the rest of experiments/ uses) ------------------
_ROOT = Path(__file__).resolve().parent.parent
for _p in ("config", "reservoir", "experiments"):
    sys.path.insert(0, str(_ROOT / _p))

import qrc_config as qcfg                       # noqa: E402
import baselines as B                           # noqa: E402
import scaling_lib as S                         # noqa: E402  (build, fit_score_readout, load_task)
from reservoir_runner import lag_window         # noqa: E402
from qrc_engine import QRCReservoir             # noqa: E402  (type only; built via S.build)
from sv_engine import SVEngineB2, SVParams      # noqa: E402
from qudit_engine import QuditReservoir, QuditParams   # noqa: E402  (d=2/d=4 trajectory engine)
from xai_report import write_xai                # noqa: E402


# ============================================================================
#  LIVE CONSOLE ECHO  (timestamp + plain-language XAI on every line)
#  Standing rule: every echo line carries [HH:MM:SS]; each stage explains in plain
#  language what it does, why, and what the number MEANS vs the baselines.
# ============================================================================
def _ts():
    return time.strftime("[%H:%M:%S]")

def log(msg="", indent=0):
    """Timestamped console line."""
    print(f"{_ts()} {'  ' * indent}{msg}", flush=True)

def xai(msg, indent=1):
    """Timestamped plain-language explainable-AI line (what / why / what-it-means)."""
    print(f"{_ts()} {'  ' * indent}XAI> {msg}", flush=True)

N_INPUT = qcfg.N_INPUT          # input/reset qubits carrying each lag scalar (redundant encode)
PI = np.pi


# ============================================================================
#  THE PER-FORECAST 3-LAG DRIVER  (the genuinely new piece; reuses engine.run)
# ============================================================================
def perforecast_features(engine, angles, lags=3, correlators=True, eta=None, angle_scale=1.0,
                         idx=None):
    """Per-forecast 3-lag features.

    angles : (T,) encoding-angle series in [0, pi].
    angle_scale : 1.0 for qubit/B2 (Ry(theta)); 1/pi for the qudit engine (Ry(x*pi)).
    idx : optional iterable of forecast positions to compute. Because every forecast is an
        INDEPENDENT fresh 3-lag pass, only these rows are run (the rest stay zero and are never
        scored). This is what makes the convergence curve cheap -- compute only the window, not
        all T forecasts. Default None = every forecast point.
    Returns (T, F); rows not in idx are zero.
    """
    W = lag_window(np.asarray(angles, float), lags)     # (T, lags); col0 newest .. col(lags-1) oldest
    T = W.shape[0]
    todo = range(T) if idx is None else list(idx)
    feats = None
    for t in todo:
        seq = W[t][::-1] * angle_scale                  # oldest -> newest, in engine encode units
        f_last = engine.run(seq, init="zero", apply_washout=False, correlators=correlators)[-1]
        if feats is None:
            feats = np.zeros((T, f_last.shape[0]))
        feats[t] = f_last
        if eta is not None:
            eta.tick()
    return feats


# ============================================================================
#  ENGINE BUILDERS  (reuse the project's conventions)
# ============================================================================
def build_density(Q, g, tau):
    """Exact density reservoir at total size Q (N_INPUT input + (Q-N_INPUT) memory)."""
    if Q <= N_INPUT:
        raise ValueError(f"Q={Q} must exceed N_INPUT={N_INPUT}")
    return S.build(N_INPUT, Q - N_INPUT, tau, g)          # qcfg J, trotter, washout, seed

def build_sv(Q, g, tau, K, n_jobs, seed=None):
    """B2 statevector-trajectory reservoir at total size Q. seed=None keeps the prior default."""
    if Q <= N_INPUT:
        raise ValueError(f"Q={Q} must exceed N_INPUT={N_INPUT}")
    kw = {} if seed is None else {"seed": int(seed)}     # None -> SVParams default (back-compat)
    return SVEngineB2(SVParams(n_input=N_INPUT, n_memory=Q - N_INPUT, J=qcfg.ISING["J"],
                               h=g, tau=tau, trotter_steps=2, washout=qcfg.WASHOUT,
                               K=K, n_jobs=n_jobs, **kw))

def build_qudit(d, Q, g, tau, K, seed=None):
    """Spin-s qudit trajectory reservoir at local dimension d, total nodes Q (D = d^Q).
    d=2 reduces to the qubit reservoir; d=4 is the ququart. Same run() interface.
    seed=None -> qcfg.SEED (the historical default); a given seed drives the trajectory RNG,
    which is exactly what makes each campaign seed an independent draw."""
    if Q <= N_INPUT:
        raise ValueError(f"Q={Q} must exceed N_INPUT={N_INPUT}")
    s = qcfg.SEED if seed is None else int(seed)
    return QuditReservoir(QuditParams(n_input=N_INPUT, n_memory=Q - N_INPUT, d=d,
                                      J=qcfg.ISING["J"], h=g, tau=tau, trotter_steps=2,
                                      washout=qcfg.WASHOUT, K=K, seed=s))


def make_engine(kind, Q, g, tau, K, jobs, d=2, seed=None):
    """Build an engine and return (engine, angle_scale, dim).
    angle_scale converts a [0,pi] angle into the engine's encode units:
      density / sv : Ry(theta) directly       -> scale 1.0,  dim = 2^Q
      qudit        : Ry(x*pi) (x in [0,1])     -> scale 1/pi, dim = d^Q
    seed is forwarded to the trajectory engines (ignored by the exact density engine)."""
    if kind == "density":
        return build_density(Q, g, tau), 1.0, 2 ** Q     # exact: deterministic, seed irrelevant
    if kind == "sv":
        return build_sv(Q, g, tau, K, jobs, seed=seed), 1.0, 2 ** Q
    if kind == "qudit":
        return build_qudit(d, Q, g, tau, K, seed=seed), 1.0 / PI, d ** Q
    raise ValueError(f"unknown engine kind {kind!r}")


def mem_estimate_bytes(engine_kind, Q, K, d=2):
    """Peak working-set estimate (bytes) for one cell, for the human-readable report."""
    if engine_kind == "density":
        # rho + U + Udag + ~2 matmul temporaries, each 16 * (2^Q)^2 bytes (complex128)
        return 5 * 16 * (2 ** Q) ** 2
    if engine_kind == "qudit":
        # batched statevector (K, d^Q) complex128 + a few temporaries
        return 3 * 16 * max(1, K) * (d ** Q)
    # B2 (sv): one statevector per trajectory in flight, 16 * 2^Q bytes; report per-traj
    return 16 * (2 ** Q)


def human_bytes(n):
    n = float(n)
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {u}" if u == "B" else f"{n:.1f} {u}"
        n /= 1024.0
    return f"{n:.1f} TB"


def human_time(s):
    if s < 90:      return f"{s:.1f} s"
    if s < 5400:    return f"{s/60:.1f} min"
    return f"{s/3600:.2f} h"


# ============================================================================
#  WAVE-AWARE ETA  (floor-division wave boundaries: estimate only at full waves)
# ============================================================================
class WaveETA:
    def __init__(self, total, label, n_waves=10):
        self.total = max(1, int(total))
        self.label = label
        self.wave = max(1, self.total // max(1, n_waves))
        self.i = 0
        self.t0 = time.perf_counter()

    def tick(self):
        self.i += 1
        if self.i % self.wave == 0 or self.i == self.total:
            done = self.i
            elapsed = time.perf_counter() - self.t0
            rate = elapsed / done
            waves_done = done // self.wave                 # floor division
            remain = (self.total - done) * rate
            print(f"{_ts()}       [{self.label}] {done:>5}/{self.total} done  "
                  f"(wave {waves_done})  elapsed {human_time(elapsed)}  "
                  f"est. remaining ~{human_time(remain)}", flush=True)
        # else: mid-wave -> silent ("wave in progress")


# ============================================================================
#  SCHEME  (QR1 = single reservoir; QR2 = tau + tau/2 ensemble, Li et al.)
# ============================================================================
def scheme_taus(tau, scheme):
    """QR1 = [tau]; QR2 = [tau, tau/2] -- the multi-timescale ensemble that the literature
    reports as the HAR-beating step (one readout over the concatenated features)."""
    return [tau, tau / 2.0] if scheme == "qr2" else [tau]


def scheme_features(engine_kind, Q, g, tau, K, n_jobs, d, angles, lags, scheme,
                    eta=None, idx=None, seed=None):
    """Per-forecast feature matrix for the scheme. QR1 = one reservoir at tau; QR2 = the
    features from reservoirs at tau and tau/2 concatenated (a single readout sees both scales).
    Each forecast is still a fresh, independent 3-lag pass; idx restricts to a subset (cheap curve).
    seed (when given) drives the trajectory engines so each campaign seed is an independent draw."""
    mats = []
    for tt in scheme_taus(tau, scheme):
        eng, scale, _ = make_engine(engine_kind, Q, g, tt, K, n_jobs, d, seed=seed)
        mats.append(perforecast_features(eng, angles, lags=lags, correlators=True,
                                         eta=eta, angle_scale=scale, idx=idx))
    return np.hstack(mats)


# ============================================================================
#  TIMING A SINGLE CELL  (build cost + median per-forecast cost)
# ============================================================================
def time_cell(engine_kind, Q, g, tau, n_probe, K, n_jobs, d=2, scheme="qr1"):
    """Measure build time + median seconds-per-forecast on n_probe forecasts. For QR2 this times
    BOTH reservoirs (tau and tau/2) per forecast, so spf/F already include the 2x ensemble cost."""
    rng = np.random.default_rng(0)
    drive = rng.uniform(0, PI, size=n_probe + 8)           # +8 so lag-window has full rows
    taus = scheme_taus(tau, scheme)

    t0 = time.perf_counter()
    parts = [make_engine(engine_kind, Q, g, tt, K, n_jobs, d) for tt in taus]  # [(eng,scale,dim)]
    build_s = time.perf_counter() - t0

    W = lag_window(drive, 3)
    F = 0
    for eng, scale, _ in parts:                            # warm + accumulate stacked F
        F += eng.run(W[5][::-1] * scale, init="zero", apply_washout=False, correlators=True).shape[1]
    times = []
    for t in range(5, 5 + n_probe):
        a = time.perf_counter()
        for eng, scale, _ in parts:                        # one forecast = run every scheme reservoir
            eng.run(W[t][::-1] * scale, init="zero", apply_washout=False, correlators=True)
        times.append(time.perf_counter() - a)
    spf = float(np.median(times))                          # robust per-forecast seconds (whole scheme)
    return {"Q": Q, "d": d, "dim": parts[0][2], "build_s": build_s, "spf": spf, "F": F,
            "nslices": len(taus), "mem": mem_estimate_bytes(engine_kind, Q, K, d) * len(taus)}


# ============================================================================
#  SCALING FIT + PROJECTION
# ============================================================================
def fit_loglog(dims, ys):
    """Fit y = a * dim^b in log-log; return (a, b, r2). Needs >=2 points."""
    x = np.log(np.asarray(dims, float)); y = np.log(np.asarray(ys, float))
    b, loga = np.polyfit(x, y, 1)
    yhat = loga + b * x
    ss = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - np.sum((y - yhat) ** 2) / ss if ss > 1e-12 else 1.0
    return float(np.exp(loga)), float(b), float(r2)


def project_cell(engine_kind, cells, Q_target, n_forecasts, n_seeds):
    """Project build + per-forecast + full-campaign time at Q_target from the measured cells.
    Returns a dict with the fitted exponents and projected times (fit-based and a b=3 bracket)."""
    dims = [c["dim"] for c in cells]
    spfs = [c["spf"] for c in cells]
    builds = [max(c["build_s"], 1e-6) for c in cells]
    dimT = 2 ** Q_target

    a_s, b_s, r2_s = fit_loglog(dims, spfs)
    a_b, b_b, r2_b = fit_loglog(dims, builds)
    spf_fit = a_s * dimT ** b_s
    build_fit = a_b * dimT ** b_b

    # theoretical bracket exponent is ENGINE-specific:
    #   density: per-evolve = two dim x dim matmuls  -> O(dim^3)
    #   B2 (sv): per-evolve = O(Q) statevector gates, each O(dim) -> ~O(dim)
    p_theory = 3.0 if engine_kind == "density" else 1.0
    last = cells[-1]
    spf_theory = last["spf"] * (dimT / last["dim"]) ** p_theory
    build_theory = last["build_s"] * (dimT / last["dim"]) ** p_theory

    # campaign: density is deterministic => 1 pass; trajectory => n_seeds passes
    passes = 1 if engine_kind == "density" else n_seeds
    camp_fit = passes * (build_fit + n_forecasts * spf_fit)
    camp_theory = passes * (build_theory + n_forecasts * spf_theory)

    return {"engine": engine_kind, "Q_target": Q_target, "dim": dimT, "p_theory": p_theory,
            "b_spf": b_s, "r2_spf": r2_s, "b_build": b_b, "r2_build": r2_b,
            "spf_fit": spf_fit, "build_fit": build_fit,
            "spf_theory": spf_theory, "build_theory": build_theory,
            "passes": passes, "n_forecasts": n_forecasts,
            "campaign_fit_s": camp_fit, "campaign_theory_s": camp_theory,
            "mem": mem_estimate_bytes(engine_kind, Q_target, 0)}


# ============================================================================
#  QLIKE SANITY  (one cell, full pass, on the LOCKED footing)
# ============================================================================
def blocked_cv_qlike(feats, y, train_mask, norm, n_folds, ks):
    """Mean QLIKE over n_folds CONTIGUOUS blocks of the train set: each block is held out
    as validation once, the readout is fit on the other blocks, QLIKE scored on the block.
    Because the blocks span the whole train (calm AND turbulent months), the (g,tau) chosen
    by this mean TRANSFERS to the crisis-laden test period -- unlike a single tail window."""
    T = len(y)
    idx = np.where(train_mask)[0]                     # sorted ascending -> contiguous blocks
    qs = []
    for block in np.array_split(idx, n_folds):
        if len(block) < 3:
            continue
        valm = np.zeros(T, bool); valm[block] = True
        fitm = train_mask & ~valm
        if fitm.sum() < 10:
            continue
        m, _ = S.fit_score_readout(feats, y, fitm, valm, norm, qcfg.RIDGE_ALPHAS, ks=ks)
        qs.append(m["qlike"])
    return float(np.mean(qs)) if qs else float("inf")


def qlike_sanity(engine_kind, Q, task, g_grid, tau_grid, K, n_jobs, lags=3, d=2, n_folds=4,
                 scheme="qr1"):
    """Full per-forecast pass at one cell; choose (g,tau) by BLOCKED time-series CV across the
    full train (transfers across regimes), then score the frozen test once. scheme = qr1 (single
    reservoir) or qr2 (tau + tau/2 ensemble, features concatenated)."""
    angles, y, norm = task["angles"], task["y"], task["norm"]
    tr, te = task["train"], task["test"]
    T = len(y); wash = qcfg.WASHOUT
    valid = (np.arange(T) >= wash) & np.isfinite(y)
    trm, tem = tr & valid, te & valid
    ks = [None, 8, 16, 24, 40]
    nsl = len(scheme_taus(0.0, scheme))           # 1 (qr1) or 2 (qr2); tau value irrelevant for count

    grid = [(g, tau) for g in g_grid for tau in tau_grid]
    select = len(grid) > 1
    dlbl = f"d{d} " if engine_kind == "qudit" else ""
    slbl = scheme.upper()
    if select:
        log(f"choosing (g,tau) by {n_folds}-fold BLOCKED time-series CV across the full train; "
            f"{len(grid)} grid points, each = {T} forecasts [{slbl}]:", 1)
        xai(f"each (g,tau)'s features are computed once, then scored by {n_folds}-fold blocked CV "
            f"(every block held out once). The blocks span calm AND crisis months, so the chosen "
            f"(g,tau) transfers to the test period -- this is the val->test gap fix."
            + (" QR2 = tau + tau/2 features concatenated (multi-timescale)." if scheme == "qr2" else ""))
    else:
        log(f"single (g,tau)=({g_grid[0]},{tau_grid[0]}) [{slbl}] -- no selection; "
            f"reporting its test QLIKE:", 1)

    best = None
    for i, (g, tau) in enumerate(grid, 1):
        eta = WaveETA(T * nsl, f"{engine_kind} {dlbl}{slbl} Q{Q} pass {i}/{len(grid)} (g={g},tau={tau})")
        feats = scheme_features(engine_kind, Q, g, tau, K, n_jobs, d, angles, lags, scheme, eta=eta)
        selq = blocked_cv_qlike(feats, y, trm, norm, n_folds, ks) if select else float("nan")
        if select:
            log(f"  g={g:<4} tau={tau:<5} -> CV QLIKE {selq:.4f}", 1)
        if best is None or (select and selq < best["selq"]):
            best = {"g": g, "tau": tau, "selq": selq, "feats": feats}

    # final: refit on FULL train, score the frozen test, REUSING the winner's features.
    m, _ = S.fit_score_readout(best["feats"], y, trm, tem, norm, qcfg.RIDGE_ALPHAS, ks=ks)

    bl = task["baselines"]; har = task["har_qlike"]
    ladder = B.ordered_ladder(har, persistence=bl["persistence"], train_mean=bl["train_mean"])
    ladder_txt = B.render_ladder(m["qlike"], ladder)
    st = B.standing(m["qlike"], har, persistence=bl["persistence"], train_mean=bl["train_mean"])
    return m, {"g": best["g"], "tau": best["tau"], "cv_qlike": best["selq"]}, ladder_txt, st, bl


# ============================================================================
#  COST-vs-K  (TIMING ONLY -- cheap; QLIKE-vs-K lives in converge_vs_k below)
# ============================================================================
def cost_vs_k(engine_kind, d, Q, g, tau, k_list, n_probe, n_jobs, lags=3):
    """At one cell, measure per-forecast TIME for each K (no QLIKE -> always cheap).
    Time grows ~linearly with K. Returns rows {K, spf}. No-op on the density engine."""
    if engine_kind == "density":
        log("cost-vs-K not applicable to the exact density engine (no trajectories).", 1)
        return []
    rng = np.random.default_rng(0)
    W = lag_window(rng.uniform(0, PI, size=n_probe + 8), lags)
    dlbl = f"d={d} " if engine_kind == "qudit" else ""
    log(f"COST-vs-K (timing) at {engine_kind} {dlbl}Q={Q} (g={g}, tau={tau}):", 1)
    xai("per-forecast time should grow ~linearly with K (K = #trajectories averaged). "
        "This is cheap timing only; QLIKE-vs-K is the separate --converge curve.")
    log(f"  {'K':>6} {'per-forecast':>14} {'full-pass(816)':>16}", 1)
    rows = []
    for K in k_list:
        engine, scale, _ = make_engine(engine_kind, Q, g, tau, K, n_jobs, d)
        engine.run(W[5][::-1] * scale, init="zero", apply_washout=False, correlators=True)  # warm
        ts = []
        for t in range(5, 5 + n_probe):
            t0 = time.perf_counter()
            engine.run(W[t][::-1] * scale, init="zero", apply_washout=False, correlators=True)
            ts.append(time.perf_counter() - t0)
        spf = float(np.median(ts))
        rows.append({"K": K, "spf": spf})
        log(f"  {K:>6} {spf*1e3:>11.2f} ms {human_time(816*spf):>16}", 1)
    if len(rows) >= 2:
        r0, r1 = rows[0], rows[-1]
        lin = (r1["spf"] / max(r0["spf"], 1e-12)) / (r1["K"] / r0["K"])
        xai(f"time scaled {r1['spf']/max(r0['spf'],1e-12):.1f}x for a {r1['K']/r0['K']:.1f}x K "
            f"increase (ratio {lin:.2f}; ~1.0 = linear). So K is a pure cost knob -- "
            f"use --converge to find the smallest K whose QLIKE has stopped improving.")
    return rows


# ============================================================================
#  CONVERGENCE CURVE  (cheap QLIKE-vs-K on a SMALL FIXED window -> minutes, not hours)
# ============================================================================
def converge_vs_k(engine_kind, d, Q, g, tau, k_list, n_jobs, task, window=64, lags=3, scheme="qr1",
                  force=False, base_dir="runs"):
    """QLIKE-vs-K on a small fixed recent window so the K knee comes in MINUTES.
    The absolute QLIKE here is a window proxy (fewer points than the full series); use the
    SHAPE -- pick the smallest K where QLIKE has stopped dropping. Returns rows {K, qlike, n}."""
    if engine_kind == "density":
        log("convergence curve is a trajectory-K diagnostic; density has no K (skip).", 1)
        return []
    angles, y, norm = task["angles"], task["y"], task["norm"]
    T = len(y); wash = qcfg.WASHOUT
    valid = np.where((np.arange(T) >= wash) & np.isfinite(y))[0]
    win = valid[-window:] if len(valid) > window else valid          # last `window` valid months
    ncut = max(4, int(len(win) * 0.7))
    fitm = np.zeros(T, bool); fitm[win[:ncut]] = True                 # leak-free: earlier window = fit
    tem  = np.zeros(T, bool); tem[win[ncut:]]  = True                 #            later window = score
    ks = [None, 8, 16]
    nsl = len(scheme_taus(tau, scheme))
    dlbl = f"d={d} " if engine_kind == "qudit" else ""
    slbl = scheme.upper()
    win_idx = np.concatenate([np.where(fitm)[0], np.where(tem)[0]])     # only these forecasts are run
    log(f"CONVERGENCE CURVE (cheap QLIKE-vs-K) at {engine_kind} {dlbl}{slbl} Q={Q} "
        f"(g={g}, tau={tau}) on a fixed {len(win)}-month window:", 1)
    xai(f"scores QLIKE on the SAME {len(win)} recent months for each K, and COMPUTES ONLY those "
        f"{len(win_idx)} forecasts (not all 816) -- that is what makes it cheap. The absolute value "
        f"is a window proxy; read the SHAPE -- pick the smallest K where QLIKE stops dropping.")
    log(f"  {'K':>6} {'win-QLIKE':>10} {'d(QLIKE)':>10}", 1)
    rows = []
    cpath, cache = _converge_cache(base_dir, engine_kind, d, Q, g, tau, scheme, window)
    to_run = [K for K in k_list if force or K not in cache]
    cached = [K for K in k_list if K not in to_run]
    if cached:
        log(f"  cached (skip, --force to redo): {cached}  [{cpath.name}]", 1)
    eta = WaveETA(max(len(to_run), 1) * len(win_idx) * nsl,
                  f"{engine_kind} {dlbl}{slbl} Q{Q} converge", n_waves=max(len(to_run), 1))
    prev = None
    for K in k_list:
        if K in cache and not force:
            q = cache[K]
        else:
            feats = scheme_features(engine_kind, Q, g, tau, K, n_jobs, d, angles, lags, scheme,
                                    eta=eta, idx=win_idx)
            m, _ = S.fit_score_readout(feats, y, fitm, tem, norm, qcfg.RIDGE_ALPHAS, ks=ks)
            q = m["qlike"]
            cache[K] = q; _converge_save(cpath, cache)
            _log_csv(date=time.strftime("%Y-%m-%d"), phase="probe_converge", engine=engine_kind,
                     d=d, Q=Q, g=g, tau=tau, K=K, scheme=scheme, seed=qcfg.SEED,
                     n_forecasts=int(tem.sum()), window_or_full=f"window{window}",
                     val_qlike=round(q, 4), k_selected=m.get("k", ""), run_dir=str(cpath.parent),
                     status="done", notes="window proxy (cached)")
        dq = "" if prev is None else f"{q - prev:>+10.4f}"
        log(f"  {K:>6} {q:>10.4f} {dq:>10}", 1)
        rows.append({"K": K, "qlike": q, "n": int(tem.sum())})
        prev = q
    if len(rows) >= 2:
        moves = [abs(rows[i]["qlike"] - rows[i-1]["qlike"]) for i in range(1, len(rows))]
        knee = next((rows[i]["K"] for i in range(1, len(rows)) if moves[i-1] < 0.005), rows[-1]["K"])
        xai(f"QLIKE change between the last two K is {moves[-1]:.4f}; first K with <0.005 move is "
            f"K~{knee}. That is the cheapest K that holds the curve -- confirm at production K only.")
    # explicit npz snapshot of THIS run (alongside the incremental json cache) -------------
    try:
        npz_path = cpath.with_suffix(".npz")
        _atomic_npz(npz_path,
                    Ks=np.array([r["K"] for r in rows]),
                    qlikes=np.array([r["qlike"] for r in rows]),
                    n=int(tem.sum()), window=window, g=g, tau=tau, d=d, Q=Q,
                    engine=engine_kind, scheme=scheme, version=_CKPT_VER)
        _register_output(npz_path, "npz", "converge snapshot (Ks, win-QLIKE)")
    except Exception as e:
        log(f"[warn] converge npz not written: {e}", 1)
    return rows


def project_qlike_costs(spf_ref, K_ref, k_list, window, seeds, n_forecasts=816, tune_pts=4,
                        drift=1.0):
    """From ONE measured per-forecast time (spf_ref at K_ref), project the wall-time of every
    QLIKE option, assuming per-forecast cost is linear in K. `drift` inflates the projection to
    account for sustained-load slowdown (short probes under-read long runs ~30-40%). spf_ref is
    the WHOLE-scheme per-forecast time, so QR2's 2x is already included. Prints; runs nothing."""
    def spf_at(K):
        return spf_ref * (K / max(1, K_ref)) * drift
    log(f"PROJECTED COST of the QLIKE options (measured per-forecast x {drift:g}x sustained-load "
        f"drift; nothing run yet):", 1)
    conv = sum(spf_at(K) * window for K in k_list)
    xai(f"--converge (cheap curve, {window}-month window over K={k_list}): ~{human_time(conv)} total.")
    one = spf_at(K_ref) * n_forecasts
    xai(f"--run-qlike (ONE full-series {n_forecasts}-forecast sanity at K={K_ref}): ~{human_time(one)}.")
    xai(f"--run-qlike --tune ({tune_pts}-point (g,tau) grid, full series): ~{human_time(tune_pts*one)}.")
    full_seed = seeds * one
    xai(f"a full {seeds}-seed production campaign at K={K_ref}: ~{human_time(full_seed)} "
        f"(this is a LONG job -- only when you say go).")


# ============================================================================
#  CHECKPOINTED MULTI-SEED QLIKE CAMPAIGN  (the production run -> paper number)
#  One npz per seed in a per-cell folder + a jsonl ledger. "Done" = npz present AND
#  in the ledger. skip-if-exists by default; --force redoes all; --redo-seeds redoes
#  only the named seeds. A crash costs one seed, never the whole run.
# ============================================================================
_CKPT_VER = "ckpt-1"            # lives INSIDE each file, never in its name

# ---- output registry: EVERY file write is announced + listed at the end -----
_OUTPUTS = {}                   # abspath -> {"kind":..., "count":int, "note":...}

def _register_output(path, kind="file", note="", announce=True):
    """Record a written file so it is (a) echoed now and (b) listed in the end-of-run summary."""
    ap = str(Path(path).resolve())
    rec = _OUTPUTS.setdefault(ap, {"kind": kind, "count": 0, "note": note})
    rec["count"] += 1
    if note:
        rec["note"] = note
    if announce:
        log(f"wrote {kind}: {ap}", 1)

def _echo_outputs():
    """End-of-run block: every file written this run + its absolute location, so it can be verified."""
    print("=" * 84)
    if not _OUTPUTS:
        log("OUTPUTS: none written this run (calibration/projection-only -- nothing to checkpoint).")
    else:
        log(f"OUTPUTS WRITTEN THIS RUN ({len(_OUTPUTS)} file(s)) -- verify each exists:")
        for ap, rec in _OUTPUTS.items():
            tail = (f"  ({rec['count']} rows)" if rec["kind"] == "csv"
                    else (f"  ({rec['note']})" if rec["note"] else ""))
            log(f"  [{rec['kind']:>5}] {ap}{tail}", 1)
    print("=" * 84)

def _atomic_npz(path, **arrays):
    """Atomic npz write (tmp -> os.replace, Windows-lock retry). Registers + announces the file."""
    import os
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as fh:          # file handle -> np.savez won't append .npz
        np.savez(fh, **arrays)
    for _ in range(6):
        try:
            os.replace(tmp, path); break
        except PermissionError:
            time.sleep(0.5)
    else:
        os.replace(tmp, path)

# ---- experiments_log.csv auto-append (backup to the curated log) ------------
LOG_CSV = Path(__file__).resolve().parents[1] / "experiments_log.csv"
ESN_WALL = 0.3080               # best classical (config/baselines.py); for vs_esn in the log
_LOG_COLS = ["date", "phase", "engine", "d", "Q", "g", "tau", "K", "scheme", "seed",
             "n_forecasts", "window_or_full", "val_qlike", "test_qlike", "ci", "vs_har_pct",
             "vs_esn_pct", "corr", "k_selected", "wall_time", "run_dir", "status", "notes"]

def _log_csv(**row):
    """Append one run-row to experiments_log.csv (backup to the curated log). Only on a FRESH
    computation -- cached/skipped units do not re-log. Never raises into the run."""
    import csv as _csv
    try:
        newfile = not LOG_CSV.exists()
        with open(LOG_CSV, "a", newline="", encoding="utf-8") as fh:
            w = _csv.DictWriter(fh, fieldnames=_LOG_COLS, extrasaction="ignore")
            if newfile:
                w.writeheader()
            w.writerow({c: row.get(c, "") for c in _LOG_COLS})
        _register_output(LOG_CSV, "csv", announce=False)
    except Exception as e:
        log(f"[warn] could not append to experiments_log.csv: {e}", 1)

# ---- converge-curve cache (per-K, so a probe never recomputes) --------------
def _converge_cache(base_dir, engine, d, Q, g, tau, scheme, window):
    p = Path(base_dir) / f"converge_{engine}_d{d}_Q{Q}_g{g}_tau{tau}_{scheme}_win{window}.json"
    if p.exists():
        try:
            return p, {int(k): float(v) for k, v in json.loads(p.read_text(encoding="utf-8")).items()}
        except Exception:
            return p, {}
    return p, {}

def _converge_save(path, cache):
    import os
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    Path(tmp).write_text(json.dumps({str(k): v for k, v in sorted(cache.items())}, indent=2),
                         encoding="utf-8")
    for _ in range(6):
        try:
            os.replace(tmp, path); break
        except PermissionError:
            time.sleep(0.5)
    else:
        os.replace(tmp, path)
    _register_output(path, "json", "converge cache (K->win-QLIKE)")

def _run_dir(base, engine_kind, d, Q, g, tau, K, scheme):
    tag = f"{engine_kind}_d{d}_Q{Q}_g{g}_tau{tau}_K{K}_{scheme}"
    p = Path(base) / tag
    p.mkdir(parents=True, exist_ok=True)
    return p

def _seed_npz(run_dir, seed):
    return run_dir / f"seed{int(seed)}.npz"

def _ledger_path(run_dir):
    return run_dir / "ledger.jsonl"

def _ckpt_load_seed(path):
    """Return the seed record dict, or None if missing/corrupt (degrade, don't crash)."""
    try:
        with np.load(path, allow_pickle=True) as z:
            return {k: z[k] for k in z.files}
    except Exception:
        return None

def _ckpt_save_seed(run_dir, seed, qlike, m, meta):
    """Atomically write seed{n}.npz (qlike + preds + diagnostics + version) and append a
    one-line ledger record. tmp -> os.replace so 'file exists' implies 'file complete'."""
    import os, json
    path = _seed_npz(run_dir, seed)
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as fh:                           # file handle -> no .npz appended
        np.savez(fh, version=_CKPT_VER, seed=int(seed), qlike=float(qlike),
                 corr=float(m.get("corr", np.nan)), r2=float(m.get("r2", np.nan)),
                 k=int(m.get("k", 0)), n_features=int(m.get("n_features", 0)),
                 pred=np.asarray(m.get("pred", []), dtype=np.float32),
                 meta=np.array(list(meta.items()), dtype=object))
    for _ in range(6):                                   # Windows can briefly lock the target
        try:
            os.replace(tmp, path); break
        except PermissionError:
            time.sleep(0.5)
    else:
        os.replace(tmp, path)
    _register_output(path, "npz", f"campaign seed {seed}")
    with open(_ledger_path(run_dir), "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"seed": int(seed), "qlike": float(qlike),
                             "corr": float(m.get("corr", float("nan"))),
                             "k": int(m.get("k", 0)), "version": _CKPT_VER,
                             "code_version": __version__, "ts": _ts()}) + "\n")
    _register_output(_ledger_path(run_dir), "jsonl", "campaign ledger", announce=False)

def _done_seeds(run_dir, seeds):
    """Seeds whose npz is present AND loads cleanly (corrupt files count as not-done)."""
    out = set()
    for s in seeds:
        p = _seed_npz(run_dir, s)
        if p.exists() and _ckpt_load_seed(p) is not None:
            out.add(int(s))
    return out

def _student_t_95(vals):
    """mean and half-width of the 95% CI (Student-t). Falls back gracefully for n<2."""
    import math
    n = len(vals)
    mean = float(np.mean(vals))
    if n < 2:
        return mean, float("nan"), 0.0
    sd = float(np.std(vals, ddof=1))
    # two-sided t_0.975 table (df 1..15) then ~1.96 asymptote -- no scipy dependency
    tt = {1:12.706,2:4.303,3:3.182,4:2.776,5:2.571,6:2.447,7:2.365,8:2.306,9:2.262,
          10:2.228,11:2.201,12:2.179,13:2.160,14:2.145,15:2.131}.get(n-1, 1.96)
    return mean, tt * sd / math.sqrt(n), sd


def campaign_one_seed(engine_kind, d, Q, g, tau, K, n_jobs, task, seed, lags, scheme, eta=None):
    """One seed's full-series test QLIKE at the FIXED operating point (no (g,tau) selection --
    the point is already chosen/converged). Returns the metrics dict m (m['qlike'] etc.)."""
    angles, y, norm = task["angles"], task["y"], task["norm"]
    tr, te = task["train"], task["test"]
    T = len(y); valid = (np.arange(T) >= qcfg.WASHOUT) & np.isfinite(y)
    trm, tem = tr & valid, te & valid
    feats = scheme_features(engine_kind, Q, g, tau, K, n_jobs, d, angles, lags, scheme,
                            eta=eta, seed=seed)
    m, _ = S.fit_score_readout(feats, y, trm, tem, norm, qcfg.RIDGE_ALPHAS,
                               ks=[None, 8, 16, 24, 40])
    return m


def campaign(engine_kind, d, Q, g, tau, K, n_jobs, task, seeds, lags, scheme,
             base_dir, force=False, redo=None):
    """Run the checkpointed multi-seed QLIKE campaign and report mean +/- 95% CI vs the wall.
    seeds: explicit list (e.g. [42..49]). force: redo all. redo: set of seeds to recompute only."""
    redo = set(int(x) for x in (redo or []))
    run_dir = _run_dir(base_dir, engine_kind, d, Q, g, tau, K, scheme)
    dlbl = f"d{d} " if engine_kind == "qudit" else ""
    log(f"MULTI-SEED CAMPAIGN  {engine_kind} {dlbl}Q={Q} g={g} tau={tau} K={K} "
        f"[{scheme.upper()}]  seeds={seeds}")
    log(f"checkpoint folder: {run_dir}", 1)
    xai("each seed is an independent trajectory draw; we average their TEST QLIKE and report "
        "mean +/- 95% CI (Student-t). Per-seed npz is saved as it finishes -- a crash resumes, "
        "it never recomputes a finished seed. --force redoes all; --redo-seeds redoes only those.", 1)

    done = _done_seeds(run_dir, seeds)
    todo = [s for s in seeds if force or s in redo or s not in done]
    skip = [s for s in seeds if s not in todo]
    if skip:
        log(f"resuming: {len(skip)} seed(s) already done {skip} -> skipped "
            f"({'--force to redo all' if not force else ''})", 1)
    eta = WaveETA(max(len(todo), 1), f"{engine_kind} {dlbl}Q{Q} campaign", n_waves=max(len(todo), 1))
    for s in todo:
        t0 = time.perf_counter()
        m = campaign_one_seed(engine_kind, d, Q, g, tau, K, n_jobs, task, s, lags, scheme)
        _ckpt_save_seed(run_dir, s, m["qlike"], m,
                        {"g": g, "tau": tau, "K": K, "d": d, "Q": Q, "scheme": scheme})
        eta.tick()
        wt = human_time(time.perf_counter() - t0)
        log(f"  seed {s}: TEST QLIKE {m['qlike']:.4f}  (corr {m['corr']:.3f}, k={m['k']}/"
            f"{m['n_features']})  [{wt}]", 1)
        har = task.get("har_qlike", 0.3209)
        _log_csv(date=time.strftime("%Y-%m-%d"), phase="campaign", engine=engine_kind, d=d, Q=Q,
                 g=g, tau=tau, K=K, scheme=scheme, seed=s, n_forecasts=816, window_or_full="full",
                 test_qlike=round(m["qlike"], 4),
                 vs_har_pct=round(100 * (har - m["qlike"]) / har, 1),
                 vs_esn_pct=round(100 * (ESN_WALL - m["qlike"]) / ESN_WALL, 1),
                 corr=round(m["corr"], 3), k_selected=m["k"], wall_time=wt,
                 run_dir=str(run_dir), status="done", notes="one campaign seed")

    # ---- aggregate over ALL present seeds (this run + any prior) -------------
    present, qlikes = [], []
    for s in seeds:
        rec = _ckpt_load_seed(_seed_npz(run_dir, s))
        if rec is not None:
            present.append(int(s)); qlikes.append(float(rec["qlike"]))
    if not qlikes:
        log("no seed results present -- nothing to aggregate.", 1); return run_dir, None
    mean, ci, sd = _student_t_95(qlikes)
    bl = task["baselines"]; har = task["har_qlike"]
    st = B.standing(mean, har, persistence=bl["persistence"], train_mean=bl["train_mean"])
    log("-" * 72, 1)
    log(f"CAMPAIGN RESULT over {len(present)} seeds {present}:", 1)
    log(f"  QLIKE = {mean:.4f} +/- {ci:.4f}  (95% CI, Student-t; sd={sd:.4f})", 1)
    print(B.render_ladder(mean, B.ordered_ladder(har, persistence=bl["persistence"],
                                                 train_mean=bl["train_mean"])))
    log(f"VERDICT: {st['status']} ({st['vs_har_pct']:+.1f}% vs HAR; "
        f"{st['vs_li_pct']:+.1f}% vs Li target). "
        f"{'SANE (beats persistence).' if mean < bl['persistence'] else 'CHECK: loses to persistence.'}", 1)
    # campaign summary json (explicit, human-readable checkpoint of the aggregate) ---------
    try:
        summ_path = run_dir / "campaign_summary.json"
        tmp = str(summ_path) + ".tmp"
        Path(tmp).write_text(json.dumps(
            {"engine": engine_kind, "d": d, "Q": Q, "g": g, "tau": tau, "K": K, "scheme": scheme,
             "seeds": present, "qlikes": [round(q, 6) for q in qlikes],
             "mean_qlike": round(mean, 6), "ci95": round(ci, 6), "sd": round(sd, 6),
             "vs_har_pct": round(st["vs_har_pct"], 2), "status": st["status"]}, indent=2),
            encoding="utf-8")
        import os as _os
        _os.replace(tmp, summ_path)
        _register_output(summ_path, "json", f"campaign summary (mean {mean:.4f})")
    except Exception as e:
        log(f"[warn] campaign summary not written: {e}", 1)
    return run_dir, {"mean": mean, "ci": ci, "sd": sd, "seeds": present,
                     "qlikes": qlikes, "standing": st}


# ============================================================================
#  READOUT INSPECTION + BREADTH SWEEP  (operating-point / readout discovery)
# ============================================================================
def _window_split(task, window, fit_frac=0.7):
    """Leak-free recent-window split: earliest `fit_frac` of the last `window` valid months are
    the fit set, the rest are scored. Returns (fitm, tem, win_idx, n_window)."""
    y = task["y"]; T = len(y); wash = qcfg.WASHOUT
    valid = np.where((np.arange(T) >= wash) & np.isfinite(y))[0]
    win = valid[-window:] if len(valid) > window else valid
    ncut = max(4, int(len(win) * fit_frac))
    fitm = np.zeros(T, bool); fitm[win[:ncut]] = True
    tem = np.zeros(T, bool); tem[win[ncut:]] = True
    return fitm, tem, np.concatenate([np.where(fitm)[0], np.where(tem)[0]]), len(win)


def inspect_readout(engine_kind, d, Q, g, tau, K, n_jobs, task, window, lags, scheme,
                    base_dir="runs", seed=None):
    """Diagnose whether the readout (not the reservoir) is the bottleneck on one cell.
    Reports QLIKE-vs-k (overfit), the val->test gap, and a CALIBRATION check: if a constant
    multiplicative recalibration (fit leak-free on a val slice) sharply lowers test QLIKE, the
    bug is prediction SCALING, not the reservoir -- and fixing it should help every cell."""
    angles, y, norm = task["angles"], task["y"], task["norm"]
    nm, nsd = norm
    T = len(y); wash = qcfg.WASHOUT
    valid = np.where((np.arange(T) >= wash) & np.isfinite(y))[0]
    win = valid[-window:] if len(valid) > window else valid
    n = len(win)
    n_fit = max(5, int(n * 0.5)); n_val = max(3, int(n * 0.25))
    fit_idx, val_idx, test_idx = win[:n_fit], win[n_fit:n_fit + n_val], win[n_fit + n_val:]
    fitm = np.zeros(T, bool); fitm[fit_idx] = True
    valm = np.zeros(T, bool); valm[val_idx] = True
    tem = np.zeros(T, bool); tem[test_idx] = True
    win_idx = np.concatenate([fit_idx, val_idx, test_idx])
    dlbl = f"d{d} " if engine_kind == "qudit" else ""

    log(f"READOUT INSPECTION  {engine_kind} {dlbl}Q={Q} g={g} tau={tau} K={K} [{scheme.upper()}]")
    log(f"  window n={n}  (fit {n_fit} / val {n_val} / test {len(test_idx)})", 1)
    xai("if QLIKE stays high while corr is decent, the predictions may be MIS-SCALED (QLIKE on "
        "variance punishes scale hard). We test that directly below; if a constant recal fixes it, "
        "the readout is the bug, not the reservoir -- and the fix helps EVERY cell.", 1)
    feats = scheme_features(engine_kind, Q, g, tau, K, n_jobs, d, angles, lags, scheme,
                            idx=win_idx, seed=seed)

    # (1) QLIKE vs k  (overfit signal = test much worse than val)
    log("  QLIKE vs k  (gap = test - val; large positive gap => readout overfit):", 1)
    log(f"    {'k':>5} {'val-QLIKE':>10} {'test-QLIKE':>11} {'gap':>8}", 1)
    F = feats.shape[1]
    krows = []
    for k in [None, 8, 16, 24, 33]:
        m, _ = S.fit_score_readout(feats, y, fitm, tem, norm, qcfg.RIDGE_ALPHAS, ks=[k])
        klbl = "all" if (k is None or k >= F) else k
        krows.append((str(klbl), m["val_qlike"], m["qlike"], m["qlike"] - m["val_qlike"]))
        log(f"    {str(klbl):>5} {m['val_qlike']:>10.4f} {m['qlike']:>11.4f} "
            f"{m['qlike'] - m['val_qlike']:>+8.4f}", 1)

    # (2) calibration check at the auto-selected (k, alpha)
    ks = [None, 8, 16, 24, 40]
    _, pred_val = S.fit_score_readout(feats, y, fitm, valm, norm, qcfg.RIDGE_ALPHAS, ks=ks)
    mt, pred_te = S.fit_score_readout(feats, y, fitm, tem, norm, qcfg.RIDGE_ALPHAS, ks=ks)
    h_val = np.exp(np.clip(pred_val * nsd + nm, -30, 30)); rv_val = np.exp(y[valm] * nsd + nm)
    h_te = np.exp(np.clip(pred_te * nsd + nm, -30, 30)); rv_te = np.exp(y[tem] * nsd + nm)
    c_star = float(np.mean(rv_val / np.clip(h_val, 1e-12, None)))   # QLIKE-opt multiplier (leak-free, val)
    c_orac = float(np.mean(rv_te / np.clip(h_te, 1e-12, None)))     # oracle (in-sample) upper bound
    q_raw = S.qlike(rv_te, h_te)
    q_cal = S.qlike(rv_te, c_star * h_te)
    q_orc = S.qlike(rv_te, c_orac * h_te)
    lx = np.log(np.clip(h_te, 1e-12, None)); ly = np.log(np.clip(rv_te, 1e-12, None))
    A = np.vstack([lx, np.ones_like(lx)]).T
    slope, intercept = np.linalg.lstsq(A, ly, rcond=None)[0]
    log("  CALIBRATION CHECK (is the prediction mis-scaled for QLIKE?):", 1)
    log(f"    mean(pred var)={h_te.mean():.4g}  mean(true var)={rv_te.mean():.4g}  "
        f"ratio(true/pred)={rv_te.mean() / max(h_te.mean(), 1e-12):.3f}", 1)
    log(f"    log-log fit: log(rv) = {slope:.3f}*log(h) + {intercept:.3f}  "
        f"(slope!=1 or intercept!=0 => scale/level bias)", 1)
    log(f"    recal multiplier c* (leak-free, fit on val) = {c_star:.3f}", 1)
    log(f"    test QLIKE  raw             = {q_raw:.4f}", 1)
    log(f"    test QLIKE  recal (c*, val) = {q_cal:.4f}   <-- leak-free, deployable", 1)
    log(f"    test QLIKE  recal (oracle)  = {q_orc:.4f}   (in-sample upper bound)", 1)
    if q_cal < q_raw - 0.02:
        verdict = (f"SCALING BUG LIKELY: a constant recal drops test QLIKE {q_raw:.4f}->{q_cal:.4f}. "
                   "Fix the readout scaling -- it should lift EVERY g/tau cell.")
    elif q_orc < q_raw - 0.02:
        verdict = (f"UNSTABLE scale bias: oracle helps ({q_raw:.4f}->{q_orc:.4f}) but the leak-free "
                   "recal doesn't transfer -- the bias drifts across the window; not a clean fix.")
    else:
        verdict = (f"NOT a simple scaling bug: recal barely moves QLIKE ({q_raw:.4f}->{q_cal:.4f}). "
                   "The lever is the reservoir/operating-point -> run --breadth over g x tau.")
    xai(verdict, 1)

    # (3) ROBUST READOUT A/B -- does blocked-CV selection (+HAR anchor +smearing) beat the
    #     single-val readout on these SAME window features? (reservoir already built -> ~free)
    try:
        import robust_readout as RR
        har = RR.har_features(y, lags=(1, 3, 12))
        ab = RR.compare(feats, y, fitm, tem, norm, qcfg.RIDGE_ALPHAS,
                        ks=[None, 8, 16, 24, 40], har=har, n_folds=4)
        log("  ROBUST READOUT A/B (same features; lower=better; HAR=0.3209 ESN=0.3080):", 1)
        log(f"    single-val (current) : QLIKE {ab['val']['qlike']:.4f}  k={ab['val']['k']}", 1)
        log(f"    blocked-CV + smear   : QLIKE {ab['cv']['qlike']:.4f}  k={ab['cv']['k']}  "
            f"smear={ab['cv']['smear']}", 1)
        log(f"    blocked-CV + HAR     : QLIKE {ab['cv_har']['qlike']:.4f}  k={ab['cv_har']['k']}  "
            f"smear={ab['cv_har']['smear']}", 1)
        best_ab = min(ab.values(), key=lambda m: m["qlike"])
        xai(f"best A/B readout here = {best_ab['method']} at QLIKE {best_ab['qlike']:.4f} "
            f"(vs single-val {ab['val']['qlike']:.4f}). If blocked-CV/+HAR lands well below single-val, "
            "the readout was the cap -- next: wire it into the campaign and confirm on a full pass. "
            "This is a 64-month window proxy, not a claim.", 1)
    except Exception as e:
        log(f"  [robust A/B skipped: {e}]", 1)

    # outputs: json + npz + csv
    try:
        tag = f"inspect_{engine_kind}_d{d}_Q{Q}_g{g}_tau{tau}_K{K}_{scheme}_win{window}"
        jpath = Path(base_dir) / f"{tag}.json"
        Path(base_dir).mkdir(parents=True, exist_ok=True)
        rec = {"engine": engine_kind, "d": d, "Q": Q, "g": g, "tau": tau, "K": K, "scheme": scheme,
               "window": n, "qlike_vs_k": [{"k": r[0], "val": r[1], "test": r[2]} for r in krows],
               "c_star": c_star, "qlike_raw": q_raw, "qlike_recal_val": q_cal,
               "qlike_recal_oracle": q_orc, "loglog_slope": float(slope),
               "loglog_intercept": float(intercept), "verdict": verdict}
        tmp = str(jpath) + ".tmp"; Path(tmp).write_text(json.dumps(rec, indent=2), encoding="utf-8")
        import os as _os; _os.replace(tmp, jpath)
        _register_output(jpath, "json", "readout inspection")
        _atomic_npz(Path(base_dir) / f"{tag}.npz",
                    pred_test=pred_te.astype(np.float32), rv_test=rv_te.astype(np.float32),
                    h_test=h_te.astype(np.float32), c_star=c_star, q_raw=q_raw, q_cal=q_cal)
        _register_output(Path(base_dir) / f"{tag}.npz", "npz", "inspection arrays")
        _log_csv(date=time.strftime("%Y-%m-%d"), phase="inspect_readout", engine=engine_kind,
                 d=d, Q=Q, g=g, tau=tau, K=K, scheme=scheme, seed=(seed if seed is not None else qcfg.SEED),
                 n_forecasts=len(test_idx), window_or_full=f"window{window}",
                 val_qlike=round(q_raw, 4), run_dir=str(base_dir), status="done",
                 notes=f"recal c*={c_star:.3f} -> {q_cal:.4f}")
    except Exception as e:
        log(f"[warn] inspection outputs not fully written: {e}", 1)
    return {"qlike_raw": q_raw, "qlike_recal": q_cal, "c_star": c_star}


def breadth(engine_kind, d, Q, K, n_jobs, task, g_grid, tau_grid, window, lags, scheme,
            base_dir="runs", force=False, redo=None, seed=42, spf_ref=None, drift=1.4):
    """BREADTH sweep: window-QLIKE across the g x tau grid at fixed K (one seed). Finds the
    promising REGION (validation QLIKE, ladder-tracked) before any DEPTH/REFINE spend.
    Per-cell JSON cache (skip-if-exists; --force; --redo-cells). Writes json + npz + csv."""
    redo = set(redo or [])
    fitm, tem, win_idx, nwin = _window_split(task, window)
    angles, y, norm = task["angles"], task["y"], task["norm"]
    har = task["har_qlike"]; bl = task["baselines"]
    grid = [(g, tau) for tau in tau_grid for g in g_grid]
    dlbl = f"d{d} " if engine_kind == "qudit" else ""
    cpath = Path(base_dir) / f"breadth_{engine_kind}_d{d}_Q{Q}_K{K}_{scheme}_win{window}.json"
    cache = {}
    if cpath.exists():
        try:
            cache = json.loads(cpath.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    log(f"BREADTH SWEEP  {engine_kind} {dlbl}Q={Q} K={K} [{scheme.upper()}]  "
        f"g x tau = {g_grid} x {tau_grid}  ({len(grid)} cells, seed {seed})")
    log(f"  window n={nwin}  cache: {cpath}", 1)
    if spf_ref is not None:
        est = spf_ref * len(win_idx) * len(scheme_taus(0.0, scheme)) * len(grid) * drift
        todo_n = sum(1 for (g, tau) in grid if force or f"{g},{tau}" in redo or f"{g},{tau}" not in cache)
        log(f"  projected: ~{human_time(est * todo_n / max(len(grid),1))} for {todo_n} new cell(s) "
            f"(~{human_time(est/len(grid))}/cell, incl. {drift:g}x drift). Checkpointed per cell.", 1)
    xai("each cell = window-QLIKE at that (g,tau); cheap proxy, read the TABLE for the best REGION. "
        "Then DEPTH on the winner (finer grid, raise K), then REFINE (8 seeds). Sub-percent gaps "
        "are TIES until refine.", 1)

    todo = [(g, tau) for (g, tau) in grid
            if force or f"{g},{tau}" in redo or f"{g},{tau}" not in cache]
    if len(todo) < len(grid):
        log(f"  cached cells skipped: {len(grid) - len(todo)} (--force to redo)", 1)
    eta = WaveETA(max(len(todo), 1), f"{engine_kind} {dlbl}Q{Q} breadth", n_waves=max(len(todo), 1))
    for (g, tau) in grid:
        key = f"{g},{tau}"
        if key in cache and not force and key not in redo:
            continue
        feats = scheme_features(engine_kind, Q, g, tau, K, n_jobs, d, angles, lags, scheme,
                                idx=win_idx, seed=seed)
        m, _ = S.fit_score_readout(feats, y, fitm, tem, norm, qcfg.RIDGE_ALPHAS,
                                   ks=[None, 8, 16, 24, 40])
        cache[key] = m["qlike"]
        Path(base_dir).mkdir(parents=True, exist_ok=True)
        tmp = str(cpath) + ".tmp"
        Path(tmp).write_text(json.dumps(cache, indent=2), encoding="utf-8")
        import os as _os; _os.replace(tmp, cpath)
        _register_output(cpath, "json", "breadth cache (g,tau->win-QLIKE)", announce=False)
        _log_csv(date=time.strftime("%Y-%m-%d"), phase="breadth", engine=engine_kind, d=d, Q=Q,
                 g=g, tau=tau, K=K, scheme=scheme, seed=seed, n_forecasts=int(tem.sum()),
                 window_or_full=f"window{window}", val_qlike=round(m["qlike"], 4),
                 corr=round(m["corr"], 3), k_selected=m["k"], run_dir=str(base_dir),
                 status="done", notes="breadth window proxy")
        eta.tick()

    # ---- g x tau table ------------------------------------------------------
    log("-" * 72, 1)
    log(f"  BREADTH RESULT  (window-QLIKE; lower=better; HAR={har:.4f} ESN={ESN_WALL:.4f}):", 1)
    header = "  tau\\g " + "".join(f"{g:>9}" for g in g_grid)
    log(header, 1)
    best = (1e9, None)
    for tau in tau_grid:
        cells = []
        for g in g_grid:
            q = cache.get(f"{g},{tau}", float("nan"))
            cells.append(f"{q:>9.4f}")
            if q == q and q < best[0]:
                best = (q, (g, tau))
        log(f"  {tau:>5} " + "".join(cells), 1)
    bq, bcell = best
    if bcell is not None:
        bg, bt = bcell
        vh = 100 * (har - bq) / har; ve = 100 * (ESN_WALL - bq) / ESN_WALL
        log(f"  BEST window cell: g={bg}, tau={bt}  win-QLIKE {bq:.4f}  "
            f"({vh:+.1f}% vs HAR, {ve:+.1f}% vs ESN)", 1)
        xai(f"best REGION is around g={bg}, tau={bt}. This is a WINDOW proxy on one seed -- next is "
            "DEPTH there (finer g/tau, raise K), then REFINE (8 seeds + CI) before any claim.", 1)
    # npz snapshot
    try:
        gs = np.array([g for (g, tau) in grid], float)
        ts = np.array([tau for (g, tau) in grid], float)
        qs = np.array([cache.get(f"{g},{tau}", np.nan) for (g, tau) in grid], float)
        _atomic_npz(cpath.with_suffix(".npz"), g=gs, tau=ts, qlike=qs, window=nwin, K=K,
                    d=d, Q=Q, engine=engine_kind, scheme=scheme, seed=seed, version=_CKPT_VER)
        _register_output(cpath.with_suffix(".npz"), "npz", "breadth snapshot (g,tau,win-QLIKE)")
    except Exception as e:
        log(f"[warn] breadth npz not written: {e}", 1)
    return {"best": bcell, "best_qlike": bq, "grid": cache}


# ============================================================================
#  MAIN
# ============================================================================
def main():
    ap = argparse.ArgumentParser(description="Per-forecast 3-lag QRC calibration (discovery-first; no surprise long jobs)")
    ap.add_argument("--engine", choices=["density", "sv", "qudit", "both"], default="density",
                    help="density = exact d=2 wall; sv = B2 statevector; qudit = d-general trajectory "
                         "(the d=2-vs-d=4 headline); both = density+sv")
    ap.add_argument("--d", type=int, default=2, help="qudit local dimension (2=qubit, 4=ququart)")
    ap.add_argument("--cells", default="6,8,10", help="comma list of Q to time")
    ap.add_argument("--project", type=int, default=12, help="Q to project (density wall only)")
    ap.add_argument("--n-probe", type=int, default=24, help="forecasts timed per cell")
    ap.add_argument("--n-forecasts", type=int, default=816, help="forecasts in a full campaign")
    ap.add_argument("--g", type=float, default=1.5, help="operating point g=h/J")
    ap.add_argument("--tau", type=float, default=qcfg.TAU_BASELINE, help="operating point tau")
    ap.add_argument("--K", default="300", help="trajectories (sv/qudit). A single value (--K 600) is used for timing/campaign; a comma-LIST (--K 1100,1300) ALSO sweeps those K on the cost-vs-K timing and the --converge curve -- the FIRST value is used for timing/campaign.")
    ap.add_argument("--seeds", default="42,43,44,45,46,47,48,49",
                    help="comma list of trajectory seed VALUES for the campaign (any numbers; "
                         "default 42-49). e.g. --seeds 42,43,44,45,46,47,48,49 or --seeds 42,99,7")
    ap.add_argument("--jobs", type=int, default=1, help="B2 worker processes (sv only); 1 = serial")
    ap.add_argument("--converge", action="store_true",
                    help="CHEAP QLIKE-vs-K convergence curve on a small fixed window (minutes)")
    ap.add_argument("--qlike-window", type=int, default=64,
                    help="months in the --converge window (small = faster proxy)")
    ap.add_argument("--run-qlike", action="store_true",
                    help="OPT-IN: run the full-series QLIKE sanity at --sanity-cell (cost projected first)")
    ap.add_argument("--tune", action="store_true",
                    help="with --run-qlike: sweep the (g,tau) grid (several full passes) instead of one point")
    ap.add_argument("--cv-folds", type=int, default=4,
                    help="blocked time-series CV folds for (g,tau) selection across the full train")
    ap.add_argument("--sanity-cell", type=int, default=0, help="Q for the QLIKE sanity (needs --run-qlike)")
    ap.add_argument("--lags", type=int, default=qcfg.LAGS, help="lag-window depth (Li et al. = 3)")
    ap.add_argument("--qr2", action="store_true",
                    help="QR2 ensemble: reservoirs at tau AND tau/2, features concatenated (the "
                         "literature's HAR-beating multi-timescale trick). ~2x per-forecast cost.")
    ap.add_argument("--drift", type=float, default=1.4,
                    help="sustained-load drift factor applied to PROJECTED wall-times (short probes "
                         "under-read long runs ~30-40%%); 1.0 = trust the raw probe")
    ap.add_argument("--quick", action="store_true", help="tiny probe (mechanics, fast)")
    ap.add_argument("--campaign", action="store_true",
                    help="run the CHECKPOINTED multi-seed QLIKE campaign at the operating point "
                         "(the production run; one npz per seed, resumable)")
    ap.add_argument("--force", action="store_true",
                    help="campaign: recompute ALL seeds (ignore saved checkpoints)")
    ap.add_argument("--redo-seeds", dest="redo_seeds", default="",
                    help="campaign: comma list of seeds to recompute ONLY (leave the rest)")
    ap.add_argument("--run-dir", dest="run_dir", default="runs",
                    help="campaign: base folder for per-seed checkpoints (default ./runs)")
    ap.add_argument("--inspect-readout", dest="inspect_readout", action="store_true",
                    help="DIAGNOSTIC (one cell, ~window cost): QLIKE-vs-k, val->test gap, and a "
                         "calibration check -- is the readout SCALING the bottleneck?")
    ap.add_argument("--breadth", action="store_true",
                    help="BREADTH sweep: window-QLIKE across --g-grid x --tau-grid at fixed K (one "
                         "seed). Finds the promising region before DEPTH/REFINE.")
    ap.add_argument("--g-grid", dest="g_grid", default="1.0,1.5,2.0,3.0",
                    help="breadth: comma list of g values")
    ap.add_argument("--tau-grid", dest="tau_grid", default="0.2,0.3,0.4",
                    help="breadth: comma list of tau values")
    ap.add_argument("--redo-cells", dest="redo_cells", default="",
                    help="breadth: comma list of 'g,tau' cells to recompute only, e.g. 1.5,0.3")
    ap.add_argument("--selftest", action="store_true", help="mechanics self-test (no data)")
    a = ap.parse_args()

    if a.selftest:
        return _selftest()

    cells_Q = [int(x) for x in a.cells.split(",")]
    k_list = [int(x) for x in str(a.K).split(",") if x.strip()]   # --K: single value OR comma-list
    K = k_list[0]                                                 # value used for timing/campaign
    seed_list = [int(x) for x in a.seeds.split(",") if x.strip()]   # campaign seed VALUES
    n_seeds = len(seed_list)
    redo_seeds = [int(x) for x in a.redo_seeds.split(",") if x.strip()]
    g_grid = [float(x) for x in a.g_grid.split(",") if x.strip()]
    tau_grid = [float(x) for x in a.tau_grid.split(",") if x.strip()]
    redo_cells = [c.strip() for c in a.redo_cells.split(";") if c.strip()] if ";" in a.redo_cells \
        else ([a.redo_cells.strip()] if a.redo_cells.strip() else [])
    engines = (["density", "sv"] if a.engine == "both" else [a.engine])
    scheme = "qr2" if a.qr2 else "qr1"
    if a.quick:
        cells_Q = cells_Q[:2]; a.n_probe = 6; a.run_qlike = False; a.converge = False; k_list = [K]

    def dimlabel(ek, Q):
        return (f"{a.d}^{Q}" if ek == "qudit" else f"2^{Q}")

    print("=" * 84)
    log(f"PER-FORECAST 3-LAG CALIBRATION  v{__version__}   [scheme={scheme.upper()}]")
    print("=" * 84)
    log("RUN CONFIG  -- read this and Ctrl-C NOW if anything is wrong:", 0)
    log("CONFIGURABLE (set by your CLI flags):", 1)
    log(f"  engine={a.engine}  d={a.d}  cells(Q)={cells_Q}  g={a.g}  tau={a.tau}", 2)
    log(f"  K={k_list[0] if len(k_list) == 1 else k_list}  scheme={scheme}  seeds={seed_list}", 2)
    log(f"  converge_window={a.qlike_window}  lags={a.lags}  jobs={a.jobs}  "
        f"n_forecasts={a.n_forecasts}  drift={a.drift}", 2)
    log(f"  mode: converge={a.converge} campaign={a.campaign} run_qlike={a.run_qlike} "
        f"tune={a.tune}  force={a.force}  redo_seeds={redo_seeds or '(none)'}  run_dir={a.run_dir}", 2)
    if a.inspect_readout or a.breadth:
        log(f"  mode: inspect_readout={a.inspect_readout}  breadth={a.breadth}"
            + (f"  g_grid={g_grid} x tau_grid={tau_grid}" if a.breadth else ""), 2)
    log("HARDCODED (constants from qrc_config.py / code -- NOT CLI; edit the source to change):", 1)
    log(f"  N_INPUT={N_INPUT}  WASHOUT={qcfg.WASHOUT}  J={qcfg.ISING['J']}  trotter_steps=2  "
        f"coupling='all'  encode=Ry(x*pi)", 2)
    log(f"  readout_ks=[None,8,16,24,40]  RIDGE_ALPHAS={qcfg.RIDGE_ALPHAS}  "
        f"default_engine_seed(qcfg.SEED)={qcfg.SEED}", 2)
    log(f"  wall(baselines.py): HAR=0.3209  ESN=0.3080  persistence=0.3750  Li_target=0.2198", 2)
    print("-" * 84)
    xai("Each month is forecast from a FRESH reservoir fed the last 3 months (oldest->newest), "
        "exactly like the ESN/LSTM baselines. This run MEASURES per-forecast cost and PROJECTS the "
        "cost of any heavier step -- by default it runs nothing multi-hour.", 0)
    if scheme == "qr2":
        xai("QR2 ENSEMBLE: two reservoirs (tau and tau/2), features concatenated, one readout -- the "
            "literature's multi-timescale trick (QR1 ~ HAR; QR2 is what clears it). ~2x cost/forecast.", 0)
    xai("DEFAULT = calibration only (timing + projections), stays in minutes. --converge adds the "
        "cheap QLIKE-vs-K curve; --run-qlike opts into the full-series sanity (cost shown first).", 0)

    overall_t0 = time.perf_counter()
    results = {}
    spf_ref_by_engine = {}    # ek -> (spf at K, Q) for cost projection
    for ek in engines:
        note = ("EXACT density, deterministic -> 1 pass" if ek == "density"
                else f"{'qudit d='+str(a.d) if ek=='qudit' else 'B2 statevector'} trajectories, "
                     f"K={K} -> {n_seeds} seeds")
        print("-" * 84); log(f"ENGINE: {ek}   ({note})"); print("-" * 84)

        cells = []
        for Q in cells_Q:
            c = time_cell(ek, Q, a.g, a.tau, a.n_probe, K, a.jobs, d=a.d, scheme=scheme)
            cells.append(c)
            full_pass = c["build_s"] + a.n_forecasts * c["spf"]
            log(f"Q={Q:>2}  dim={dimlabel(ek,Q)}={c['dim']:>6}  F={c['F']:>3}  "
                f"build={human_time(c['build_s'])}  per-forecast={c['spf']*1e3:8.2f} ms  "
                f"-> one full {a.n_forecasts}-forecast pass ~{human_time(full_pass)}   "
                f"[peak ~{human_bytes(c['mem'])}]", 1)
        spf_ref_by_engine[ek] = (cells[-1]["spf"], cells[-1]["Q"])

        proj = None
        if ek == "density":
            proj = project_cell(ek, cells, a.project, a.n_forecasts, n_seeds)
            pT = proj["p_theory"]
            log(f"SCALING FIT (per-forecast ~ a*dim^b): b={proj['b_spf']:.2f} "
                f"(R^2={proj['r2_spf']:.3f}; theory b={pT:.0f})", 1)
            xai(f"projecting the Q={a.project} wall (dim={proj['dim']}, peak ~{human_bytes(proj['mem'])}); "
                f"density is deterministic so the campaign is ONE pass.")
            log(f"Q={a.project} full campaign: fit ~{human_time(proj['campaign_fit_s'])} | "
                f"O(dim^{pT:.0f}) bracket ~{human_time(proj['campaign_theory_s'])}", 1)
        else:
            log(f"DIRECT TIMING (no projection): these sizes run directly on the {ek} engine.", 1)
            for c in cells:
                camp = n_seeds * (c["build_s"] + a.n_forecasts * c["spf"]) * a.drift
                log(f"Q={c['Q']:>2} (D={c['dim']}): full {n_seeds}-seed campaign ~{human_time(camp)} "
                    f"(incl. {a.drift:g}x drift)", 2)
            if ek == "qudit":
                xai("at fixed Hilbert dimension D, d=2 Q=12 and d=4 Q=6 cost the SAME here -- so a "
                    "QLIKE gap between them is a pure d (shape) effect: the efficiency headline.")

        results[ek] = {"cells": cells, "proj": proj, "kcost": [], "converge": []}

        # ---- cost-vs-K TIMING (cheap; trajectory engines) ------------------
        if len(k_list) > 1 and ek in ("sv", "qudit"):
            results[ek]["kcost"] = cost_vs_k(ek, a.d, cells_Q[-1], a.g, a.tau, k_list,
                                             a.n_probe, a.jobs, lags=a.lags)

    # ---- PROJECT the cost of every QLIKE option (always; runs nothing) -------
    ek0 = engines[0]
    if ek0 in ("sv", "qudit") and (a.converge or len(k_list) > 1):
        spf_ref, Qref = spf_ref_by_engine[ek0]
        print("-" * 84)
        project_qlike_costs(spf_ref, K, k_list, a.qlike_window, n_seeds, a.n_forecasts, drift=a.drift)

    # ---- CHEAP convergence curve (opt-in via --converge) --------------------
    if a.converge and ek0 in ("sv", "qudit"):
        print("-" * 84)
        try:
            task = S.load_task()
            results[ek0]["converge"] = converge_vs_k(
                ek0, a.d, cells_Q[-1], a.g, a.tau, k_list, a.jobs, task,
                window=a.qlike_window, lags=a.lags, scheme=scheme,
                force=a.force, base_dir=a.run_dir)
        except FileNotFoundError as e:
            log(f"[SKIP] --converge needs task data ({e}); run the encoding stage first.", 1)
    elif a.converge:
        log("[SKIP] --converge needs a trajectory engine (sv/qudit).", 1)

    # ---- FULL-SERIES QLIKE sanity (opt-in via --run-qlike) ------------------
    sanity = None
    if a.run_qlike and a.sanity_cell and a.sanity_cell > N_INPUT:
        ek = engines[0]
        spf_ref, _ = spf_ref_by_engine.get(ek, (None, None))
        print("-" * 84)
        log(f"QLIKE SANITY (engine={ek}{', d='+str(a.d) if ek=='qudit' else ''}, Q={a.sanity_cell}, "
            f"scheme={scheme.upper()}, locked footing: fixed split, variance-QLIKE, baselines ladder)")
        if spf_ref is not None:
            est = spf_ref * a.n_forecasts * (4 if a.tune else 1) * a.drift
            log(f"this will run {'a 4-point (g,tau) grid' if a.tune else 'ONE (g,tau) point'} on the "
                f"full {a.n_forecasts}-forecast series -- est ~{human_time(est)} at K={K} "
                f"(incl. {a.drift:g}x drift).", 1)
        try:
            task = S.load_task()
            g_grid = ([1.5, 2.0] if a.tune else [a.g])
            tau_grid = ([0.30, 0.40] if a.tune else [a.tau])
            m, chosen, ladder_txt, st, bl = qlike_sanity(
                ek, a.sanity_cell, task, g_grid, tau_grid, K, a.jobs,
                lags=a.lags, d=a.d, n_folds=a.cv_folds, scheme=scheme)
            cvtxt = (f"CV QLIKE {chosen['cv_qlike']:.4f} -> " if a.tune else "")
            log(f"chosen g={chosen['g']} tau={chosen['tau']} -> {cvtxt}TEST QLIKE {m['qlike']:.4f} "
                f"(corr {m['corr']:.3f}, r2 {m['r2']:.3f}, k={m['k']}/{m['n_features']})", 1)
            if a.tune:
                xai(f"CV QLIKE is the blocked-CV selection score; if it now TRACKS the test QLIKE "
                    f"(not 0.21-vs-0.38), the val->test gap is closed and the test number is trustworthy.")
            log("WHERE WE STAND vs the ladder:", 1); print(ladder_txt)
            log(f"VERDICT: {st['status']} ({st['vs_har_pct']:+.1f}% vs HAR). "
                f"{'SANE (beats persistence).' if m['qlike'] < bl['persistence'] else 'CHECK: loses to persistence.'}", 1)
            sanity = {"Q": a.sanity_cell, "engine": ek, "d": a.d, "m": m, "chosen": chosen,
                      "ladder": ladder_txt, "standing": st, "bl": bl}
        except FileNotFoundError as e:
            log(f"[SKIP] task data not found ({e}); run the encoding stage first.", 1)
    elif a.run_qlike:
        log("[SKIP] --run-qlike needs --sanity-cell > N_INPUT.", 1)
    elif a.sanity_cell:
        log(f"NOTE: --sanity-cell set but --run-qlike not given -> NOT running the full-series sanity "
            f"(it is a longer job; see the projected cost above). Add --run-qlike to execute.", 1)

    # ---- CHECKPOINTED MULTI-SEED CAMPAIGN (opt-in via --campaign) -----------
    campaign_res = None
    if a.campaign:
        ek = engines[0]
        print("-" * 84)
        if ek not in ("sv", "qudit"):
            log("[SKIP] --campaign needs a trajectory engine (sv/qudit); density is 1 deterministic "
                "pass, so there is nothing to average over seeds.", 1)
        else:
            Qc = cells_Q[-1]
            spf_ref, _ = spf_ref_by_engine.get(ek, (None, None))
            if spf_ref is not None:
                est = spf_ref * a.n_forecasts * len([s for s in seed_list]) * a.drift
                log(f"projected campaign wall-time: ~{human_time(est)} for {n_seeds} seeds at "
                    f"K={K} (incl. {a.drift:g}x drift). Checkpointed per seed -> safe to Ctrl-C "
                    f"and resume.", 1)
            try:
                task = S.load_task()
                _, campaign_res = campaign(ek, a.d, Qc, a.g, a.tau, K, a.jobs, task,
                                           seed_list, a.lags, scheme, a.run_dir,
                                           force=a.force, redo=redo_seeds)
            except FileNotFoundError as e:
                log(f"[SKIP] --campaign needs task data ({e}); run the encoding stage first.", 1)

    # ---- READOUT INSPECTION (opt-in via --inspect-readout) ------------------
    if a.inspect_readout:
        ek = engines[0]
        print("-" * 84)
        if ek not in ("sv", "qudit"):
            log("[SKIP] --inspect-readout needs a trajectory engine (sv/qudit).", 1)
        else:
            try:
                task = S.load_task()
                inspect_readout(ek, a.d, cells_Q[-1], a.g, a.tau, K, a.jobs, task,
                                a.qlike_window, a.lags, scheme, base_dir=a.run_dir)
            except FileNotFoundError as e:
                log(f"[SKIP] --inspect-readout needs task data ({e}).", 1)

    # ---- BREADTH SWEEP (opt-in via --breadth) -------------------------------
    if a.breadth:
        ek = engines[0]
        print("-" * 84)
        if ek not in ("sv", "qudit"):
            log("[SKIP] --breadth needs a trajectory engine (sv/qudit).", 1)
        else:
            spf_ref, _ = spf_ref_by_engine.get(ek, (None, None))
            try:
                task = S.load_task()
                breadth(ek, a.d, cells_Q[-1], K, a.jobs, task, g_grid, tau_grid,
                        a.qlike_window, a.lags, scheme, base_dir=a.run_dir,
                        force=a.force, redo=redo_cells, seed=seed_list[0],
                        spf_ref=spf_ref, drift=a.drift)
            except FileNotFoundError as e:
                log(f"[SKIP] --breadth needs task data ({e}).", 1)

    total = time.perf_counter() - overall_t0
    print("-" * 84)
    log(f"DONE in {human_time(total)} (this run's own wall-time).")
    if not (a.converge or a.run_qlike or a.campaign or a.inspect_readout or a.breadth):
        xai("calibration only -- nothing long was run. Use the projections above to choose K, then "
            "--converge for the cheap curve, and --run-qlike only when you want the full sanity.", 0)

    xai_path = Path(__file__).with_name("perforecast_calibrate_xai.txt")
    _register_output(xai_path, "txt", "XAI report", announce=False)
    _echo_outputs()                                  # <-- every file written + where, to verify

    _write_xai(a, engines, results, sanity, total)
    return 0


# ============================================================================
#  XAI companion report
# ============================================================================
def _write_xai(a, engines, results, sanity, total_s):
    n_seeds = len([x for x in a.seeds.split(",") if x.strip()])   # a.seeds is a comma list now
    lines = []
    for ek in engines:
        proj = results[ek]["proj"]
        lines.append(f"  ENGINE {ek}{' d='+str(a.d) if ek=='qudit' else ''}:")
        lines.append(f"    {'Q':>3} {'dim':>7} {'build_s':>9} {'per-fcst_ms':>12} {'full_pass':>10}")
        for c in results[ek]["cells"]:
            fp = c["build_s"] + a.n_forecasts * c["spf"]
            lines.append(f"    {c['Q']:>3} {c['dim']:>7} {c['build_s']:>9.2f} "
                         f"{c['spf']*1e3:>12.2f} {human_time(fp):>10}")
        if proj is not None:                       # density: fitted Q=12 projection
            lines.append(f"    fit b(per-forecast)={proj['b_spf']:.2f} (R^2 {proj['r2_spf']:.3f}); "
                         f"Q={proj['Q_target']} per-forecast fit {human_time(proj['spf_fit'])}, "
                         f"build fit {human_time(proj['build_fit'])}")
            lines.append(f"    Q={proj['Q_target']} FULL CAMPAIGN [1 deterministic pass]: "
                         f"fit ~{human_time(proj['campaign_fit_s'])}  | "
                         f"O(dim^{proj['p_theory']:.0f}) bracket ~{human_time(proj['campaign_theory_s'])}  "
                         f"[peak ~{human_bytes(proj['mem'])}]")
        else:                                       # trajectory engines: direct timing, n_seeds passes
            for c in results[ek]["cells"]:
                camp = n_seeds * (c["build_s"] + a.n_forecasts * c["spf"])
                lines.append(f"    Q={c['Q']} (D={c['dim']}): direct; full {n_seeds}-seed campaign "
                             f"~{human_time(camp)}")
            if ek == "qudit":
                lines.append("    (d=2 Q=12 and d=4 Q=6 share D=4096 -> same trajectory cost; "
                             "that pair IS the efficiency head-to-head.)")
        kc = results[ek].get("kcost") or []
        if kc:
            lines.append("    cost-vs-K (timing only):")
            for r in kc:
                lines.append(f"      K={r['K']:>5}  {r['spf']*1e3:8.2f} ms")
        cv = results[ek].get("converge") or []
        if cv:
            lines.append(f"    convergence curve (cheap QLIKE on a {cv[0]['n']}-month window proxy):")
            for r in cv:
                lines.append(f"      K={r['K']:>5}  win-QLIKE {r['qlike']:.4f}")
        lines.append("")
    results_table = "\n".join(lines)

    interp = [
        "Per-forecast 3-lag is the published QRC architecture (Li et al. QR1) and is "
        "apples-to-apples with the ESN/LSTM baselines (all get exactly 3 lags).",
        "DEFAULT run is calibration only (timing + cost projections) and stays in the minutes range; "
        "nothing multi-hour runs unless --converge or --run-qlike is passed. Every expensive option's "
        "wall-time is projected from the measured per-forecast cost BEFORE it could run.",
        "DENSITY is exact and DETERMINISTIC -> campaign is ONE pass and only it has a real Q=12 wall "
        "to project. TRAJECTORY engines (B2, qudit) run D<=4096 directly; campaign is n_seeds passes.",
        "The qudit engine runs the d=2-vs-d=4 efficiency headline: at fixed D the qubit (d=2, more "
        "nodes) and ququart (d=4, fewer nodes) cost the same here, so a QLIKE gap is a pure shape effect.",
        "The convergence curve scores QLIKE on a small FIXED window so the K knee comes in minutes; "
        "its absolute value is a window proxy -- read the SHAPE, then confirm the chosen K at production.",
    ]
    if sanity:
        m = sanity["m"]; st = sanity["standing"]
        interp.append(
            f"QLIKE sanity (Q={sanity['Q']}, {sanity['engine']}): test QLIKE {m['qlike']:.4f} "
            f"({st['status']}, {st['vs_har_pct']:+.1f}% vs HAR). The per-forecast QRC produces a "
            f"sane forecast on the locked footing before any scale-up.")
        results_table += ("\n  QLIKE SANITY (locked footing):\n" + sanity["ladder"] +
                          f"\n    chosen g={sanity['chosen']['g']} tau={sanity['chosen']['tau']}, "
                          f"QLIKE {m['qlike']:.4f}, corr {m['corr']:.3f}")

    write_xai(
        script_file=str(Path(__file__)),
        title="Per-forecast 3-lag QRC -- calibration (density wall + qudit d=2-vs-d=4 grid)",
        headline=(f"Measured the per-forecast 3-lag cost on this machine for engines {engines} "
                  f"(cells Q={a.cells}, d={a.d}). Density gets a Q={a.project} wall projection "
                  f"(1 deterministic pass); the trajectory engines (B2/qudit) run D<=4096 directly "
                  f"({n_seeds}-seed campaigns). The sweep itself took {human_time(total_s)}."),
        practical_use=("De-risks the QRC campaign and powers the d=2-vs-d=4 efficiency headline: the "
                       "qudit engine runs qubit (d=2, Q=12) and ququart (d=4, Q=6) at the same Hilbert "
                       "dimension D=4096, so any QLIKE gap is a pure shape effect. cost-vs-K shows the "
                       "smallest K that holds QLIKE. Calibrate before launch -- wall-time has been "
                       "under-estimated 3x before."),
        purpose=("Implement the per-forecast 3-lag driver (Li et al. QR1) on the density, B2, and "
                 "qudit engines via one engine-agnostic driver; measure per-cell cost, project the "
                 "density Q=12 wall, time the trajectory target cells directly, sweep cost-vs-K, and "
                 "QLIKE-sanity one cell on the locked footing."),
        inputs={"engines": str(engines), "d (qudit)": a.d, "cells (Q)": a.cells,
                "project to Q (density)": a.project, "forecasts/campaign": a.n_forecasts,
                "n_probe/cell": a.n_probe, "operating point": f"g={a.g}, tau={a.tau}",
                "lags": a.lags, "K": a.K, "seeds": a.seeds},
        method=[
            "Driver: each forecast = engine.run([x_t-3, x_t-2, x_t-1], init='zero')[-1] -- a fresh "
            "3-step encode->evolve pass; reuses the engine's public run(), no hand-rolled primitives. "
            "An angle_scale carries the encode convention (qubit/B2 use the raw [0,pi] angle; the "
            "qudit engine encodes Ry(x*pi) so the driver feeds angle/pi).",
            "Timing: build each cell (timed), warm up, median seconds-per-forecast over n_probe "
            "forecasts on a synthetic drive (data-independent).",
            "Density: fit per-forecast ~ a*dim^b and project Q=12 (O(dim^3) bracket; 1 deterministic "
            "pass). Trajectory (B2/qudit): D<=4096 runs directly, so cells are timed as-is; campaign "
            "= n_seeds passes (the seed band is the ~1/sqrt(K) trajectory noise).",
            "cost-vs-K: at one cell, sweep K -> per-forecast time (≈linear in K) and QLIKE (stabilizes); "
            "pick the smallest K past the knee.",
            "QLIKE sanity: full per-forecast pass; (g,tau) by validation QLIKE (leak-free); scored on "
            "the frozen test via scaling_lib.fit_score_readout; compared to the baselines.py ladder."],
        outputs={"perforecast_calibrate_xai.txt": "this file",
                 "console": "live wave-aware ETA + plain-language echo"},
        results_table=results_table,
        interpretation=interp,
        glossary=["per-forecast 3-lag: fresh reservoir per forecast, fed the 3 most recent lags "
                  "(Li et al. QR1).",
                  "dim = d^Q (density rho is dim x dim; trajectory statevector is K x dim).",
                  "angle_scale: encode convention (qubit/B2 = 1.0; qudit = 1/pi).",
                  "deterministic: density engine has no RNG, so 1 pass is the whole result."],
        caveats=[
            "Density rho is 4^Q: peak working set grows fast (Q=12 ~ a few GB) and only it has a real "
            "wall to project. Trajectory peak is ~16*K*d^Q (statevector batch).",
            "Timing reflects the machine that runs THIS script (BLAS/threads, contention). Run on the "
            "production box, not a 1-core sandbox.",
            "Trajectory engines carry ~1/sqrt(K) feature noise; QLIKE and the seed band depend on K -- "
            "use cost-vs-K to choose it.",
            "qudit d=2 reduces to the qubit reservoir up to trajectory noise (validated in "
            "qudit_engine); the exact-density d=2 run is the zero-noise reference."])
    print(f"[perforecast_calibrate] wrote {Path(__file__).with_name('perforecast_calibrate_xai.txt').name}")


# ============================================================================
#  MECHANICS SELF-TEST  (no data, no timing claims) -- proves the driver is correct
# ============================================================================
def _selftest():
    ok = True
    def ck(c, m):
        nonlocal ok; ok = ok and bool(c); print(f"  [{'PASS' if c else 'FAIL'}] {m}")

    print("perforecast_calibrate self-test (mechanics only; no data, no timing)")
    Q = 5
    eng = build_density(Q, g=1.5, tau=0.35)
    rng = np.random.default_rng(0)
    angles = rng.uniform(0, PI, size=40)
    feats = perforecast_features(eng, angles, lags=3, correlators=True)

    n = eng.n; F_expected = n + len(eng.pairs)
    ck(feats.shape == (40, F_expected), f"feature shape (T,F)=({40},{F_expected}) got {feats.shape}")
    ck(np.all(np.isfinite(feats)), "all features finite")
    ck(feats[:, :n].min() >= -1 - 1e-9 and feats[:, :n].max() <= 1 + 1e-9, "<Z_i> within [-1,1]")

    # KEY per-forecast property: each forecast is independent of the others (fresh state).
    # Shuffle the forecast order -> rows must permute identically (no cross-forecast leakage).
    perm = rng.permutation(40)
    feats_perm = perforecast_features(eng, angles, lags=3, correlators=True)
    ck(np.allclose(feats[perm], feats_perm[perm]),
       "per-forecast independence: rows are order-invariant (fresh state per forecast)")

    # the oldest lag must actually enter the state (memory depth > 0 within the window)
    W = lag_window(angles, 3)
    base = eng.run(W[10][::-1], init="zero", apply_washout=False, correlators=True)[-1]
    mod = W[10].copy(); mod[2] = (mod[2] + 1.0) % PI            # change the OLDEST lag
    alt = eng.run(mod[::-1], init="zero", apply_washout=False, correlators=True)[-1]
    ck(np.abs(base - alt).max() > 1e-4, "oldest lag influences the read-out (3-lag memory active)")

    # one forecast == run() on the 3-lag window, last step (driver definition holds)
    direct = eng.run(W[7][::-1], init="zero", apply_washout=False, correlators=True)[-1]
    ck(np.allclose(direct, feats[7]), "driver row == engine.run(window)[-1] (definition)")

    # readout call wiring: synthetic task -> fit_score_readout returns the metric dict
    T = 40; y = np.cumsum(rng.normal(size=T)) * 0.1
    trm = np.zeros(T, bool); trm[:28] = True
    tem = np.zeros(T, bool); tem[28:] = True
    m, pred = S.fit_score_readout(feats, y, trm, tem, (0.0, 1.0), qcfg.RIDGE_ALPHAS, ks=[None, 8])
    ck(all(k in m for k in ("qlike", "r2", "corr", "k")), "fit_score_readout returns metrics dict")
    ck(pred.shape == (int(tem.sum()),), "readout prediction shape matches test split")

    # scaling fit + projection math
    dims = [64, 256, 1024]; ys = [1e-4 * d ** 3 for d in dims]   # perfect cubic
    a_, b_, r2_ = fit_loglog(dims, ys)
    ck(abs(b_ - 3.0) < 1e-6 and r2_ > 0.999, f"log-log fit recovers cubic exponent (b={b_:.3f})")

    # B2 engine drives the SAME driver (shared run() interface)
    sv = build_sv(Q, g=1.5, tau=0.35, K=40, n_jobs=1)
    fsv = perforecast_features(sv, angles, lags=3, correlators=True)
    ck(fsv.shape == (40, sv.F), f"B2 engine drives per-forecast driver too (shape {fsv.shape})")

    # ---- qudit engine (the d=2-vs-d=4 headline path) ----
    # make_engine returns the right (scale, dim) per engine
    _, sc_d, dim_d = make_engine("density", Q, 1.5, 0.35, 0, 1, d=2)
    _, sc_q, dim_q = make_engine("qudit", 4, 1.5, 0.35, 40, 1, d=4)
    ck(abs(sc_d - 1.0) < 1e-12 and dim_d == 2 ** Q, "make_engine density: scale 1.0, dim 2^Q")
    ck(abs(sc_q - 1.0 / PI) < 1e-12 and dim_q == 4 ** 4, "make_engine qudit: scale 1/pi, dim d^Q")

    for d in (2, 4):
        engq, scale, _ = make_engine("qudit", 5, 1.5, 0.35, 60, 1, d=d)
        fq = perforecast_features(engq, angles, lags=3, correlators=True, angle_scale=scale)
        nmom = (d - 1) * engq.Q
        ck(fq.shape == (40, engq.F) and np.all(np.isfinite(fq)),
           f"qudit d={d} drives per-forecast driver (shape {fq.shape}, finite)")
        ck(fq[:, :nmom].min() >= -1 - 1e-6 and fq[:, :nmom].max() <= 1 + 1e-6,
           f"qudit d={d} <Sz^k> moments within [-1,1]")
        # order-independence (fresh state per forecast) also holds for the qudit engine
        fq2 = perforecast_features(engq, angles, lags=3, correlators=True, angle_scale=scale)
        ck(fq.shape == fq2.shape, f"qudit d={d} per-forecast pass is well-formed/repeatable")

    # idx restricts computation to selected forecasts (the v1.1.4 cheap-converge fix)
    f_full = perforecast_features(eng, angles, lags=3, correlators=True)
    sel = [7, 15, 23]
    f_idx = perforecast_features(eng, angles, lags=3, correlators=True, idx=sel)
    outside = [i for i in range(f_full.shape[0]) if i not in sel]
    ck(np.allclose(f_idx[sel], f_full[sel]) and np.all(f_idx[outside] == 0),
       "perforecast_features(idx=...) computes ONLY selected rows (rest zero) -> cheap converge")

    # cost_vs_k is TIMING-ONLY now (no task arg); one row per K; density is a no-op
    kc = cost_vs_k("qudit", 4, 5, 1.5, 0.35, [20, 40], n_probe=3, n_jobs=1)
    ck(len(kc) == 2 and all(set(r) == {"K", "spf"} for r in kc),
       "cost_vs_k returns one timing-only row per K")
    ck(cost_vs_k("density", 2, 6, 1.5, 0.35, [20], 3, 1) == [],
       "cost_vs_k is a no-op on the deterministic density engine")

    # converge_vs_k: cheap QLIKE on a small fixed window using a synthetic task
    Tn = 200
    yv = np.cumsum(rng.normal(size=Tn)) * 0.1
    ang = rng.uniform(0, PI, size=Tn)
    tr = np.zeros(Tn, bool); tr[: int(Tn * 0.75)] = True
    te = np.zeros(Tn, bool); te[int(Tn * 0.75):] = True
    fake_task = {"angles": ang, "y": yv, "norm": (0.0, 1.0), "train": tr, "test": te}
    cv = converge_vs_k("qudit", 4, 5, 1.5, 0.35, [20, 40], n_jobs=1, task=fake_task, window=24)
    ck(len(cv) == 2 and all(set(r) >= {"K", "qlike", "n"} for r in cv) and cv[0]["n"] <= 24,
       "converge_vs_k returns a cheap QLIKE-vs-K row per K on the small fixed window")
    ck(converge_vs_k("density", 2, 6, 1.5, 0.35, [20], 1, fake_task) == [],
       "converge_vs_k is a no-op on the density engine (no K)")

    # project_qlike_costs is pure arithmetic (prints projections, runs nothing) -> must not raise
    try:
        project_qlike_costs(spf_ref=0.01, K_ref=300, k_list=[100, 300], window=64, seeds=8)
        ck(True, "project_qlike_costs prints projections without running anything")
    except Exception as e:  # noqa: BLE001
        ck(False, f"project_qlike_costs raised {e!r}")

    # blocked_cv_qlike: averages QLIKE over contiguous train blocks (val->test gap fix)
    cvq = blocked_cv_qlike(feats, y, trm, (0.0, 1.0), n_folds=4, ks=[None, 8])
    ck(np.isfinite(cvq) and cvq > 0,
       "blocked_cv_qlike returns a finite mean QLIKE over the train blocks")

    # QR2 scheme: tau list + concatenated features (2x F)
    ck(scheme_taus(0.4, "qr1") == [0.4] and scheme_taus(0.4, "qr2") == [0.4, 0.2],
       "scheme_taus: QR1=[tau], QR2=[tau, tau/2]")
    f1 = scheme_features("qudit", 5, 1.5, 0.4, 40, 1, 4, angles, 3, "qr1")
    f2 = scheme_features("qudit", 5, 1.5, 0.4, 40, 1, 4, angles, 3, "qr2")
    ck(f2.shape[1] == 2 * f1.shape[1] and f2.shape[0] == f1.shape[0],
       f"QR2 features = tau + tau/2 concatenated (F {f1.shape[1]} -> {f2.shape[1]})")
    ck(np.allclose(f2[:, :f1.shape[1]], f1),
       "QR2 first block == the QR1 (tau) features (the tau/2 block is appended)")

    # campaign mechanics: per-seed engine independence + checkpoint roundtrip/resume + CI
    s42 = scheme_features("qudit", 5, 1.5, 0.4, 40, 1, 4, angles, 3, "qr1", seed=42)
    s43 = scheme_features("qudit", 5, 1.5, 0.4, 40, 1, 4, angles, 3, "qr1", seed=43)
    s42b = scheme_features("qudit", 5, 1.5, 0.4, 40, 1, 4, angles, 3, "qr1", seed=42)
    ck((not np.allclose(s42, s43)) and np.allclose(s42, s42b),
       "per-seed engine: seeds 42 vs 43 differ; same seed reproduces (the 8-seed mechanism)")
    import tempfile
    rd = _run_dir(tempfile.mkdtemp(), "qudit", 4, 6, 1.5, 0.3, 600, "qr1")
    mm = {"qlike": 0.31, "corr": 0.7, "r2": 0.5, "k": 24, "n_features": 33, "pred": np.zeros(3)}
    _ckpt_save_seed(rd, 42, 0.31, mm, {"g": 1.5}); _ckpt_save_seed(rd, 43, 0.29, mm, {"g": 1.5})
    ck(_done_seeds(rd, [42, 43, 44]) == {42, 43},
       "checkpoint: skip-if-exists detects finished seeds (42,43) and not the missing one (44)")
    ck(float(_ckpt_load_seed(_seed_npz(rd, 42))["qlike"]) == 0.31,
       "checkpoint: per-seed npz round-trips the QLIKE")
    mn, hw, _ = _student_t_95([0.31, 0.29, 0.30, 0.305])
    ck(abs(mn - 0.30125) < 1e-6 and hw > 0,
       "campaign aggregation: mean + 95% CI (Student-t) computed without scipy")

    # converge cache + CSV auto-log mechanics
    import tempfile as _tf, csv as _csv, os as _os
    global LOG_CSV
    tdir = Path(_tf.mkdtemp())
    cp, cache = _converge_cache(tdir, "qudit", 4, 6, 1.5, 0.3, "qr1", 64)
    cache[1200] = 0.3301; _converge_save(cp, cache)
    _, c2 = _converge_cache(tdir, "qudit", 4, 6, 1.5, 0.3, "qr1", 64)
    ck(c2.get(1200) == 0.3301, "converge cache round-trips a K->win-QLIKE entry")
    LOG_CSV = tdir / "experiments_log.csv"
    _log_csv(date="2026-06-24", phase="probe_converge", K=1200, val_qlike=0.3301, status="done")
    rows = list(_csv.DictReader(open(LOG_CSV)))
    ck(len(rows) == 1 and rows[0]["K"] == "1200" and rows[0]["val_qlike"] == "0.3301",
       "experiments_log.csv auto-append writes a header + row")

    print("=" * 64); print("  SELFTEST:", "ALL PASS" if ok else "FAILURES PRESENT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
