#!/usr/bin/env python3
"""
experiments/qr2_rolling.py
==========================
THE untested combination: rich feature set -> processed NONLINEARLY by the reservoir -> MULTI-SCALE
(QR2: reservoirs at tau and tau/2, joint readout) -> under ROLLING re-estimation. This is the single
largest lever we had never run. It fixes the S3 readout failure (reservoir-alone 0.50 = overfit):
instead of forward-selecting 12 reservoir features on one train fit, it uses a ROBUST rolling ridge
over ALL reservoir features with a blocked-CV-chosen alpha (strong regularization), and a faithful
linear-clip encoding into the [0,pi] angle range.

Four columns, all on rolling out-of-sample variance-QLIKE:
  C1 classical RICH (forward-selected, rolling)        -- the floor
  C2 QR1 reservoir (tau)        on rich inputs, rolling -- single-scale nonlinear map
  C3 QR2 reservoir (tau,tau/2)  on rich inputs, rolling -- MULTI-SCALE nonlinear map
  C4 hybrid (classical + QR2),                  rolling -- the complete model
Anti-spoofing verdict: QR2 only "earns it" if C3/C4 beat C1 AND the reservoir-alone is a real
forecaster (< persistence 0.375).

Wall: HAR=0.3209  HAR-rolling=0.3119  ESN=0.3080  Li QR2=0.2198.

RUN
  python experiments/qr2_rolling.py --returns-csv data\\raw\\spx_daily.csv
  python experiments/qr2_rolling.py --returns-csv data\\raw\\spx_daily.csv --d 4   # qudit upgrade
  add --no-macro to drop FRED;  --inject N to cap injected features (Q=N+n_memory).

CHANGELOG
  1.1.1  initial: multi-scale QR2 (tau,tau/2) reservoir on forward-selected rich inputs, robust
         rolling readout (CV-alpha ridge over ALL reservoir features -- fixes the S3 overfit),
         linear-clip encoding, four-column anti-spoofing verdict. Reuses li_replicate (build_rich,
         fetch_returns), rolling_probe (eval_rolling, select_alpha), robust_readout (forward_select).
"""
from __future__ import annotations

__version__ = "1.1.3"

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "config"))
import qrc_config as qcfg                       # noqa: E402
import scaling_lib as S                         # noqa: E402
import robust_readout as RR                     # noqa: E402
import rolling_probe as RPb                     # noqa: E402
import li_replicate as LI                       # noqa: E402  (build_rich, fetch_returns, standardize_impute)
from qudit_engine import QuditReservoir, QuditParams   # noqa: E402

try:
    import pandas as pd
except Exception:                               # noqa: BLE001
    pd = None


def _ts(): return time.strftime("%H:%M:%S")
def log(m="", i=0): print(f"[{_ts()}] {'  '*i}{m}", flush=True)
def xai(m, i=1): log(f"XAI> {m}", i)


def encode_angles(Mz_sel):
    """Faithful linear-clip encoding: standardized feature -> clip[-3,3] -> [0,pi]. (No tanh squash.)"""
    z = np.clip(Mz_sel, -3.0, 3.0)
    return (z + 3.0) / 6.0 * np.pi


def reservoir_features(ang, d, n_memory, g, tau, K, seed, scored, observables=("Sz",),
                       coupling_disorder=False, coupling_seed=None):
    """Parallel single-step injection of `ang` (T,k) into a d-qudit reservoir at this tau. (T,F).
    observables: ("Sz",) = diagonal <Sz>+<SzSz> (default); add "Sx"/"Sy" for transverse expectations.
    coupling_disorder/coupling_seed: spatial-multiplexing -- random per-instance couplings (one
    ensemble member); default off -> uniform-J behaviour unchanged."""
    k = ang.shape[1]
    transverse = any(o in ("Sx", "Sy") for o in observables)
    p = QuditParams(n_input=k, n_memory=n_memory, d=d, J=qcfg.ISING["J"], h=g, tau=tau,
                    trotter_steps=2, washout=qcfg.WASHOUT, K=K, seed=int(seed),
                    coupling_disorder=coupling_disorder, coupling_seed=coupling_seed)
    eng = QuditReservoir(p); scale = 1.0 / np.pi
    probe = eng.run((ang[scored[0]] * scale).reshape(1, k), init="zero", apply_washout=False,
                    correlators=True, transverse=transverse)[-1]
    feats = np.zeros((ang.shape[0], probe.shape[0]))
    for t in scored:
        feats[t] = eng.run((ang[t] * scale).reshape(1, k), init="zero", apply_washout=False,
                           correlators=True, transverse=transverse)[-1]
    return feats


def eval_rolling_smear(pool, y, valid, tem, alpha, norm, train_start=0):
    """Rolling ridge WITH leak-free Duan smearing (the level correction the 0.3075 readout uses,
    which eval_rolling lacks -> the real cause of S3's 0.50 blow-up). For each test month t: fit on
    months < t, compute smear = mean(exp(train residuals in log-RV units)), apply to the exp'd test
    prediction. Variance-QLIKE is brutal on level drift; this stabilizes it."""
    nm, ns = norm; T = len(y); ar = np.arange(T)
    test_idx = np.where(tem)[0]
    rv_a = np.exp(y[test_idx] * ns + nm); rv_p = np.full(len(test_idx), np.nan)
    for i, t in enumerate(test_idx):
        fit = valid & (ar >= train_start) & (ar < t)
        if fit.sum() < 30:
            continue
        X = pool[fit]; yt = y[fit]
        mu = X.mean(0); sd = X.std(0); sd[sd < 1e-12] = 1.0
        ymu = yt.mean()
        w = RR.ridge_fit((X - mu) / sd, yt - ymu, alpha)
        ptr = ((X - mu) / sd) @ w + ymu
        smear = float(np.mean(np.exp(np.clip((yt - ptr) * ns, -30, 30))))
        pt = ((pool[t] - mu) / sd) @ w + ymu
        rv_p[i] = np.exp(np.clip(pt * ns + nm, -30, 30)) * smear
    ok = np.isfinite(rv_p)
    return RR.qlike(rv_a[ok], rv_p[ok])


def robust_rolling(pool, y, valid, trm, tem, alphas, norm):
    """Pick alpha by blocked-CV on the initial train (strong reg for high-D), then smeared rolling
    ridge over ALL columns. Returns (QLIKE, alpha)."""
    al = RPb.select_alpha(pool, y, np.where(trm)[0], alphas)
    return eval_rolling_smear(pool, y, valid, tem, al, norm), al


def main():
    ap = argparse.ArgumentParser(description="QR2 multi-scale rich reservoir under rolling.")
    ap.add_argument("--returns-csv", dest="returns_csv", default=None)
    ap.add_argument("--csv-dir", dest="csv_dir", default=None)
    ap.add_argument("--no-returns", dest="no_returns", action="store_true")
    ap.add_argument("--no-macro", dest="no_macro", action="store_true")
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--inject", type=int, default=5, help="#forward-selected features to inject (Q=inject+n_memory)")
    ap.add_argument("--n-memory", dest="n_memory", type=int, default=3)
    ap.add_argument("--g", type=float, default=1.5); ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--K", type=int, default=600); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--start", default="1950-01-31"); ap.add_argument("--n-months", dest="n_months", type=int, default=816)
    a = ap.parse_args()

    log("=" * 88); log(f"QR2 MULTI-SCALE RICH RESERVOIR (rolling)  v{__version__}")
    log("=" * 88)
    xai("rich features -> reservoir (nonlinear) -> multi-scale (tau,tau/2) -> rolling. Robust readout "
        "(CV-alpha ridge over all reservoir features) so it cannot overfit to garbage like S3 did. "
        "Wall: HAR-rolling=0.3119 ESN=0.3080 Li=0.2198.", 0)

    task = S.load_task(); y, norm = task["y"], task["norm"]
    T = len(y); wash = qcfg.WASHOUT; ar = np.arange(T)
    valid = (ar >= wash) & np.isfinite(y)
    trm = task["train"] & valid; tem = task["test"] & valid
    alphas = qcfg.RIDGE_ALPHAS
    if pd is None:
        log("  [ERROR] pandas required.", 1); return 1
    index = pd.date_range(a.start, periods=a.n_months, freq="ME")
    scored = np.where(trm | tem)[0]
    log(f"  task: T={T} train={int(trm.sum())} test={int(tem.sum())}", 1)

    # rich features + forward-select which to inject
    try:
        M, names = LI.build_rich(y, index, not a.no_returns, not a.no_macro, trm, a.csv_dir, a.returns_csv)
    except Exception as e:                                  # noqa: BLE001
        log(f"  [data fetch failed] {type(e).__name__}: {e}", 1); return 1
    Mz = LI.standardize_impute(M, trm)
    sel, a_sel = RR.forward_select(Mz, y, np.where(trm)[0], alphas, max_feats=max(a.inject, 6))
    inj = sel[:a.inject]
    log(f"  forward-selected to inject ({len(inj)}): {[names[i] for i in inj]}", 1)
    Q = len(inj) + a.n_memory; dim = a.d ** Q
    log(f"  reservoir d={a.d} Q={Q} D={dim} (inject={len(inj)} + memory={a.n_memory})  tau={a.tau},{a.tau/2}", 1)
    if dim > 70000:
        log(f"  [abort] D={dim} too large; lower --inject or use d=2.", 1); return 1
    log("-" * 88)

    # C1 classical rich (rolling)
    q_c1, _ = robust_rolling(Mz[:, sel], y, valid, trm, tem, alphas, norm)
    log(f"  C1 classical RICH (rolling)        = {q_c1:.4f}", 1)

    # build reservoir features at tau and tau/2 (multi-scale)
    ang = encode_angles(Mz[:, inj])
    F_tau = reservoir_features(ang, a.d, a.n_memory, a.g, a.tau, a.K, a.seed, scored)
    F_half = reservoir_features(ang, a.d, a.n_memory, a.g, a.tau / 2.0, a.K, a.seed, scored)
    qr1 = F_tau
    qr2 = np.hstack([F_tau, F_half])

    q_c2, al2 = robust_rolling(qr1, y, valid, trm, tem, alphas, norm)
    log(f"  C2 QR1 reservoir (tau)  rolling    = {q_c2:.4f}   (alpha={al2:g}, F={qr1.shape[1]})", 1)
    q_c3, al3 = robust_rolling(qr2, y, valid, trm, tem, alphas, norm)
    log(f"  C3 QR2 reservoir (multi-scale)     = {q_c3:.4f}   (alpha={al3:g}, F={qr2.shape[1]})", 1)

    # C4 hybrid classical + QR2
    hyb = np.hstack([Mz[:, sel], qr2])
    q_c4, al4 = robust_rolling(hyb, y, valid, trm, tem, alphas, norm)
    log(f"  C4 hybrid (classical + QR2) rolling = {q_c4:.4f}   (alpha={al4:g}, F={hyb.shape[1]})", 1)

    # verdict
    log("-" * 88)
    best = min(q_c1, q_c2, q_c3, q_c4)
    res_real = min(q_c2, q_c3) < RR.PERSISTENCE_BAR
    tag = ("BEATS Li 0.2198" if best < 0.2198 else "beats ESN 0.3080" if best < 0.3080
           else "beats HAR-rolling 0.3119" if best < 0.3119 else "no gain vs HAR-rolling")
    log(f"  BEST = {best:.4f}  ({tag})", 1)
    if min(q_c3, q_c4) < q_c1 - 1e-3 and res_real:
        log("  VERDICT: GENUINE -- multi-scale reservoir adds value over the classical floor AND the "
            "reservoir-alone is a real forecaster.", 1)
    elif min(q_c3, q_c4) < q_c1 - 1e-3:
        log("  VERDICT: SPOOFED -- hybrid beats classical but reservoir-alone is weak (the classical "
            "layer is doing the work).", 1)
    else:
        log("  VERDICT: reservoir (even multi-scale, rolling) adds nothing over the classical floor here.", 1)
    if not res_real:
        log("  NOTE: reservoir-alone > persistence -> the readout/encoding still struggles on rich "
            "inputs; the nonlinear map is not extracting clean signal from these features.", 1)
    log("=" * 88)
    return 0


if __name__ == "__main__":
    sys.exit(main())
