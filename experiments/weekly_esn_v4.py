#!/usr/bin/env python3
"""
experiments/weekly_esn_v4.py -- ESN (Echo State Network) baseline for the weekly-RV track (v4, S2).

THE QUANTUM-ADVANTAGE BAR: a classical reservoir (random recurrent net + trained linear readout). The
weekly QRC must beat THIS number to claim reservoir-level quantum advantage, exactly as the monthly ESN
(0.3080) is the bar on the monthly track. RV-only reservoir (Li et al.'s "RC" regime): the reservoir is
driven by the weekly realized-variance series alone -- no macro features.

FAITHFUL Li replication (the monthly ESN hyperparameters):
  N=50 neurons, leak rate 0.6, spectral radius 0.9, input scaling 0.1, ridge readout (alpha chosen by
  validation-QLIKE on a held-out tail of the training weeks). Target modelled in log-variance (Gaussian-
  ish, guarantees positive forecast variance h=exp(.)); QLIKE evaluated on variance, same loss as the
  whole project (robust_readout.qlike). 8 seeds (42-49), mean +/- 95% CI (Student-t).

Leak-free: input standardisation uses TRAIN weeks only; the readout is trained on train weeks only.
Appends an ESN_weekly row to weekly_wall_v4.csv (preserving the deterministic rows).

CITATIONS:
  Jaeger, H. (2001), The "echo state" approach to analysing and training recurrent neural networks,
    GMD Report 148 -- the ESN.
  Li et al. (2026), PRR 8 023028 -- the RC/QRC volatility baselines whose hyperparameters we mirror.

RUN:
  python experiments/weekly_esn_v4.py --npz data/processed/sp500_clean_v4.npz

CHANGELOG
  4.1.2  use shared weekly_split_v4.canonical_split -> ESN evaluates the SAME test weeks as
         HAR/persistence (fixes the ~6% cross-window persistence gap & the ESN-vs-HAR ranking flip).
  4.1.1  initial weekly ESN: N=50/leak0.6/rho0.9/in0.1, val-QLIKE ridge, 8-seed CI; upsert into
         weekly_wall_v4.csv; log-variance modelling, variance-QLIKE evaluation.
"""
import argparse
import csv
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "config"))

from robust_readout import qlike, ridge_fit
try:
    from xai_report import write_xai
except Exception:                            # noqa: BLE001
    write_xai = None

__version__ = "4.1.2"
ESN_CITE = ("Jaeger (2001) GMD Report 148 [echo state network]; Li et al. (2026) PRR 8 023028 "
            "[RC/QRC volatility baseline hyperparameters]")
ALPHAS = [1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}] {'  ' * indent}{msg}", flush=True)


def make_reservoir(N, spectral, input_scaling, seed):
    """Random leaky-ESN reservoir: W scaled to the target spectral radius, W_in scaled by input_scaling.
    Per-seed via SeedSequence (no magic offsets), per the project's seed convention."""
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    W = rng.standard_normal((N, N))
    eig = np.max(np.abs(np.linalg.eigvals(W)))
    W *= spectral / max(eig, 1e-12)
    W_in = rng.standard_normal(N) * input_scaling
    return W, W_in


def run_reservoir(u, W, W_in, leak):
    """Drive the leaky reservoir with the scalar input series u -> states X (T, N). x_t = (1-a)x_{t-1} +
    a*tanh(W_in*u_t + W x_{t-1}). State propagation only; no training here."""
    N = W.shape[0]; T = u.size; X = np.zeros((T, N)); x = np.zeros(N)
    for t in range(T):
        x = (1.0 - leak) * x + leak * np.tanh(W_in * u[t] + W @ x)
        X[t] = x
    return X


def fit_readout(F_tr, ylog_tr, rv_tr, alphas):
    """Ridge readout with alpha chosen by validation-QLIKE on the last 20% of the training weeks (the
    project's validation-chosen-alpha principle; no hand-fixed alpha). Refit on full train at the pick."""
    nfit = max(10, int(len(F_tr) * 0.8))
    Ff, yf = F_tr[:nfit], ylog_tr[:nfit]
    Fv, rvv = F_tr[nfit:], rv_tr[nfit:]
    best = None
    for al in alphas:
        b = ridge_fit(Ff, yf, al)
        hv = np.exp(np.clip(Fv @ b, -30, 30))
        q = qlike(rvv, hv)
        if best is None or q < best[0]:
            best = (q, al)
    al = best[1]
    return ridge_fit(F_tr, ylog_tr, al), al


def _upsert_csv(csv_p, row, run_utc, pers, n_tr, n_te, target):
    """Preserve the deterministic rows; replace/add the ESN_weekly row. Migrates to the ci95 schema."""
    cols = ["run_utc", "track", "model", "qlike", "qlike_ci95", "n_seeds", "vs_persistence_pct",
            "beats_persistence", "n_train", "n_test", "target", "citation"]
    existing = []
    if csv_p.exists():
        with open(csv_p, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("model") == "ESN_weekly":
                    continue
                existing.append({c: r.get(c, "") for c in cols})
    existing.append(row)
    # sort by qlike ascending for a tidy wall
    def _q(r):
        try: return float(r["qlike"])
        except Exception: return 9.9
    existing.sort(key=_q)
    with open(csv_p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in existing:
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser(description="Weekly ESN baseline (advantage bar) on the v4 track.")
    ap.add_argument("--npz", default="data/processed/sp500_clean_v4.npz")
    ap.add_argument("--train-frac", dest="train_frac", type=float, default=0.735)
    ap.add_argument("--target", default="rv_var")
    ap.add_argument("--N", type=int, default=50)
    ap.add_argument("--leak", type=float, default=0.6)
    ap.add_argument("--spectral", type=float, default=0.9)
    ap.add_argument("--input-scaling", dest="input_scaling", type=float, default=0.1)
    ap.add_argument("--washout", type=int, default=50)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46, 47, 48, 49])
    ap.add_argument("--out-dir", dest="out_dir", default=str(Path(__file__).resolve().parent))
    a = ap.parse_args()

    log("=" * 84); log(f"WEEKLY ESN (advantage bar)  v{__version__}  (v4 track)"); log("=" * 84)
    log(f"hyperparameters: N={a.N} leak={a.leak} spectral_radius={a.spectral} "
        f"input_scaling={a.input_scaling} washout={a.washout}  (faithful Li replication)", 1)
    log("XAI> the ESN is a CLASSICAL reservoir; the weekly QRC must beat its QLIKE to claim "
        "reservoir-level quantum advantage (the weekly analogue of the monthly ESN 0.3080).", 1)

    z = np.load(a.npz, allow_pickle=True)
    rv = np.asarray(z[a.target], float); logrv = np.asarray(z["log_rv_var"], float)
    T = rv.size
    from weekly_split_v4 import canonical_split
    tr_w, te_w = canonical_split(a.npz, a.train_frac, washout=a.washout, target=a.target)
    log(f"loaded {a.npz}: {T} weeks; CANONICAL split train={tr_w.size}/test={te_w.size} target weeks "
        f"(the SAME test weeks as the baselines -> QLIKE strictly comparable)", 1)

    # standardise the log-variance input using TRAIN-era weeks only (leak-free)
    s = logrv.copy()
    split_time = int(te_w[0])                     # first test target week; before it is train era
    fin_tr = np.isfinite(s) & (np.arange(T) < split_time)
    mu = float(np.mean(s[fin_tr])); sd = float(np.std(s[fin_tr])) or 1.0
    u = (s - mu) / sd
    u[~np.isfinite(u)] = 0.0                       # neutralise rare internal NaNs so the state survives

    # persistence on the SAME test weeks (for the vs% column)
    pers = qlike(rv[te_w], rv[te_w - 1])

    # ---- 8-seed ESN ----
    t0 = time.time(); per_seed = []
    for i, sd_seed in enumerate(a.seeds):
        W, W_in = make_reservoir(a.N, a.spectral, a.input_scaling, sd_seed)
        X = run_reservoir(u, W, W_in, a.leak)
        F = np.column_stack([np.ones(T), X])
        F_tr, F_te = F[tr_w - 1], F[te_w - 1]     # feature for target week w = state after week w-1
        ylog_tr = s[tr_w]                          # next-week log-variance target
        rv_tr, rv_te = rv[tr_w], rv[te_w]
        beta, al = fit_readout(F_tr, ylog_tr, rv_tr, ALPHAS)
        h_te = np.exp(np.clip(F_te @ beta, -30, 30))
        q = qlike(rv_te, h_te); per_seed.append(q)
        log(f"seed {sd_seed}: QLIKE {q:.4f}  (ridge alpha={al:g})  "
            f"[{i+1}/{len(a.seeds)}, {time.time()-t0:.1f}s]", 1)

    per_seed = np.array(per_seed); n = per_seed.size
    mean = float(per_seed.mean()); std = float(per_seed.std(ddof=1)) if n > 1 else 0.0
    tcrit = {2: 12.71, 3: 4.303, 4: 3.182, 8: 2.365, 16: 2.131}.get(n, 2.365)
    ci = tcrit * std / np.sqrt(n)
    log("-" * 84)
    log(f"ESN-weekly: QLIKE {mean:.4f} +/- {ci:.4f} (95% CI, n={n}); per-seed "
        f"[{per_seed.min():.4f}, {per_seed.max():.4f}]", 1)
    log(f"  vs persistence {pers:.4f}: {(mean/pers-1)*100:+.1f}%   "
        f"beats persistence? {'YES' if mean < pers else 'NO'}", 1)
    log("XAI> compare to HAR-weekly (the benchmark, in weekly_wall_v4.csv). On monthly the ESN beat HAR "
        "(0.3080<0.3209); whether it does on weekly is an honest empirical question -- report as found.", 1)

    # ---- upsert into the wall CSV + append to the TXT ----
    outd = Path(a.out_dir); csv_p = outd / "weekly_wall_v4.csv"; txt_p = outd / "weekly_wall_v4.txt"
    run_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    row = {"run_utc": run_utc, "track": "weekly_v4", "model": "ESN_weekly", "qlike": f"{mean:.6f}",
           "qlike_ci95": f"{ci:.6f}", "n_seeds": str(n), "vs_persistence_pct": f"{(mean/pers-1)*100:.2f}",
           "beats_persistence": ("yes" if mean < pers else "no"), "n_train": tr_w.size,
           "n_test": te_w.size, "target": a.target, "citation": ESN_CITE}
    _upsert_csv(csv_p, row, run_utc, pers, tr_w.size, te_w.size, a.target)
    with open(txt_p, "a") as f:
        f.write(f"\n[ESN added {run_utc}]  ESN_weekly QLIKE {mean:.4f} +/- {ci:.4f} (95% CI, n={n})  "
                f"vs persistence {(mean/pers-1)*100:+.1f}%\n")
        f.write(f"  METHOD: leaky ESN N={a.N}, leak {a.leak}, spectral radius {a.spectral}, input scaling "
                f"{a.input_scaling}; log-variance target, val-QLIKE ridge; variance-QLIKE eval.\n")
        f.write(f"  CITE: {ESN_CITE}\n")
    log(f"upserted ESN_weekly into {csv_p}", 1)
    log(f"appended ESN summary to {txt_p}", 1)

    if write_xai is not None:
        try:
            write_xai(__file__, "Weekly ESN baseline (advantage bar, v4 track)",
                      "Classical reservoir bar the weekly QRC must beat to claim quantum advantage.",
                      inputs=f"{a.npz}: weekly log-variance series; {T} usable weeks; RV-only input.",
                      method=f"Leaky ESN (N={a.N}, leak {a.leak}, spectral {a.spectral}, input {a.input_scaling}); "
                             "log-variance modelling; ridge readout, alpha by validation-QLIKE; 8 seeds (42-49).",
                      outputs="ESN_weekly row in weekly_wall_v4.csv (+ .txt); mean +/- 95% CI QLIKE.",
                      results_table=f"  ESN_weekly  QLIKE {mean:.4f} +/- {ci:.4f} (n={n})",
                      interpretation=f"ESN-weekly {mean:.4f} is the weekly advantage bar. vs persistence "
                                     f"{(mean/pers-1)*100:+.1f}%. Compare to HAR-weekly in the wall CSV; the "
                                     "weekly QRC must beat the ESN to claim reservoir-level quantum advantage.",
                      caveats="RV-only reservoir (no macro). Weekly QLIKE has its own scale (not vs monthly/Li). "
                              "log-variance modelling guarantees positive h; QLIKE evaluated on variance.")
            log("wrote weekly_esn_v4_xai.txt", 1)
        except Exception as e:                       # noqa: BLE001
            log(f"[xai skipped] {type(e).__name__}: {e}", 1)
    log("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
