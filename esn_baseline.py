#!/usr/bin/env python3
"""
esn_baseline.py  --  classical reservoir (ESN) baseline for finance.
version: 1.2.1

CHANGELOG
  1.2.1  (2026-06-25)  PATCH: writes verified result to the single source of truth
         (config/config_baseline_db.py record()): ESN row + the canonical persistence/
         train-mean floors (load_task defs). No model change; numbers unchanged.
  1.2.0  (2026-06-21)  MINOR: benchmark LOCKED. Same design as 1.1.4, validated on
         real data (8 seeds): QLIKE 0.3080 +/- 0.0023, +4.0% vs HAR -> HAR-parity,
         matching the literature RC regime. Seed std collapsed 0.087 -> 0.0023 vs the
         old tuned ESN; mean == median (no outlier). Design change (tuned -> fixed
         published) warrants the minor bump.
  1.1.4  (2026-06-21)  FALL BACK TO LITERATURE DESIGN (Hilmax literature-anchor rule).
         Our tuned ESN (200-400 neurons, input scaling 0.5) came in ~+11% median /
         +21% mean vs our HAR -- weaker than the published RV-only reservoir, which
         is ~HAR-parity. We now faithfully replicate the classical Reservoir
         Computing (RC) baseline of Li et al. (2026), Phys. Rev. Research 8, 023028,
         Appendix D + Sec. IV.B:
             neurons N = 50, leak rate = 0.6, spectral radius = 0.9,
             input scaling = 0.1, ridge-regression readout.
         These are FIXED (not tuned) -- a benchmark is replicated, not optimised to
         win. Verdict/ladder still via config/baselines.py; input still the shared
         multi-lag window (qrc_config.LAGS) so it stays apples-to-apples with OUR QRC.
         Note: Li et al.'s RC is RV-only and does NOT beat HAR (+2.8% QLIKE); only
         their RCX (reservoir + macro features) beats HAR. So the bar for our QRC is
         to beat THIS RC and HAR -- not to make the ESN beat HAR.
  1.1.3  robust shape selection over seeds + median/IQR (superseded by literature fix).
  1.1.2  --lags CLI override (default qrc_config.LAGS).
  1.1.1  multi-lag input via shared qrc_config.LAGS; verdict via config/baselines.py.
  (pre-1.1.1) robust readout (scaling_lib.fit_score_readout) replacing overfit ridge.

REFERENCES (kept in sync with config/baselines.py)
  - Li, Q., Mukhopadhyay, C., Bayat, A., & Habibnia, A. (2026). Quantum reservoir
    computing for realized volatility forecasting. Phys. Rev. Research 8, 023028.
    -> source of the RC/RCX classical-reservoir design we replicate here.
  - Bucci, A. (2020). Realized volatility forecasting with neural networks.
    J. Financial Econometrics 18(3), 502-531. -> monthly S&P log-RV data & setup.
  - Corsi, F. (2009). A simple approximate long-memory model of realized volatility.
    J. Financial Econometrics 7(2), 174-196. -> HAR benchmark.
  - Patton, A.J. (2011). Volatility forecast comparison using imperfect proxies.
    J. Econometrics 160, 246-256. -> QLIKE robustness.

PLAIN LANGUAGE:
  An ESN is a CLASSICAL reservoir: a fixed pool of randomly wired neurons, trained
  only at the output -- the honest classical mirror of the quantum reservoir. This
  script reproduces the published RC baseline so "quantum advantage" = QRC beating
  THIS, measured on the same task/metric/readout as our QRC.

RUN:
    python esn_baseline.py                 # Li et al. RC design, 8 seeds
"""
from __future__ import annotations
import os, sys, time, argparse
import builtins as _bi
import numpy as np
from pathlib import Path

__version__ = "1.2.1"

# --- Li et al. (2026) PRR 8,023028 classical Reservoir Computing (RC) design -----
# Fixed published values (Appendix D); a benchmark is replicated, not tuned.
RC_NEURONS        = 50      # "the reservoir consists of 50 hidden neurons for RC"
RC_LEAK           = 0.6     # leak rate
RC_SPECTRAL_RADIUS = 0.9    # spectral radius of the reservoir matrix
RC_INPUT_SCALING  = 0.1     # coefficient applied on Win


def print(*a, **k):
    _bi.print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]", *a, **k)


ROOT = Path(__file__).resolve().parent
for p in (".", "experiments", "config", "reservoir"):
    sys.path.insert(0, str(ROOT / p))
import scaling_lib as S
from reservoir_runner import lag_window
import baselines as B
try:
    import qrc_config as qcfg
    WASHOUT = int(getattr(qcfg, "WASHOUT", 40))
    ALPHAS = list(getattr(qcfg, "RIDGE_ALPHAS", [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]))
    LAGS = int(getattr(qcfg, "LAGS", 3))
except Exception:
    WASHOUT, ALPHAS, LAGS = 40, [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0], 3
SEED_BASE = 42


def esn_states(U, seed, N=RC_NEURONS, rho=RC_SPECTRAL_RADIUS, leak=RC_LEAK,
               in_scale=RC_INPUT_SCALING):
    """Li et al. RC reservoir: h_t = (1-leak) h_{t-1} + tanh(Win x_t + Wr h_{t-1}).
       U = (T, L) multi-lag input. N, rho, leak, in_scale fixed to the published RC."""
    L = U.shape[1]
    rng = np.random.default_rng(seed)
    Win = rng.uniform(-in_scale, in_scale, (N, L))
    W = rng.uniform(-1, 1, (N, N)) * (rng.random((N, N)) < 0.1)
    e = np.max(np.abs(np.linalg.eigvals(W)))
    if e > 0:
        W *= rho / e
    x = np.zeros(N); X = np.zeros((len(U), N))
    for t in range(len(U)):
        x = (1 - leak) * x + leak * np.tanh(Win @ U[t] + W @ x)
        X[t] = x
    return X


def esn_score(task, seed, lags):
    U = lag_window(task["angles"], lags) / np.pi
    y = task["y"].astype(float); T = len(y)
    valid = (np.arange(T) >= WASHOUT) & np.isfinite(y)
    trm = task["train"] & valid; tem = task["test"] & valid
    X = esn_states(U, seed)
    pool = np.concatenate([U, X], axis=1)
    metrics, pred = S.fit_score_readout(pool, y, trm, tem, task["norm"], ALPHAS)
    return metrics, pred, (y, tem)


def mincer_zarnowitz(task, pred, y_tem):
    y, tem = y_tem; nm, ns = task["norm"]
    rv_true = np.exp(y[tem] * ns + nm); rv_pred = np.exp(pred * ns + nm)
    b, a = np.polyfit(rv_pred, rv_true, 1)
    line = a + b * rv_pred
    ss_res = np.sum((rv_true - line) ** 2); ss_tot = np.sum((rv_true - rv_true.mean()) ** 2)
    return float(a), float(b), float(1 - ss_res / ss_tot if ss_tot > 0 else 0.0)


def _stats(v):
    a = np.asarray(v, float); n = len(a); m = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    try:
        from scipy.stats import t as _t
        ci = float(_t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else 0.0
    except Exception:
        ci = 1.96 * sd / np.sqrt(n) if n > 1 else 0.0
    return m, sd, ci


def _robust(v):
    a = np.asarray(v, float); q1, med, q3 = np.percentile(a, [25, 50, 75])
    return float(med), float(q1), float(q3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--lags", type=int, default=LAGS)
    a = ap.parse_args()
    t0 = time.time()

    print(f"ESN BASELINE v{__version__} -- faithful replication of Li et al. (2026) RC.")
    print(f"  DESIGN (fixed, published): {RC_NEURONS} neurons, leak={RC_LEAK}, "
          f"spectral-radius={RC_SPECTRAL_RADIUS}, input-scaling={RC_INPUT_SCALING}, ridge readout.")
    print(f"  INPUT: {a.lags} lags (qrc_config.LAGS) -- same input as our QRC.")
    print("  WHY FIXED: a benchmark is REPLICATED, not tuned to win. Reference in header.")
    task = S.load_task(); b = task["baselines"]; har = b["har"]
    print(f"  Ladder: persistence={b['persistence']:.4f}, HAR-RV={har:.4f} (benchmark), "
          f"Li-target={B.li_target(har):.4f}.")
    print(f"  NOTE: Li et al.'s RV-only RC is ~HAR-parity (+2.8% QLIKE) -- it does NOT beat")
    print(f"        HAR. So a faithful RC near HAR is the CORRECT result, not a failure.\n")

    print(f"  Measuring {a.seeds} reservoirs at the fixed Li et al. design...")
    seeds = [SEED_BASE + i for i in range(a.seeds)]
    qs, cors = [], []; last = None
    for i, s in enumerate(seeds, 1):
        m, pred, ytem = esn_score(task, s, a.lags)
        qs.append(m["qlike"]); cors.append(m["corr"]); last = (pred, ytem)
        print(f"      reservoir {i}/{len(seeds)}: test QLIKE={m['qlike']:.4f}  corr={m['corr']:.3f}")

    qm, qsd, qci = _stats(qs); cm, csd, _ = _stats(cors)
    med, q1, q3 = _robust(qs)
    mz_a, mz_b, mz_r2 = mincer_zarnowitz(task, last[0], last[1])
    calib = "well-calibrated" if 0.7 < mz_b < 1.3 else "biased (mis-scaled)"
    ladder = B.ordered_ladder(har, b["persistence"], b["train_mean"])
    st = B.standing(qm, har, b["persistence"], b["train_mean"])

    # --- record verified results into the SINGLE SOURCE OF TRUTH (config_baseline_db) ---
    # ESN owns the canonical floors (persistence/train-mean) from load_task's definitions.
    from config_baseline_db import record
    _v = (np.arange(len(task["y"])) >= WASHOUT) & np.isfinite(task["y"])
    _ntr = int((task["train"] & _v).sum()); _nte = int((task["test"] & _v).sum())
    record("ESN", qlike=qm, ci95=qci, n_train=_ntr, n_test=_nte, role="best classical",
           source=__file__, notes=f"Li et al. RC; {a.seeds} seeds")
    record("persistence", qlike=b["persistence"], n_train=_ntr, n_test=_nte, role="naive",
           source=__file__, notes="random walk (load_task canonical)")
    record("train-mean", qlike=b["train_mean"], n_train=_ntr, n_test=_nte, role="trivial floor",
           source=__file__, notes="arithmetic mean of variance (load_task canonical)")

    print("")
    print("=" * 78)
    print(f"ESN (Li et al. RC) RESULT -- in plain language")
    print("=" * 78)
    print(f"  QLIKE mean   = {qm:.4f} +/- {qsd:.4f}   (95% CI +/- {qci:.4f})")
    print(f"  QLIKE median = {med:.4f}   (IQR {q1:.4f} - {q3:.4f})")
    print(f"  correlation with truth = {cm:.3f}   calibration (MZ slope) b={mz_b:.2f} -> {calib}")
    print("")
    print(B.render_ladder(qm, ladder))
    print(f"\n  OVERALL: {st['status']}  ({st['vs_har_pct']:+.1f}% vs HAR benchmark)")
    print(f"  literature anchor: Li et al. RC is +2.8% vs their HAR. A result within a few")
    print(f"  percent of HAR here means we have FAITHFULLY replicated the literature RC.")
    print("=" * 78)

    verdict = (f"Faithful Li et al. (2026) RC replication: QLIKE mean={qm:.4f} +/- {qsd:.4f}, "
               f"median={med:.4f}, {st['vs_har_pct']:+.1f}% vs HAR (lit. RC: +2.8%). This is the "
               f"classical-reservoir benchmark the QRC must beat (along with HAR). corr={cm:.2f}, "
               f"MZ slope {mz_b:.2f} ({calib}).")
    print(f"\n[esn_baseline] SO WHAT: {verdict}")

    try:
        from xai_report import write_xai
        table = (f"ESN baseline v{__version__} (Li et al. 2026 RC: N={RC_NEURONS}, leak={RC_LEAK}, "
                 f"sr={RC_SPECTRAL_RADIUS}, is={RC_INPUT_SCALING}, lags={a.lags})\n"
                 + B.render_ladder(qm, ladder) + "\n"
                 f"  median {med:.4f} (IQR {q1:.4f}-{q3:.4f})  corr {cm:.3f}  MZ {mz_b:.3f} ({calib})")
        write_xai(__file__, "ESN baseline -- Li et al. (2026) classical reservoir replication",
                  headline=verdict,
                  purpose=("Faithful replication of the published classical reservoir (RC) "
                           "benchmark on the same S&P realized-volatility task, so quantum "
                           "advantage = QRC beating this RC and HAR."),
                  inputs=f"scaling_lib.load_task(); lags={a.lags}; seeds {SEED_BASE}-{SEED_BASE+a.seeds-1}",
                  method=(f"Li et al. RC design (N={RC_NEURONS}, leak={RC_LEAK}, sr={RC_SPECTRAL_RADIUS}, "
                          f"is={RC_INPUT_SCALING}), FIXED not tuned; robust ridge readout "
                          "(scaling_lib.fit_score_readout); 8 seeds; ladder from config/baselines.py. "
                          "Refs: Li et al. 2026 PRR 8 023028; Bucci 2020 JFE 18(3)."),
                  outputs="esn_baseline_xai.txt", results_table=table, interpretation=verdict)
        print("[esn_baseline] wrote esn_baseline_xai.txt")
    except Exception as e:
        _bi.print("   (xai_report unavailable:", e, ")")

    print(f"\nDONE in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
