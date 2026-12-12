#!/usr/bin/env python3
"""
garch_baseline.py  --  classical GARCH(1,1) FLOOR baseline for finance.
version: 1.1.3

CHANGELOG
  1.1.3  (2026-06-25)  PATCH: writes verified GARCH result to the single source of
         truth (config/config_baseline_db.py record()). No model change; number unchanged.
  1.1.2  (2026-06-21)  UNITS FIX. The pipeline's QLIKE compares realized VARIANCE, not
         volatility: exp(log-RV target) ~ 0.003 on real data = (monthly vol)^2, and the
         HAR baseline (training/02_har_baseline.py) de-norms the same way. v1.1.1 fed a
         conditional SD (volatility) -> a spurious 13.7x scale warning. GARCH now forecasts
         conditional VARIANCE (h, not sqrt(h)) so it is like-for-like with HAR/ESN/QRC.
  1.1.1  (2026-06-21)  Initial. GARCH(1,1), constant mean, normal errors -- the
         canonical Hansen & Lunde (2005) "does anything beat a GARCH(1,1)?" floor.
         Fit by maximum likelihood with the `arch` package (Sheppard) on the monthly
         log-return series; one-step-ahead conditional variance via the explicit GARCH
         recursion on OBSERVED returns with the fitted parameters (same fixed train/test
         split as the ESN, so it is apples-to-apples). Realized volatility is the proxy
         the forecast is scored against (Patton 2011); QLIKE + ladder via config/baselines.py.

WHY GARCH IS DIFFERENT FROM THE ESN (read this):
  Neither anchor paper reports a GARCH number on this task -- Li et al. (2026) and
  Bucci (2020) both use GARCH only as motivation, not as a baseline in their tables.
  So GARCH has NO literature value to replicate here. It is anchored to its own canon
  (Engle 1982; Bollerslev 1986; Hansen & Lunde 2005) and is the classical FLOOR, not a
  benchmark like HAR. GARCH on MONTHLY returns is coarse -- it cannot see the intra-month
  realized information HAR/the reservoir use -- so it is EXPECTED to land near or below
  persistence. That is the correct result: GARCH is the floor the RV-models beat.

REFERENCES (kept in sync with config/baselines.py)
  - Engle, R.F. (1982). Autoregressive conditional heteroscedasticity... Econometrica 50, 987-1007.
  - Bollerslev, T. (1986). Generalized ARCH. J. Econometrics 31, 307-327.  -> GARCH(1,1).
  - Hansen, P.R., & Lunde, A. (2005). A forecast comparison of volatility models: does
    anything beat a GARCH(1,1)? J. Applied Econometrics 20, 873-889.  -> the GARCH floor.
  - Patton, A.J. (2011). Volatility forecast comparison using imperfect proxies.
    J. Econometrics 160, 246-256.  -> RV-as-proxy + QLIKE robustness.
  - Sheppard et al. `arch` (Python) -- the MLE implementation used here.

RUN:
    pip install arch            # one-time, in qnn_env
    python garch_baseline.py
"""
from __future__ import annotations
import sys, time
import builtins as _bi
import numpy as np
from pathlib import Path

__version__ = "1.1.3"


def print(*a, **k):
    _bi.print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]", *a, **k)


ROOT = Path(__file__).resolve().parent
for p in (".", "experiments", "config", "reservoir"):
    sys.path.insert(0, str(ROOT / p))
import scaling_lib as S
import baselines as B

RETURNS_NPZ = ROOT / "data" / "processed" / "sp500_returns.npz"


def load_returns(n_expected):
    z = np.load(RETURNS_NPZ, allow_pickle=True)
    r = z["ret"].astype(float)
    if len(r) != n_expected:
        print(f"  WARNING: returns length {len(r)} != RV length {n_expected}; aligning tail.")
        r = r[-n_expected:] if len(r) > n_expected else np.concatenate([np.zeros(n_expected-len(r)), r])
    return r


def fit_garch11(ret_train_pct):
    """Faithful GARCH(1,1), constant mean, normal errors, via arch MLE.
       Returns (mu, omega, alpha, beta) in PERCENT-return units."""
    from arch import arch_model
    am = arch_model(ret_train_pct, mean="Constant", vol="GARCH", p=1, q=1, dist="normal")
    res = am.fit(disp="off")
    pr = res.params
    return float(pr["mu"]), float(pr["omega"]), float(pr["alpha[1]"]), float(pr["beta[1]"]), res


def garch_cond_var(ret_pct, mu, omega, alpha, beta):
    """One-step-ahead conditional VARIANCE at every t from the explicit GARCH recursion on
       OBSERVED returns: h_t = omega + alpha*(r_{t-1}-mu)^2 + beta*h_{t-1}.
       h_t depends only on info up to t-1 -> a genuine one-step-ahead forecast.
       Returns conditional variance in RAW (decimal^2) units -- the SAME scale as the
       pipeline's realized-VARIANCE proxy, so QLIKE is like-for-like with HAR/ESN/QRC."""
    n = len(ret_pct)
    uncond = omega / max(1e-9, (1.0 - alpha - beta)) if (alpha + beta) < 1 else np.var(ret_pct)
    h = np.empty(n); h[0] = uncond
    for t in range(1, n):
        eps = ret_pct[t-1] - mu
        h[t] = omega + alpha * eps * eps + beta * h[t-1]
    return h / 10000.0          # percent^2 conditional variance -> raw (decimal^2) variance


def main():
    t0 = time.time()
    print(f"GARCH BASELINE v{__version__} -- GARCH(1,1) classical FLOOR (Hansen & Lunde 2005).")
    print("  WHAT: fit GARCH(1,1) by MLE on monthly log-returns, forecast conditional")
    print("        VARIANCE one step ahead, score it against the realized-VARIANCE proxy with QLIKE.")
    print("  WHY FLOOR (not benchmark): neither anchor paper runs GARCH here; monthly GARCH")
    print("        is coarse, so landing near/below persistence is the EXPECTED, correct result.\n")

    try:
        import arch  # noqa: F401
    except Exception:
        _bi.print("\n[garch_baseline] The `arch` package is required but not installed.")
        _bi.print("    Install it in qnn_env:   pip install arch")
        _bi.print("    Then re-run:             python garch_baseline.py\n")
        sys.exit(1)

    task = S.load_task(); nm, ns = task["norm"]
    y = task["y"].astype(float); T = len(y)
    valid = np.isfinite(y)
    tem = task["test"] & valid; trm = task["train"] & valid
    rv_true = np.exp(y * ns + nm)                       # realized VOL (proxy)
    ret = load_returns(T)
    b = task["baselines"]; har = b["har"]

    print("  Fitting GARCH(1,1) on the training window (arch MLE)...")
    ret_pct = ret * 100.0
    mu, omega, alpha, beta, res = fit_garch11(ret_pct[trm])
    persist = alpha + beta
    print(f"      params: mu={mu:.4f}  omega={omega:.4f}  alpha={alpha:.4f}  beta={beta:.4f}")
    print(f"      persistence alpha+beta = {persist:.4f}  "
          f"({'stationary' if persist < 1 else 'NON-stationary (check data)'})")

    rv_pred = garch_cond_var(ret_pct, mu, omega, alpha, beta)  # raw conditional VARIANCE, all t

    # --- scale sanity check: GARCH variance vs the pipeline's realized-VARIANCE proxy ---
    mt = float(np.mean(rv_pred[tem])); mr = float(np.mean(rv_true[tem]))
    ratio = mt / mr if mr > 0 else float("inf")
    # Band is wide on purpose: GARCH (monthly-return) variance and realized variance
    # legitimately differ by up to ~3x; the guard targets the ~10x VARIANCE-vs-VOL units error.
    if 0.3 <= ratio <= 3.0:
        scale_msg = f"OK ({ratio:.2f}x): same (variance) scale -> QLIKE is fair (a sub-1x ratio is normal)."
    else:
        scale_msg = (f"** WARNING ({ratio:.2f}x): GARCH variance and RV proxy differ by ~10x -- likely a "
                     f"variance-vs-volatility units error. Do not trust the QLIKE until resolved. **")
    print(f"      scale check: mean GARCH var={mt:.6f} vs mean RV var={mr:.6f} -> {scale_msg}")

    q = S.qlike(rv_true[tem], rv_pred[tem])
    corr = float(np.corrcoef(rv_true[tem], rv_pred[tem])[0, 1])
    # MZ slope (guard against a degenerate/flat forecast -> ill-conditioned polyfit)
    if np.isfinite(corr) and np.std(rv_pred[tem]) > 1e-9:
        bm, am_ = np.polyfit(rv_pred[tem], rv_true[tem], 1); bm = float(bm)
    else:
        bm = float("nan")
    calib = "well-calibrated" if 0.7 < bm < 1.3 else "biased (mis-scaled)"

    ladder = B.ordered_ladder(har, b["persistence"], b["train_mean"])
    st = B.standing(q, har, b["persistence"], b["train_mean"])

    print("")
    print("=" * 78)
    print("GARCH(1,1) RESULT -- in plain language")
    print("=" * 78)
    print(f"  QLIKE = {q:.4f}   (lower is better)   corr={corr:.3f}   MZ slope b={bm:.2f} -> {calib}")
    print("")
    print(B.render_ladder(q, ladder))
    print(f"\n  OVERALL: {st['status']}  ({st['vs_har_pct']:+.1f}% vs HAR benchmark)")
    print("  reminder: GARCH is the FLOOR. Near/below persistence is the EXPECTED outcome;")
    print("  the value of this rung is to show how far the RV-models (HAR, ESN, QRC) climb above it.")
    print("=" * 78)

    verdict = (f"GARCH(1,1) floor (Hansen-Lunde canonical, arch MLE): QLIKE={q:.4f}, "
               f"{st['vs_har_pct']:+.1f}% vs HAR, {st['status']}. alpha+beta={persist:.3f}, "
               f"corr={corr:.2f}, MZ slope {bm:.2f} ({calib}). Scale check {ratio:.2f}x. "
               f"No literature GARCH number on this task; anchored to Bollerslev 1986 / Hansen-Lunde 2005.")
    print(f"\n[garch_baseline] SO WHAT: {verdict}")

    # --- record verified result into the SINGLE SOURCE OF TRUTH (config_baseline_db) ---
    from config_baseline_db import record
    record("GARCH(1,1)", qlike=q, n_train=int(trm.sum()), n_test=int(tem.sum()),
           role="classical floor", source=__file__,
           notes=f"Hansen-Lunde; arch MLE; alpha+beta={persist:.3f}")

    try:
        from xai_report import write_xai
        table = (f"GARCH(1,1) v{__version__} (constant mean, normal; arch MLE)\n"
                 f"  params mu={mu:.4f} omega={omega:.4f} alpha={alpha:.4f} beta={beta:.4f} "
                 f"(alpha+beta={persist:.3f})\n" + B.render_ladder(q, ladder) +
                 f"\n  corr {corr:.3f}  MZ {bm:.3f} ({calib})  scale {ratio:.2f}x")
        write_xai(__file__, "GARCH(1,1) classical floor baseline",
                  headline=verdict,
                  purpose=("Canonical GARCH(1,1) floor (Hansen-Lunde) on monthly returns, scored "
                           "against RV; shows how far the RV-models rise above the classical floor."),
                  inputs=f"sp500_returns.npz (monthly log-returns); scaling_lib.load_task RV proxy + split",
                  method=("GARCH(1,1) constant-mean normal, MLE via arch; explicit one-step conditional-SD "
                          "recursion on observed returns, fixed split; RV-as-proxy QLIKE (Patton 2011); "
                          "ladder from config/baselines.py. Refs: Engle 1982, Bollerslev 1986, Hansen-Lunde 2005."),
                  outputs="garch_baseline_xai.txt", results_table=table, interpretation=verdict)
        print("[garch_baseline] wrote garch_baseline_xai.txt")
    except Exception as e:
        _bi.print("   (xai_report unavailable:", e, ")")

    print(f"\nDONE in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
