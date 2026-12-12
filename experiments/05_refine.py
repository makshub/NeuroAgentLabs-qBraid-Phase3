#!/usr/bin/env python3
"""
experiments/05_refine.py  --  REFINE phase of the calibration protocol
----------------------------------------------------------------------
Depth left us at HAR parity (champion test QLIKE ~0.329 vs HAR 0.3209) with a clear
train->test regime shift (CV QLIKE ~0.28 << test ~0.33). A single 207-point test block
cannot settle "did we beat HAR". REFINE makes the comparison defensible:

  1. reconstruct the depth CHAMPION's test predictions and HAR-RV's (self-validated to
     reproduce the stored HAR QLIKE);
  2. moving-block BOOTSTRAP confidence intervals on champion QLIKE, HAR QLIKE, and the
     QLIKE GAP (champion - HAR), so we know whether the gap excludes zero;
  3. DIEBOLD-MARIANO test (HAC variance) of equal predictive accuracy vs HAR;
  4. ROLLING-ORIGIN walk-forward (many test windows, readout refit at each origin on
     precomputed features) -> distribution of QLIKE for champion vs HAR vs persistence,
     so one hard regime doesn't decide the verdict.
Only after this do we state an absolute claim vs HAR / Li et al.

    python experiments/05_refine.py
Outputs: data/processed/refine_results.json, experiments/05_refine_xai.txt,
         data/processed/figures/fig7_refine_rolling.png
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scaling_lib as S
qcfg = S.qcfg; B = S.B; dcfg = S.dcfg
PI = np.pi
RNG = np.random.default_rng(qcfg.SEED)


# ---- readouts -----------------------------------------------------------------
import re
def _LM(member):
    if "L" in member and "M" in member:
        return member["L"], member["M"]
    mm = re.match(r"L(\d+)M(\d+)", member["tag"]); return int(mm.group(1)), int(mm.group(2))

def poly_pool(member, task):
    L, M = _LM(member); g, tau = member["g"], member["tau"]
    return S._pools(S._task_features(S.build(L, M, tau, g), task["angles"], L), L+M)["poly"]

def ridge_pred(pool, y, fit_idx, pred_idx, alpha):
    Xtr, ytr = pool[fit_idx], y[fit_idx]
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd < 1e-12] = 1.0
    w = S.ridge_fit((Xtr-mu)/sd, ytr-ytr.mean(), alpha)
    return (pool[pred_idx]-mu)/sd @ w + ytr.mean()

def har_features(LRV):
    """Corsi monthly HAR-RV regressors from a log-RV series: [1, lag1, mean3, mean12]."""
    T = len(LRV); X = np.full((T, 4), np.nan); X[:, 0] = 1.0
    for t in range(12, T):
        X[t, 1] = LRV[t-1]; X[t, 2] = LRV[t-3:t].mean(); X[t, 3] = LRV[t-12:t].mean()
    return X

def har_pred(LRV, fit_idx, pred_idx):
    X = har_features(LRV)
    fi = [i for i in fit_idx if i >= 12]
    b, *_ = np.linalg.lstsq(X[fi], LRV[fi], rcond=None)
    return X[pred_idx] @ b

# ---- stats --------------------------------------------------------------------
def qlike_pts(rv_a, rv_p):
    rv_a = np.clip(rv_a, 1e-12, None); rv_p = np.clip(rv_p, 1e-12, None); r = rv_a/rv_p
    return r - np.log(r) - 1.0

def block_boot(x, Lb=8, Bn=3000):
    n = len(x); k = int(np.ceil(n/Lb)); means = np.empty(Bn)
    for b in range(Bn):
        starts = RNG.integers(0, n-Lb+1, size=k)
        idx = (starts[:, None] + np.arange(Lb)).ravel()[:n]
        means[b] = x[idx].mean()
    return means

def dm_test(d, nlag=None):
    n = len(d); dbar = d.mean(); nlag = nlag or max(1, int(round(n**0.25)))
    g0 = np.mean((d-dbar)**2)
    var = g0 + 2*sum((1-l/(nlag+1))*np.mean((d[l:]-dbar)*(d[:-l]-dbar)) for l in range(1, nlag+1))
    se = np.sqrt(max(var, 1e-18)/n); stat = dbar/se
    # normal approx p-value (two-sided)
    from math import erf
    p = 2*(1-0.5*(1+erf(abs(stat)/np.sqrt(2))))
    return float(stat), float(p), nlag


def main():
    task = S.load_task()
    nm, ns = task["norm"]; har_ref = task["har_qlike"]; bl = task["baselines"]
    wash = qcfg.WASHOUT; y = task["y"]; T = len(y)
    LRV = y*ns + nm
    valid = (np.arange(T) >= wash) & np.isfinite(y)
    trm, tem = task["train"] & valid, task["test"] & valid
    tr_idx, te_idx = np.where(trm)[0], np.where(tem)[0]
    rv_te = np.exp(LRV[te_idx])

    dp = dcfg.PROCESSED_DIR / "depth_results.json"
    if not dp.exists():
        sys.exit("run experiments/04_depth.py first (need depth_results.json).")
    depth = json.loads(dp.read_text())
    members = depth["members"]; champ = depth["champion"]
    winv = np.array([depth["weights_inv_cv"][m["tag"]] for m in members])
    cvq = np.array([m["cv_qlike"] for m in members]); order = np.argsort(cvq)
    top3 = order[:min(3, len(members))]

    print(f"[refine] champion={champ}; reconstructing predictions on the frozen test ...")
    pools = [poly_pool(m, task) for m in members]
    te_preds = np.vstack([ridge_pred(pools[i], y, tr_idx, te_idx, members[i]["alpha"])
                          for i in range(len(members))])

    def strat_pred(mat):
        return {"single_best_byCV": mat[order[0]], "ensemble_mean_all": mat.mean(0),
                "ensemble_wmean_all": (winv/winv.sum()) @ mat,
                "ensemble_mean_top3": mat[top3].mean(0)}[champ]
    qrc_y = strat_pred(te_preds)
    qrc_rv = np.exp(qrc_y*ns + nm)

    # HAR (self-validated)
    har_y = har_pred(LRV, tr_idx, te_idx); har_rv = np.exp(har_y)
    har_recomp = float(qlike_pts(rv_te, har_rv).mean())
    har_ok = abs(har_recomp - har_ref)/har_ref < 0.05
    har_used = har_recomp if har_ok else har_ref
    print(f"[refine] HAR recomputed QLIKE={har_recomp:.4f} vs stored {har_ref:.4f} "
          f"({'MATCH' if har_ok else 'MISMATCH -> DM uses recomputed, flagged'})")

    # bootstrap CIs
    lq = qlike_pts(rv_te, qrc_rv); lh = qlike_pts(rv_te, har_rv); d = lq - lh
    def ci(x): m = block_boot(x); return float(np.percentile(m,2.5)), float(np.percentile(m,97.5))
    qrc_q = float(lq.mean()); qrc_ci = ci(lq); har_ci = ci(lh)
    gap = float(d.mean()); gap_ci = ci(d); dm_stat, dm_p, dm_lag = dm_test(d)
    st = B.standing(qrc_q, har_used, persistence=bl["persistence"], train_mean=bl["train_mean"])

    # rolling-origin walk-forward (refit readout + HAR per origin on precomputed features)
    allv = np.where(valid)[0]; t0 = int(np.searchsorted(allv, te_idx[0]))
    nwin = 6; step = max(8, (len(allv)-t0)//nwin)
    roll = {"qrc": [], "har": [], "persist": [], "origins": []}
    for o in range(t0, len(allv)-1, step):
        fit_pos, win_pos = allv[:o], allv[o:o+step]
        if len(win_pos) < 5: break
        rv_w = np.exp(LRV[win_pos])
        mat = np.vstack([ridge_pred(pools[i], y, fit_pos, win_pos, members[i]["alpha"])
                         for i in range(len(members))])
        qy = strat_pred(mat)
        roll["qrc"].append(float(qlike_pts(rv_w, np.exp(qy*ns+nm)).mean()))
        roll["har"].append(float(qlike_pts(rv_w, np.exp(har_pred(LRV, fit_pos, win_pos))).mean()))
        rvp = np.exp(LRV[win_pos-1])  # persistence
        roll["persist"].append(float(qlike_pts(rv_w, rvp).mean()))
        roll["origins"].append(int(win_pos[0]))
    rq, rh = np.array(roll["qrc"]), np.array(roll["har"])
    roll_win_qrc = int((rq < rh).sum()); roll_n = len(rq)

    out = {"champion": champ, "qrc_qlike": qrc_q, "qrc_ci95": qrc_ci,
           "har_qlike_used": har_used, "har_recomputed": har_recomp, "har_match": har_ok,
           "har_ci95": har_ci, "gap_qrc_minus_har": gap, "gap_ci95": gap_ci,
           "dm_stat": dm_stat, "dm_pvalue": dm_p, "dm_lag": dm_lag, "standing": st,
           "rolling": {**roll, "qrc_mean": float(rq.mean()), "har_mean": float(rh.mean()),
                       "windows_qrc_beats_har": roll_win_qrc, "n_windows": roll_n}}
    (dcfg.PROCESSED_DIR / "refine_results.json").write_text(json.dumps(out, indent=2))

    # figure: rolling QLIKE per window
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        figd = dcfg.PROCESSED_DIR / "figures"; figd.mkdir(parents=True, exist_ok=True)
        x = np.arange(roll_n); fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(x, rq, "o-", label="QRC champion"); ax.plot(x, rh, "s-", label="HAR-RV")
        ax.plot(x, roll["persist"], "^:", color="gray", label="persistence", alpha=0.7)
        ax.set_xlabel("rolling test window (time ->)"); ax.set_ylabel("QLIKE (lower=better)")
        ax.set_title(f"Rolling-origin walk-forward: QRC beats HAR in {roll_win_qrc}/{roll_n} windows")
        ax.legend(fontsize=8); ax.grid(alpha=0.3); fig.tight_layout()
        fig.savefig(figd / "fig7_refine_rolling.png", dpi=130); plt.close(fig)
    except Exception as e:
        print(f"   [figure skipped: {e}]")

    # verdict
    if gap_ci[1] < 0:      verdict = "QRC is SIGNIFICANTLY BETTER than HAR (gap CI below 0)."
    elif gap_ci[0] > 0:    verdict = "HAR is SIGNIFICANTLY BETTER than QRC (gap CI above 0)."
    else:                  verdict = "QRC and HAR are STATISTICALLY INDISTINGUISHABLE (gap CI spans 0)."
    sig = "significant" if dm_p < 0.05 else "not significant"

    ladder = B.ordered_ladder(har_used, persistence=bl["persistence"], train_mean=bl["train_mean"])
    S.write_xai(
        script_file=str(Path(__file__)),
        title="Refine phase -- bootstrap CIs + Diebold-Mariano + rolling-origin (defensible verdict)",
        purpose=("Turn the depth point estimate into a defensible claim: confidence intervals on "
                 "QRC QLIKE and on the QRC-minus-HAR gap, a Diebold-Mariano significance test, and "
                 "a rolling-origin walk-forward so a single regime does not decide the result."),
        inputs={"champion (from depth)": champ,
                "frozen test points": len(te_idx),
                "HAR recomputed / stored": f"{har_recomp:.4f} / {har_ref:.4f} "
                                           f"({'match' if har_ok else 'MISMATCH'})",
                "bootstrap": "moving-block, Lb=8, 3000 resamples",
                "rolling windows": roll_n},
        method=["Reconstruct champion test predictions (poly members + depth alphas, combined per "
                "the champion strategy); recompute HAR-RV and check it reproduces the stored QLIKE.",
                "Per-point QLIKE losses -> moving-block bootstrap CIs for QRC, HAR, and the gap; "
                "Diebold-Mariano test (Newey-West HAC variance) of equal accuracy.",
                "Rolling-origin: refit readout + HAR at several origins on precomputed features; "
                "report QLIKE per window for QRC vs HAR vs persistence."],
        outputs={"data/processed/refine_results.json": "CIs, DM, rolling, standing",
                 "data/processed/figures/fig7_refine_rolling.png": "rolling QLIKE per window",
                 "05_refine_xai.txt": "this file"},
        results_table=(
            f"  FROZEN TEST (n={len(te_idx)}):\n"
            f"    QRC champion QLIKE = {qrc_q:.4f}   95% CI [{qrc_ci[0]:.4f}, {qrc_ci[1]:.4f}]\n"
            f"    HAR-RV       QLIKE = {har_used:.4f}   95% CI [{har_ci[0]:.4f}, {har_ci[1]:.4f}]\n"
            f"    gap (QRC-HAR)      = {gap:+.4f}   95% CI [{gap_ci[0]:+.4f}, {gap_ci[1]:+.4f}]\n"
            f"    Diebold-Mariano    : stat={dm_stat:+.2f}, p={dm_p:.3f} ({sig}), HAC lag={dm_lag}\n\n"
            f"  ROLLING-ORIGIN ({roll_n} windows):\n"
            f"    QRC mean QLIKE={rq.mean():.4f}   HAR mean QLIKE={rh.mean():.4f}   "
            f"QRC wins {roll_win_qrc}/{roll_n} windows\n\n"
            f"  vs the full ladder (frozen test):\n{B.render_ladder(qrc_q, ladder)}"),
        interpretation=[
            f"VERDICT: {verdict}",
            f"Diebold-Mariano: difference in accuracy is {sig} (p={dm_p:.3f}). The gap CI "
            f"[{gap_ci[0]:+.4f}, {gap_ci[1]:+.4f}] {'excludes' if (gap_ci[0]>0 or gap_ci[1]<0) else 'includes'} "
            f"zero.",
            f"Rolling-origin: QRC beats HAR in {roll_win_qrc} of {roll_n} windows (means "
            f"{rq.mean():.4f} vs {rh.mean():.4f}); this exposes the regime sensitivity that a single "
            f"frozen split hides.",
            (f"Status vs ladder: {st['status']} ({st['vs_har_pct']:+.1f}% vs HAR). Honest read: "
             "at this reservoir scale on linear volatility, QRC is at HAR parity -- the defensible "
             "claim is parity, not a win. A real edge needs either the nonlinear-task setting "
             "(where correlators help) or the 10-20 qubit regime on qBraid/IBM."),
        ],
        glossary=["QLIKE lower=better; CI via moving-block bootstrap; gap=QRC-HAR (negative=QRC "
                  "better); Diebold-Mariano tests equal forecast accuracy (p<0.05 = different)."],
        caveats=[("HAR self-check MISMATCH -- DM/gap use the recomputed HAR; reconcile HAR "
                  "definition with training/02 before quoting." if not har_ok else
                  "HAR reproduced within 5% of the stored value -- comparison is consistent."),
                 "Bootstrap assumes weak dependence; block length Lb=8 months. Rolling refits only "
                 "the linear readout (reservoir features are deterministic)."])
    print(f"\n[refine] {verdict}")
    print(f"[refine] gap {gap:+.4f} CI [{gap_ci[0]:+.4f},{gap_ci[1]:+.4f}] | DM p={dm_p:.3f} | "
          f"rolling QRC wins {roll_win_qrc}/{roll_n}")
    print(f"[refine] saved refine_results.json + 05_refine_xai.txt + fig7")


if __name__ == "__main__":
    main()
