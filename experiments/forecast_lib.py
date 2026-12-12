#!/usr/bin/env python3
"""
experiments/forecast_lib.py
---------------------------
Shared forecasting + evaluation helpers for the competition experiments
(06_combine, 07_mnist, 08_multivariate): reconstruct the depth-champion QRC
predictions, a self-validating HAR-RV, per-point QLIKE losses, moving-block
bootstrap CIs, and the Diebold-Mariano test. Keeps one source of truth so the
reports cannot disagree.
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scaling_lib as S
qcfg = S.qcfg; B = S.B; dcfg = S.dcfg
RNG = np.random.default_rng(qcfg.SEED)


# ---- QRC champion reconstruction --------------------------------------------
def _LM(member):
    if "L" in member and "M" in member: return member["L"], member["M"]
    mm = re.match(r"L(\d+)M(\d+)", member["tag"]); return int(mm.group(1)), int(mm.group(2))

def member_pools(members, task):
    out = []
    for m in members:
        L, Mm = _LM(m)
        out.append(S._pools(S._task_features(S.build(L, Mm, m["tau"], m["g"]),
                                             task["angles"], L), L+Mm)["poly"])
    return out

def ridge_pred(pool, y, fit_idx, pred_idx, alpha):
    Xtr, ytr = pool[fit_idx], y[fit_idx]
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd < 1e-12] = 1.0
    w = S.ridge_fit((Xtr-mu)/sd, ytr-ytr.mean(), alpha)
    return (pool[pred_idx]-mu)/sd @ w + ytr.mean()

def champion_combine(mat, depth):
    """Combine member predictions (n_members,n_pts) per depth's champion strategy."""
    members = depth["members"]; champ = depth["champion"]
    cvq = np.array([m["cv_qlike"] for m in members]); order = np.argsort(cvq)
    winv = np.array([depth["weights_inv_cv"][m["tag"]] for m in members])
    top3 = order[:min(3, len(members))]
    return {"single_best_byCV": mat[order[0]], "ensemble_mean_all": mat.mean(0),
            "ensemble_wmean_all": (winv/winv.sum()) @ mat,
            "ensemble_mean_top3": mat[top3].mean(0)}[champ]

def qrc_pred(pools, members, depth, y, fit_idx, pred_idx):
    mat = np.vstack([ridge_pred(pools[i], y, fit_idx, pred_idx, members[i]["alpha"])
                     for i in range(len(members))])
    return champion_combine(mat, depth)


# ---- HAR-RV (self-validating) -----------------------------------------------
def har_features(LRV):
    T = len(LRV); X = np.full((T, 4), np.nan); X[:, 0] = 1.0
    for t in range(12, T):
        X[t, 1] = LRV[t-1]; X[t, 2] = LRV[t-3:t].mean(); X[t, 3] = LRV[t-12:t].mean()
    return X

def har_pred(LRV, fit_idx, pred_idx):
    X = har_features(LRV); fi = [i for i in fit_idx if i >= 12]
    b, *_ = np.linalg.lstsq(X[fi], LRV[fi], rcond=None)
    return X[pred_idx] @ b


# ---- stats ------------------------------------------------------------------
def qlike_pts(rv_a, rv_p):
    rv_a = np.clip(rv_a, 1e-12, None); rv_p = np.clip(rv_p, 1e-12, None); r = rv_a/rv_p
    return r - np.log(r) - 1.0

def block_boot(x, Lb=8, Bn=3000):
    n = len(x); k = int(np.ceil(n/Lb)); m = np.empty(Bn)
    for b in range(Bn):
        s = RNG.integers(0, n-Lb+1, size=k)
        m[b] = x[(s[:, None]+np.arange(Lb)).ravel()[:n]].mean()
    return m

def ci95(x): m = block_boot(x); return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

def dm_test(d, nlag=None):
    n = len(d); db = d.mean(); nlag = nlag or max(1, int(round(n**0.25)))
    g0 = np.mean((d-db)**2)
    var = g0 + 2*sum((1-l/(nlag+1))*np.mean((d[l:]-db)*(d[:-l]-db)) for l in range(1, nlag+1))
    se = np.sqrt(max(var, 1e-18)/n); stat = db/se
    from math import erf
    p = 2*(1-0.5*(1+erf(abs(stat)/np.sqrt(2))))
    return float(stat), float(p), nlag


def load_task_and_depth():
    task = S.load_task()
    dp = dcfg.PROCESSED_DIR / "depth_results.json"
    if not dp.exists():
        sys.exit("run experiments/04_depth.py first (need depth_results.json).")
    return task, json.loads(dp.read_text())
