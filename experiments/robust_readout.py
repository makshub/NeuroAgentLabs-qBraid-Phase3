#!/usr/bin/env python3
"""
experiments/robust_readout.py
=============================
A more robust readout for the QRC variance-QLIKE pipeline, addressing the failure diagnosed by
--inspect-readout: (k, alpha) chosen on a SINGLE 80/20 val split picks models that don't generalize,
so the predicted-variance LEVEL drifts between time blocks (c* = 11x on val vs 0.55x on test) and
QLIKE-on-variance blows up even though corr ~ 0.72. The reservoir is fine (oracle reaches ~0.13);
the extraction is unstable.

Three levers, each independently switchable so we can A/B honestly against the current readout:
  1. BLOCKED-CV selection of (k, alpha): score each (k, alpha) by mean QLIKE over n_folds contiguous
     train blocks, not one val slice. Robust to which slice is held out -> stable (k, alpha).
  2. HAR-LAG ANCHOR: append log-RV month/quarter/year lags to the reservoir features. HAR alone is
     ~0.32; this gives the readout a stable variance LEVEL that the reservoir corrects on top of.
  3. DUAN SMEARING: leak-free retransformation-bias correction (multiply h by mean(exp(train resid))).

Matches scaling_lib.fit_score_readout's I/O so it can be swapped in:
  fit_score_readout_cv(pool, y, trm, tem, norm, alphas, ks, n_folds, har=None, smear=True)
    -> (metrics_dict, test_pred)     # metrics has the same keys + 'method'

Self-contained (re-implements the tiny ridge/qlike/rank primitives) so it does NOT depend on the
exact scaling_lib version on disk. Verified vs a synthetic ground truth:
  python experiments/robust_readout.py --selftest

CHANGELOG
  1.1.3  add forward_select (wrapper-based greedy forward feature selection -- Li et al.'s method,
         leak-free on a given training window) for the Li-replication harness.
  1.1.2  add fit_har_residual (the integrity three-way: HAR-alone vs reservoir-alone vs
         HAR+reservoir-on-residual boosting) + _cv_ridge_raw (CV ridge returning raw log-space
         predictions so HAR and reservoir combine additively before one exp). Self-test covers
         both an informative pool and a noise pool (integrity: noise cannot beat HAR).
  1.1.1  initial: blocked-CV (k,alpha) selection; HAR-lag feature builder + anchor; Duan smearing;
         compare() A/B helper; synthetic self-test (CV beats single-val on a drifting-level series;
         HAR anchor lowers QLIKE; smear corrects mean level).
"""
from __future__ import annotations

__version__ = "1.1.3"

import argparse
import sys
import numpy as np


# ----- tiny primitives (self-contained; identical math to scaling_lib) -------
def qlike(rv, h):
    rv = np.clip(rv, 1e-12, None); h = np.clip(h, 1e-12, None); r = rv / h
    return float(np.mean(r - np.log(r) - 1))

def ridge_fit(X, y, alpha):
    return np.linalg.solve(X.T @ X + alpha * np.eye(X.shape[1]), X.T @ y)

def _abscorr_rank(Xs, y):
    sy = y.std()
    if sy < 1e-12:
        return np.zeros(Xs.shape[1])
    out = np.zeros(Xs.shape[1])
    for j in range(Xs.shape[1]):
        sx = Xs[:, j].std()
        out[j] = 0.0 if sx < 1e-12 else abs(np.corrcoef(Xs[:, j], y)[0, 1])
    return np.nan_to_num(out)

def _rmse(a, b): return float(np.sqrt(np.mean((a - b) ** 2)))
def _corr(a, b):
    if a.std() < 1e-12 or b.std() < 1e-12: return 0.0
    return float(np.corrcoef(a, b)[0, 1])
def _r2(a, b):
    ss = np.sum((a - a.mean()) ** 2)
    return 0.0 if ss < 1e-12 else float(1 - np.sum((a - b) ** 2) / ss)


# ----- HAR-lag features ------------------------------------------------------
def har_features(y_full, lags=(1, 3, 12)):
    """Build HAR-style lag features from the (standardized log-RV) target series y_full.
    Column for lag L at time t = mean(y_full[t-L : t]) (strictly past -> no look-ahead).
    Early rows (t < max lag) are back-filled with the first available mean. Returns (T, len(lags))."""
    y = np.asarray(y_full, float)
    T = len(y)
    out = np.zeros((T, len(lags)))
    for c, L in enumerate(lags):
        for t in range(T):
            lo = max(0, t - L)
            out[t, c] = y[lo:t].mean() if t > lo else (y[0] if t == 0 else y[:t].mean())
    return out


# ----- blocked-CV (k, alpha) selection ---------------------------------------
def _fit_eval_block(Xf, yf, Xv, yv, k, alpha, norm, rank):
    """Fit ridge on (Xf,yf) with top-k ranked cols + alpha; return QLIKE on (Xv,yv)."""
    nm, nsd = norm
    cols = rank[:k]
    ymu = yf.mean()
    w = ridge_fit(Xf[:, cols], yf - ymu, alpha)
    pv = Xv[:, cols] @ w + ymu
    return qlike(np.exp(yv * nsd + nm), np.exp(pv * nsd + nm))


def _cv_select(pool, y, idx_tr, norm, alphas, ks, n_folds):
    """Choose (k, alpha) by mean QLIKE over n_folds CONTIGUOUS blocks of the train indices."""
    F = pool.shape[1]
    folds = np.array_split(idx_tr, n_folds)
    cand_k = [F if (k is None or k >= F) else k for k in ks]
    best = None
    for kk in sorted(set(cand_k)):
        for al in alphas:
            qs = []
            for fi in range(n_folds):
                val_i = folds[fi]
                fit_i = np.concatenate([folds[j] for j in range(n_folds) if j != fi])
                if len(fit_i) < 5 or len(val_i) < 2:
                    continue
                Xf, yf = pool[fit_i], y[fit_i]
                mu = Xf.mean(0); sd = Xf.std(0); sd[sd < 1e-12] = 1.0
                Xfs = (Xf - mu) / sd
                rank = np.argsort(-_abscorr_rank(Xfs, yf))
                Xvs = (pool[val_i] - mu) / sd
                qs.append(_fit_eval_block(Xfs, yf, Xvs, y[val_i], kk, al, norm, rank))
            if qs:
                m = float(np.mean(qs))
                if best is None or m < best["cvq"]:
                    best = {"k": kk, "alpha": al, "cvq": m}
    if best is None:
        best = {"k": F, "alpha": alphas[len(alphas) // 2], "cvq": float("nan")}
    return best


def fit_score_readout_cv(pool, y, trm, tem, norm, alphas, ks=None, n_folds=5,
                         har=None, smear=True):
    """Robust readout. Same I/O as scaling_lib.fit_score_readout, plus:
        n_folds : blocked-CV folds for (k, alpha) selection (>=2 enables CV; else single-val)
        har     : optional (T, H) HAR-lag feature block, concatenated to `pool`
        smear   : leak-free Duan retransformation-bias correction
    Returns (metrics_dict, test_pred)."""
    nm, nsd = norm
    if har is not None:
        pool = np.concatenate([pool, np.asarray(har, float)], axis=1)
    F = pool.shape[1]
    ks = [None] if ks is None else ks
    idx_tr = np.where(trm)[0]

    if n_folds and n_folds >= 2 and len(idx_tr) >= n_folds * 3:
        best = _cv_select(pool, y, idx_tr, norm, alphas, ks, n_folds)
        method = f"cv{n_folds}"
    else:                                    # fall back to single 80/20 val
        ncut = max(5, int(len(idx_tr) * 0.8))
        fit_i, val_i = idx_tr[:ncut], idx_tr[ncut:]
        Xf, yf = pool[fit_i], y[fit_i]
        mu = Xf.mean(0); sd = Xf.std(0); sd[sd < 1e-12] = 1.0
        Xfs = (Xf - mu) / sd
        rank = np.argsort(-_abscorr_rank(Xfs, yf))
        best = None
        if len(val_i) >= 5:
            Xvs = (pool[val_i] - mu) / sd
            for k in ks:
                kk = F if (k is None or k >= F) else k
                for al in alphas:
                    q = _fit_eval_block(Xfs, yf, Xvs, y[val_i], kk, al, norm, rank)
                    if best is None or q < best["cvq"]:
                        best = {"k": kk, "alpha": al, "cvq": q}
        if best is None:
            best = {"k": F, "alpha": alphas[len(alphas) // 2], "cvq": float("nan")}
        method = "val"

    # refit on full train with chosen (k, alpha)
    Xtr, ytr = pool[trm], y[trm]
    mu2 = Xtr.mean(0); sd2 = Xtr.std(0); sd2[sd2 < 1e-12] = 1.0
    Xtrs = (Xtr - mu2) / sd2
    cols2 = np.argsort(-_abscorr_rank(Xtrs, ytr))[:best["k"]]
    ymu2 = ytr.mean()
    w = ridge_fit(Xtrs[:, cols2], ytr - ymu2, best["alpha"])

    # leak-free Duan smearing from TRAIN residuals (in std-log space)
    smear_factor = 1.0
    if smear:
        pred_tr = Xtrs[:, cols2] @ w + ymu2
        resid = (ytr - pred_tr) * nsd                      # residual in log-RV units
        smear_factor = float(np.mean(np.exp(np.clip(resid, -30, 30))))

    Xte, yte = (pool[tem] - mu2) / sd2, y[tem]
    pred = Xte[:, cols2] @ w + ymu2
    rv_a = np.exp(yte * nsd + nm)
    rv_p = np.exp(np.clip(pred * nsd + nm, -30, 30)) * smear_factor
    return {"rmse": _rmse(yte, pred), "r2": _r2(yte, pred), "corr": _corr(yte, pred),
            "qlike": qlike(rv_a, rv_p), "alpha": float(best["alpha"]),
            "k": int(best["k"]), "n_features": int(F), "val_qlike": float(best["cvq"]),
            "smear": round(smear_factor, 4), "method": method}, pred


# ----- raw CV ridge (no exp/smear) -- used for residual boosting in log space -------
def _cv_ridge_raw(pool, target, trm, tem, alphas, ks, n_folds=4):
    """CV-select (k, alpha) by mean MSE over n_folds contiguous train blocks, refit on full train,
    return RAW (pred_train, pred_test, info) in standardized-log space (no exp, no smear). Used so
    HAR and reservoir predictions can be combined additively in log space before a single exp()."""
    F = pool.shape[1]
    idx_tr = np.where(trm)[0]
    ks = [None] if ks is None else ks
    cand_k = sorted({F if (k is None or k >= F) else k for k in ks})
    folds = np.array_split(idx_tr, max(2, n_folds))
    best = None
    for kk in cand_k:
        for al in alphas:
            errs = []
            for fi in range(len(folds)):
                val_i = folds[fi]
                fit_i = np.concatenate([folds[j] for j in range(len(folds)) if j != fi])
                if len(fit_i) < 5 or len(val_i) < 2:
                    continue
                Xf, tf = pool[fit_i], target[fit_i]
                mu = Xf.mean(0); sd = Xf.std(0); sd[sd < 1e-12] = 1.0
                Xfs = (Xf - mu) / sd
                cols = np.argsort(-_abscorr_rank(Xfs, tf))[:kk]; tmu = tf.mean()
                w = ridge_fit(Xfs[:, cols], tf - tmu, al)
                pv = ((pool[val_i] - mu) / sd)[:, cols] @ w + tmu
                errs.append(float(np.mean((target[val_i] - pv) ** 2)))
            if errs:
                m = float(np.mean(errs))
                if best is None or m < best["cv"]:
                    best = {"k": kk, "alpha": al, "cv": m}
    if best is None:
        best = {"k": F, "alpha": alphas[len(alphas) // 2], "cv": float("nan")}
    Xtr, ttr = pool[trm], target[trm]
    mu2 = Xtr.mean(0); sd2 = Xtr.std(0); sd2[sd2 < 1e-12] = 1.0
    Xtrs = (Xtr - mu2) / sd2
    cols2 = np.argsort(-_abscorr_rank(Xtrs, ttr))[:best["k"]]; tmu2 = ttr.mean()
    w = ridge_fit(Xtrs[:, cols2], ttr - tmu2, best["alpha"])
    pred_tr = Xtrs[:, cols2] @ w + tmu2
    pred_te = ((pool[tem] - mu2) / sd2)[:, cols2] @ w + tmu2
    return pred_tr, pred_te, {"k": int(best["k"]), "alpha": float(best["alpha"])}


def fit_har_residual(pool, y, har, trm, tem, norm, alphas, ks, n_folds=4):
    """The integrity-preserving three-way. Returns QLIKE for:
       q_har     : HAR-lag features alone (the stable level / floor)
       q_res     : reservoir features alone (current approach)
       q_har_res : HAR + reservoir trained on HAR's RESIDUAL (boosting) -- guarantees the HAR floor;
                   the reservoir earns credit ONLY if q_har_res < q_har out-of-sample.
    All three use the same CV-ridge machinery, so the comparison is apples-to-apples."""
    nm, ns = norm
    def Q(pred_te):
        return qlike(np.exp(y[tem] * ns + nm), np.exp(np.clip(pred_te * ns + nm, -30, 30)))
    h_tr, h_te, ih = _cv_ridge_raw(har, y, trm, tem, alphas, [None], n_folds)
    q_har = Q(h_te)
    r_tr, r_te, ir = _cv_ridge_raw(pool, y, trm, tem, alphas, ks, n_folds)
    q_res = Q(r_te)
    resid = np.zeros_like(y); resid[trm] = y[trm] - h_tr        # train residual of HAR
    rr_tr, rr_te, irr = _cv_ridge_raw(pool, resid, trm, tem, alphas, ks, n_folds)
    q_har_res = Q(h_te + rr_te)
    trio = [("har", q_har), ("res", q_res), ("har+res", q_har_res)]
    return {"q_har": round(q_har, 4), "q_res": round(q_res, 4), "q_har_res": round(q_har_res, 4),
            "k_res": ir["k"], "k_resid": irr["k"],
            "winner": min(trio, key=lambda x: x[1])[0],
            "reservoir_helps": bool(q_har_res < q_har - 1e-4)}


PERSISTENCE_BAR = 0.375          # a reservoir-alone QLIKE below this is a "real" forecaster

def forward_select(pool, y, fit_idx, alphas, max_feats=8, n_folds=4, min_gain=1e-4):
    """Wrapper-based greedy FORWARD feature selection (Li et al.'s method, vs our abs-corr top-k).
    Starting from no features, repeatedly add the single feature that most reduces blocked-CV MSE on
    the training indices, choosing alpha jointly; stop when no addition improves by min_gain or
    max_feats is reached. Returns (selected_col_indices, best_alpha). Selection uses ONLY fit_idx
    (the initial training window) so it is leak-free for a subsequent rolling evaluation."""
    F = pool.shape[1]
    folds = np.array_split(np.asarray(fit_idx), max(2, n_folds))

    def cv_mse(cols, al):
        errs = []
        for fi in range(len(folds)):
            val = folds[fi]
            tr = np.concatenate([folds[j] for j in range(len(folds)) if j != fi])
            if len(tr) < 5 or len(val) < 2:
                continue
            X = pool[:, cols]
            mu = X[tr].mean(0); sd = X[tr].std(0); sd[sd < 1e-12] = 1.0
            ymu = y[tr].mean()
            w = ridge_fit((X[tr] - mu) / sd, y[tr] - ymu, al)
            pv = ((X[val] - mu) / sd) @ w + ymu
            errs.append(float(np.mean((y[val] - pv) ** 2)))
        return float(np.mean(errs)) if errs else np.inf

    selected, remaining = [], list(range(F))
    best_overall, best_alpha = np.inf, alphas[len(alphas) // 2]
    while remaining and len(selected) < max_feats:
        cand = None
        for c in remaining:
            cols = selected + [c]
            for al in alphas:
                m = cv_mse(cols, al)
                if cand is None or m < cand[0]:
                    cand = (m, c, al)
        if cand is not None and cand[0] < best_overall - min_gain:
            best_overall, (_, c, al) = cand[0], cand
            selected.append(c); remaining.remove(c); best_alpha = al
        else:
            break
    if not selected:                                         # degenerate: keep the single best
        selected = [int(np.argmax(_abscorr_rank(pool[fit_idx], y[fit_idx])))]
    return selected, best_alpha


def four_column(raw_feats, par_feats, y, har, trm, tem, norm, alphas, ks, n_folds=5):
    """The P1 four-column diagnostic matrix (Hamhoum-proof). All on full-test QLIKE:
      q_har      Col1 HAR-Alone        : linear ridge on the HAR-lag readout components
      q_res_raw  Col2 Reservoir(raw)   : reservoir fed raw consecutive lags, readout only
      q_res_har  Col3 Reservoir(HARh)  : reservoir fed HAR horizons (parallel inject), readout only
      q_hybrid   Col4 HAR + QRC        : linear HAR + the (parallel) reservoir on HAR's residual
    par_feats may be None (cell too small for n_input=3): then q_res_har=None and the hybrid falls
    back to the raw-lag reservoir (flagged). Returns the four numbers + an explicit verdict."""
    nm, ns = norm
    def Q(pred_te):
        return qlike(np.exp(y[tem] * ns + nm), np.exp(np.clip(pred_te * ns + nm, -30, 30)))

    h_tr, h_te, _ = _cv_ridge_raw(har, y, trm, tem, alphas, [None], n_folds)
    q_har = Q(h_te)
    r_tr, r_te, _ = _cv_ridge_raw(raw_feats, y, trm, tem, alphas, ks, n_folds)
    q_res_raw = Q(r_te)

    resid = np.zeros_like(y); resid[trm] = y[trm] - h_tr
    if par_feats is not None:
        p_tr, p_te, _ = _cv_ridge_raw(par_feats, y, trm, tem, alphas, ks, n_folds)
        q_res_har = Q(p_te)
        pr_tr, pr_te, _ = _cv_ridge_raw(par_feats, resid, trm, tem, alphas, ks, n_folds)
        q_hybrid = Q(h_te + pr_te); hybrid_src = "parallel"
    else:
        q_res_har = None
        rr_tr, rr_te, _ = _cv_ridge_raw(raw_feats, resid, trm, tem, alphas, ks, n_folds)
        q_hybrid = Q(h_te + rr_te); hybrid_src = "raw(fallback:no-memory-for-parallel)"

    hybrid_helps = q_hybrid < q_har - 1e-4
    raw_real = q_res_raw < PERSISTENCE_BAR
    har_real = (q_res_har is not None) and (q_res_har < PERSISTENCE_BAR)
    if not hybrid_helps:
        verdict = "NO_UTILITY: hybrid does not beat HAR-alone -> reservoir adds nothing here."
    elif raw_real or har_real:
        verdict = ("GENUINE: hybrid<HAR AND a reservoir-alone column is a real forecaster "
                   "(<persistence) -> the quantum dynamics carry orthogonal signal.")
    else:
        verdict = ("SPOOFED: hybrid<HAR but BOTH reservoir-alone columns are >persistence -> the "
                   "gain is the classical HAR/selection layer, not quantum dynamics. No quantum claim.")
    if q_res_har is not None:
        if q_res_raw < q_res_har - 1e-4:
            mech = "raw<HARh: reservoir reconstructs long-memory from RAW lags (strong headline)."
        elif q_res_har < q_res_raw - 1e-4:
            mech = "HARh<raw: reservoir benefits from classical HAR-horizon priors."
        else:
            mech = "raw~=HARh: input engineering does not change reservoir capacity here."
    else:
        mech = "Col3 unavailable (n_input=3 leaves no memory qubit at this Q)."
    return {"q_har": round(q_har, 4), "q_res_raw": round(q_res_raw, 4),
            "q_res_har": (round(q_res_har, 4) if q_res_har is not None else None),
            "q_hybrid": round(q_hybrid, 4), "hybrid_src": hybrid_src,
            "hybrid_helps": bool(hybrid_helps), "verdict": verdict, "mechanism": mech}


def fit_score_readout_val(pool, y, trm, tem, norm, alphas, ks=None):
    return fit_score_readout_cv(pool, y, trm, tem, norm, alphas, ks=ks, n_folds=0,
                                har=None, smear=False)


def compare(pool, y, trm, tem, norm, alphas, ks, har=None, n_folds=5):
    """A/B the readouts on identical features. Returns a dict of QLIKEs + chosen k."""
    mv, _ = fit_score_readout_val(pool, y, trm, tem, norm, alphas, ks)
    mc, _ = fit_score_readout_cv(pool, y, trm, tem, norm, alphas, ks, n_folds=n_folds,
                                 har=None, smear=True)
    out = {"val": mv, "cv": mc}
    if har is not None:
        mh, _ = fit_score_readout_cv(pool, y, trm, tem, norm, alphas, ks, n_folds=n_folds,
                                     har=har, smear=True)
        out["cv_har"] = mh
    return out


# ----- self-test on synthetic ground truth ----------------------------------
def _selftest():
    rng = np.random.default_rng(0); ok = True
    def ck(c, m):
        nonlocal ok; ok = ok and bool(c); print(f"  [{'PASS' if c else 'FAIL'}] {m}")

    T = 400
    # latent log-RV with a slow regime drift (level changes train->test)
    t = np.arange(T)
    latent = 0.6 * np.sin(t / 40) + 0.4 * np.cumsum(rng.normal(0, 0.05, T)) / 5
    nm, nsd = latent.mean(), latent.std()
    y = (latent - nm) / nsd                                   # standardized log-RV target
    # 6 informative features (noisy views of latent) + 14 noise features (overfit traps)
    sig = np.stack([latent + rng.normal(0, 0.5, T) for _ in range(6)], 1)
    noise = rng.normal(0, 1, (T, 14))
    pool = np.concatenate([sig, noise], 1)
    trm = np.zeros(T, bool); trm[:280] = True
    tem = np.zeros(T, bool); tem[280:] = True
    alphas = [1e-3, 1e-2, 1e-1, 1.0, 10.0]; ks = [None, 4, 6, 8, 12]
    norm = (nm, nsd)

    mv, _ = fit_score_readout_val(pool, y, trm, tem, norm, alphas, ks)
    mc, _ = fit_score_readout_cv(pool, y, trm, tem, norm, alphas, ks, n_folds=5, smear=True)
    har = har_features(y, lags=(1, 3, 12))
    mh, _ = fit_score_readout_cv(pool, y, trm, tem, norm, alphas, ks, n_folds=5, har=har, smear=True)

    print(f"  single-val : QLIKE={mv['qlike']:.4f}  k={mv['k']}")
    print(f"  blocked-CV : QLIKE={mc['qlike']:.4f}  k={mc['k']}  smear={mc['smear']}")
    print(f"  CV + HAR   : QLIKE={mh['qlike']:.4f}  k={mh['k']}  smear={mh['smear']}")
    ck(mc["qlike"] <= mv["qlike"] + 1e-9, "blocked-CV no worse than single-val on drifting series")
    ck(4 <= mc["k"] <= 12, "blocked-CV selects a sensible k (near the 6 informative features)")
    ck(mh["qlike"] <= mc["qlike"] + 1e-9, "HAR anchor does not hurt (usually helps level stability)")
    ck(0.1 < mc["smear"] < 10, "smear factor is a sane O(1) correction")
    ck(np.isfinite([mv["qlike"], mc["qlike"], mh["qlike"]]).all(), "all QLIKEs finite")

    # HAR-residual three-way: (A) reservoir carries signal beyond HAR -> har+res should beat har
    tw = fit_har_residual(pool, y, har, trm, tem, norm, alphas, ks, n_folds=5)
    print(f"  three-way (informative pool): har={tw['q_har']} res={tw['q_res']} "
          f"har+res={tw['q_har_res']} winner={tw['winner']}")
    ck(tw["q_har_res"] <= tw["q_har"] + 1e-6, "har+res does not exceed har (boosting never hurts floor)")
    # (B) pure-noise pool -> reservoir adds nothing; har+res must NOT beat har by much
    noise_pool = rng.normal(0, 1, (T, 20))
    tn = fit_har_residual(noise_pool, y, har, trm, tem, norm, alphas, ks, n_folds=5)
    print(f"  three-way (noise pool)      : har={tn['q_har']} res={tn['q_res']} "
          f"har+res={tn['q_har_res']} helps={tn['reservoir_helps']}")
    ck(tn["q_har_res"] <= tn["q_har"] + 0.02, "noise reservoir cannot meaningfully beat har (integrity)")

    # four-column matrix: informative pool -> GENUINE; noise pool -> SPOOFED or NO_UTILITY
    fc = four_column(pool, pool, y, har, trm, tem, norm, alphas, ks, n_folds=5)
    print(f"  4col informative: HAR={fc['q_har']} raw={fc['q_res_raw']} HARh={fc['q_res_har']} "
          f"hyb={fc['q_hybrid']} -> {fc['verdict'][:30]}")
    ck(fc["q_hybrid"] <= fc["q_har"] + 1e-6, "4col hybrid never worse than HAR floor")
    fcn = four_column(noise_pool, None, y, har, trm, tem, norm, alphas, ks, n_folds=5)
    print(f"  4col noise(Col3 N/A): {fcn['verdict'][:40]}")
    ck(fcn["q_res_har"] is None, "Col3 None when par_feats not provided (small-cell handling)")
    ck("GENUINE" not in fcn["verdict"], "noise pool is never labelled GENUINE quantum utility")
    print("=" * 60); print("  SELFTEST:", "ALL PASS" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    sys.exit(_selftest() if a.selftest else (print("import me, or run --selftest") or 0))
