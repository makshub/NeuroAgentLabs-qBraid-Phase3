#!/usr/bin/env python3
"""
experiments/dirac3_sparse_readout.py
====================================
OFFLINE formulation + classical benchmark of a Dirac-3 best-subset SPARSE READOUT
for the QRC pipeline. STEP 1 of the Dirac-3 investigation: no device, no credits.

WHY (plain language)
  Our readout is a linear regression on reservoir observables. A *rich* readout has
  more features F than we have training months (~569), so plain ridge over-fits --
  the central data-cap problem. Best-subset selection (pick the k most useful,
  least-redundant features, then fit ridge on just those) fights that overfit, but
  it is a hard non-convex combinatorial problem -- exactly what QCi's Dirac-3
  (entropy quantum optimizer, polynomial objective + sum=k constraint) is built for.

WHAT THIS SCRIPT DOES (all offline)
  1. Casts the feature selection as the EXACT objective Dirac-3 would minimise:
        minimise  -sum_i rel_i * s_i  +  beta * sum_{i<j} red_ij * s_i * s_j
        subject to  sum_i s_i = k,    s_i in {0,1}
     where rel_i = corr(feature_i, y)^2 (relevance) and red_ij = corr(i,j)^2
     (redundancy). This is the standard relevance-minus-redundancy QUBO.
  2. Builds the eqc-models PolynomialModel for it and VALIDATES, offline, that the
     polynomial evaluates to the intended objective -- proving the formulation is
     correct before any Dirac-3 time is spent.
  3. Benchmarks three selections on the SAME features/test set, each scored by the
     project's ridge readout + variance-QLIKE:
        (a) ridge on ALL features            (the overfit baseline)
        (b) top-k by |corr| + ridge          (our current readout's selection)
        (c) best-subset QUBO + ridge         (the Dirac-3 target; solved CLASSICALLY
                                              here as the yardstick / go-no-go)
  4. Writes a companion _xai.txt and prints the exact (gated) Dirac-3 call for later.

The GO/NO-GO: if (c) beats (b) on test QLIKE in the overfit regime, a Dirac-3 sparse
readout is worth a real run; if not, we have ruled it out for the price of a laptop.

version: 1.1.1
CHANGELOG
  1.1.1  (2026-06-25) Initial. Offline QUBO formulation + eqc-models PolynomialModel
         build + offline validation + classical 3-way benchmark on a synthetic
         overfit-regime demo (and real reservoir features via --features). Reuses
         robust_readout.qlike/ridge_fit and config_baseline_db params. The Dirac-3
         solve is gated behind --dirac3 (needs qci-client credentials; off by default).
  1.1.2  (2026-06-25) Add --expand pairwise (rich readout: x_i*x_j products -- where
         best-subset selection earns its keep, since the 21-feature base readout does
         not over-fit at 569 months). Add the FAITHFUL real-features path: when the npz
         carries the full readout state (from dirac3_export_features.py), score every
         selection with the project's OWN BASE.readout so QLIKE is apples-to-apples with
         the 0.176 headline. Synthetic demo path unchanged.

RUN
  demo (synthetic overfit regime, runs anywhere, ~seconds):
      python experiments/dirac3_sparse_readout.py --k 6
  real reservoir features (produce the npz first with dirac3_export_features.py):
      python experiments/dirac3_sparse_readout.py --features data/processed/dirac3_features_d2Q6.npz --k 8
  rich readout on real features (the case where Dirac-3 earns its keep):
      python experiments/dirac3_sparse_readout.py --features data/processed/dirac3_features_d2Q6.npz --expand pairwise --k 12
  (later, with QCi credentials) also solve the SAME model on Dirac-3:
      python experiments/dirac3_sparse_readout.py --features ...npz --expand pairwise --k 12 --dirac3
"""
from __future__ import annotations

import argparse
import sys
import time
import builtins as _bi
from itertools import combinations
from pathlib import Path

import numpy as np

__version__ = "1.1.2"

ROOT = Path(__file__).resolve().parent.parent
for p in ("config", "experiments", "reservoir"):
    sys.path.insert(0, str(ROOT / p))

# --- reuse the project's robust machinery (do NOT hand-roll qlike/ridge) ------
from robust_readout import qlike, ridge_fit                      # noqa: E402
try:
    import config_baseline_db as C                               # the single source of truth
    SEED = int(getattr(C, "SEED", 42))
    RIDGE_ALPHAS = list(getattr(C, "RIDGE_ALPHAS", [1e-3, 1e-2, 1e-1, 1.0, 10.0]))
except Exception:                                                # noqa: BLE001
    SEED, RIDGE_ALPHAS = 42, [1e-3, 1e-2, 1e-1, 1.0, 10.0]


def print(*a, **k):                                              # timestamped echo
    _bi.print(f"[{time.strftime('%H:%M:%S')}]", *a, **k)


# =============================================================================
# data: synthetic overfit-regime demo, or real reservoir features
# =============================================================================
def make_demo_pool(n_train=200, n_test=206, n_signal=5, n_redundant=10, n_noise=90, seed=SEED):
    """A regime that exhibits top-k's redundancy trap. A few informative features,
    a block of REDUNDANT near-duplicates of one of them (which all correlate with y,
    so top-k-by-correlation wastes its budget on them), and many pure-noise traps
    (which plain ridge over-fits). Best-subset should spread across the DISTINCT
    informative features and generalise better than both."""
    rng = np.random.default_rng(seed)
    T = n_train + n_test
    t = np.arange(T)
    latent = 0.6 * np.sin(t / 40) + 0.4 * np.cumsum(rng.normal(0, 0.05, T)) / 5
    nm, nsd = latent.mean(), latent.std()
    y = (latent - nm) / nsd                                      # standardized log-RV target
    sig = np.stack([latent + rng.normal(0, 0.6, T) for _ in range(n_signal)], 1)
    base = sig[:, 0:1]                                           # redundant near-duplicates of one signal
    redun = base + rng.normal(0, 0.05, (T, n_redundant))
    noise = rng.normal(0, 1, (T, n_noise))
    pool = np.concatenate([sig, redun, noise], 1)
    trm = np.zeros(T, bool); trm[:n_train] = True
    tem = np.zeros(T, bool); tem[n_train:] = True
    return pool, y, trm, tem, (nm, nsd)


def load_features(npz_path):
    """Real reservoir features. Two accepted schemas:
      SIMPLE (any source): pool (T,F), y (T,), train (T,bool), test (T,bool),
                           norm_mean, norm_std  -> scored with a plain ridge + exp back-transform.
      FAITHFUL (from dirac3_export_features.py): additionally carries y_fit, valid, trm, tem,
                           fit_norm, rv_true, mult, months -> scored with the PROJECT's own
                           BASE.readout so QLIKE is apples-to-apples with the 0.176 headline.
    Returns (pool, payload_dict, faithful: bool)."""
    z = np.load(npz_path, allow_pickle=True)
    keys = set(z.files)
    pool = z["pool"].astype(float)
    if {"y_fit", "valid", "trm", "tem", "fit_norm", "rv_true", "mult", "months"} <= keys:
        pay = {k: z[k] for k in ("y_fit", "valid", "trm", "tem", "fit_norm", "rv_true", "mult", "months")}
        return pool, pay, True
    pay = {"y": z["y"].astype(float), "train": z["train"].astype(bool), "test": z["test"].astype(bool),
           "norm": (float(z["norm_mean"]), float(z["norm_std"]))}
    return pool, pay, False


def expand_pairwise(pool):
    """Rich readout: append all pairwise products x_i*x_j (i<=j) to the base features.
    A base of F observables becomes F + F(F+1)/2 features -- enough to exceed the monthly
    sample cap, which is where best-subset selection (and Dirac-3) earns its keep."""
    F = pool.shape[1]
    cols = [pool]
    for i in range(F):
        for j in range(i, F):
            cols.append((pool[:, i] * pool[:, j])[:, None])
    return np.concatenate(cols, 1)


# =============================================================================
# relevance / redundancy  ->  the QUBO Dirac-3 minimises
# =============================================================================
def _standardize(pool, trm):
    mu = pool[trm].mean(0); sd = pool[trm].std(0); sd[sd < 1e-12] = 1.0
    return (pool - mu) / sd


def relevance_only(pool, y, trm):
    """Cheap per-feature relevance corr(feature, y)^2 on train (vectorized; no FxF matrix).
    Used to pre-filter a large rich pool down to Dirac-3's variable budget."""
    Xs = _standardize(pool, trm)[trm]
    yt = y[trm]; ys = yt.std() or 1.0; yz = (yt - yt.mean()) / ys
    corr = (Xs * yz[:, None]).mean(0)
    return np.nan_to_num(corr ** 2)


def relevance_redundancy(pool, y, trm):
    """rel_i = corr(feature_i, y)^2 on train; red_ij = corr(i,j)^2 on train."""
    Xs = _standardize(pool, trm)
    Xtr, ytr = Xs[trm], y[trm]
    F = Xtr.shape[1]
    rel = np.array([0.0 if Xtr[:, i].std() < 1e-12 else np.corrcoef(Xtr[:, i], ytr)[0, 1] ** 2
                    for i in range(F)])
    Rmat = np.corrcoef(Xtr.T)
    red = np.nan_to_num(Rmat ** 2)
    np.fill_diagonal(red, 0.0)
    return rel, red


def build_selection_qubo(rel, red, beta):
    """Objective (minimise): -sum_i rel_i s_i + beta * sum_{i<j} red_ij s_i s_j.
    Returns linear C (F,) and quadratic J (F,F, strict upper-triangular) coefficients."""
    Cl = -rel.copy()
    J = beta * np.triu(red, k=1)                                 # red is symmetric, diag already 0
    return Cl, J


def qubo_value(Cl, J, s):
    return float(Cl @ s + s @ J @ s)


# =============================================================================
# eqc-models PolynomialModel build + OFFLINE validation (no device)
# =============================================================================
def build_eqc_model(Cl, J):
    """Construct the eqc-models PolynomialModel (degree-2) that Dirac-3 would solve,
    and validate offline that polynomial.evaluate(s) == qubo_value(Cl,J,s). Returns
    (model_or_None, validated: bool, max_abs_err: float). Variables are 1-indexed in
    eqc-models with 0 as padding; a degree-2 monomial is an index pair."""
    F = len(Cl)
    coeffs, indices = [], []
    li = np.nonzero(Cl)[0]                                        # linear terms s_i
    for i in li:
        coeffs.append(float(Cl[i])); indices.append([0, int(i) + 1])
    qi, qj = np.nonzero(J)                                        # quadratic terms s_i s_j (i<j)
    for i, j in zip(qi, qj):
        coeffs.append(float(J[i, j])); indices.append([int(i) + 1, int(j) + 1])
    try:
        from eqc_models.base import PolynomialModel
        model = PolynomialModel(np.array(coeffs, float), np.array(indices, int))
        rng = np.random.default_rng(0)
        err = 0.0
        for _ in range(20):
            s = rng.integers(0, 2, F).astype(float)
            ev = float(np.asarray(model.evaluate(s)).ravel()[0])   # evaluate() returns [value]
            err = max(err, abs(ev - qubo_value(Cl, J, s)))
        return model, err < 1e-6, err
    except Exception as e:                                       # noqa: BLE001
        _bi.print(f"   (eqc-models not available for offline build: {e})")
        return None, False, float("nan")


# =============================================================================
# classical solve of the selection (the Dirac-3 yardstick) + scoring
# =============================================================================
def select_qubo_classical(Cl, J, k):
    """Best-subset of size k minimising the QUBO. Exact (brute force) when the number
    of k-subsets is small; greedy otherwise. Returns the selected index array."""
    F = len(Cl)
    from math import comb
    if comb(F, k) <= 200000:                                     # exact when tractable
        best, best_v = None, np.inf
        for S in combinations(range(F), k):
            s = np.zeros(F); s[list(S)] = 1.0
            v = qubo_value(Cl, J, s)
            if v < best_v:
                best_v, best = v, S
        return np.array(best, int), "exact"
    sel = []                                                     # greedy fallback
    for _ in range(k):
        cand = [i for i in range(F) if i not in sel]
        gains = []
        for i in cand:
            s = np.zeros(F); s[sel + [i]] = 1.0
            gains.append((qubo_value(Cl, J, s), i))
        sel.append(min(gains)[1])
    return np.array(sorted(sel), int), "greedy"


def _val_ridge_qlike(Xtr, ytr, Xte, yte, norm, alphas):
    """Fit ridge with a validation-chosen alpha on Xtr, score variance-QLIKE on Xte."""
    nm, nsd = norm
    n = len(ytr); nv = max(20, int(0.2 * n)); fit, val = slice(0, n - nv), slice(n - nv, n)
    best_a, best_q = alphas[0], np.inf
    for a in alphas:
        w = ridge_fit(Xtr[fit], ytr[fit], a)
        pv = Xtr[val] @ w
        q = qlike(np.exp(ytr[val] * nsd + nm), np.exp(pv * nsd + nm))
        if q < best_q:
            best_q, best_a = q, a
    w = ridge_fit(Xtr, ytr, best_a)
    pred = Xte @ w
    return qlike(np.exp(yte * nsd + nm), np.exp(pred * nsd + nm)), best_a


def score_subset(pool, y, trm, tem, norm, S, alphas):
    """Fit the project ridge readout on feature subset S, return test variance-QLIKE."""
    Xs = _standardize(pool, trm)
    Xtr = np.column_stack([np.ones(trm.sum()), Xs[trm][:, S]])
    Xte = np.column_stack([np.ones(tem.sum()), Xs[tem][:, S]])
    return _val_ridge_qlike(Xtr, y[trm], Xte, y[tem], norm, alphas)


def topk_abscorr(rel, k):
    return np.argsort(-rel)[:k]                                  # rel is corr^2 == |corr| ranking


def faithful_setup(pool, pay):
    """Wire the project's OWN readout (BASE.readout) so real-feature QLIKE is apples-to-apples
    with the 0.176 headline. Returns (score_fn(S)->qlike, y_for_relevance, train_mask_for_relevance)."""
    import qrc_bestprep_05_daily as D5                            # the project's daily script
    BASE = D5.BASE
    T = pool.shape[0]
    y_fit = pay["y_fit"].astype(float)
    valid = pay["valid"].astype(bool); trm = pay["trm"].astype(bool); tem = pay["tem"].astype(bool)
    fit_norm = tuple(np.asarray(pay["fit_norm"], float).ravel())   # (nm, ns)
    rv_true = np.asarray(pay["rv_true"], float); mult = np.asarray(pay["mult"])
    months = np.asarray(pay["months"], int)
    has = np.zeros(T, bool); has[months] = True
    v = valid & has; trv = trm & has; tev = tem & has

    def score(S):
        S = np.asarray(S, int)
        q, _ = BASE.readout(pool[:, S], y_fit, v, trv, tev, RIDGE_ALPHAS, fit_norm, rv_true, mult)
        return float(q)
    return score, y_fit, trv


# =============================================================================
# main
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default=None, help="npz of real reservoir features (else demo)")
    ap.add_argument("--k", type=int, default=6, help="subset size (features to keep)")
    ap.add_argument("--beta", type=float, default=0.5, help="redundancy penalty weight")
    ap.add_argument("--expand", choices=["none", "pairwise"], default="none",
                    help="rich readout: 'pairwise' appends x_i*x_j products (where selection earns its keep)")
    ap.add_argument("--max-vars", dest="max_vars", type=int, default=949,
                    help="cap candidate features at Dirac-3's variable limit (949); keep top by relevance")
    ap.add_argument("--dirac3", action="store_true", help="also solve on Dirac-3 (needs qci-client creds)")
    a = ap.parse_args()
    t0 = time.time()

    print("=" * 86)
    print(f"DIRAC-3 SPARSE READOUT (offline formulation + benchmark)  v{__version__}")
    print("=" * 86)
    print("XAI> casts the readout's feature selection as Dirac-3's best-subset QUBO, validates")
    print("XAI> the polynomial offline, and checks whether it beats our current readout -- a")
    print("XAI> go/no-go before spending any Dirac-3 time. Lower QLIKE is better throughout.")

    faithful = False
    if a.features:
        pool, pay, faithful = load_features(a.features)
        src = (f"real reservoir features {Path(a.features).name}"
               + ("  [FAITHFUL: scored with the project BASE.readout]" if faithful
                  else "  [simple schema: ridge + exp back-transform]"))
    else:
        pool, y, trm, tem, norm = make_demo_pool()
        src = "synthetic OVERFIT-REGIME demo (signal + redundant + noise features)"

    F_base = pool.shape[1]
    if a.expand == "pairwise":
        pool = expand_pairwise(pool)
        print(f"  rich readout: expanded base F={F_base} -> F={pool.shape[1]} via pairwise products.")

    # rank features for an optional pre-filter (cheap relevance, before any FxF work) ----
    if faithful:
        y_rank, trm_rank = pay["y_fit"].astype(float), pay["trm"].astype(bool)
    elif a.features:
        y_rank, trm_rank = pay["y"], pay["train"]
    else:
        y_rank, trm_rank = y, trm
    if pool.shape[1] > a.max_vars:
        keep = np.argsort(-relevance_only(pool, y_rank, trm_rank))[:a.max_vars]
        keep.sort()
        print(f"  pool {pool.shape[1]} > Dirac-3 limit {a.max_vars}: kept top-{a.max_vars} by relevance "
              f"(the QUBO needs one binary variable per candidate feature).")
        pool = pool[:, keep]
    F = pool.shape[1]

    # unified scorer + the (y, train-mask) used for relevance/redundancy ----------
    if faithful:
        score, y_rel, trm_rel = faithful_setup(pool, pay)
        n_tr = int(trm_rel.sum())
    else:
        if a.features:
            y_rel, trm_rel, tem, norm = pay["y"], pay["train"], pay["test"], pay["norm"]
        else:
            y_rel, trm_rel = y, trm
        n_tr = int(trm_rel.sum())

        def score(S):
            return score_subset(pool, y_rel, trm_rel, tem, norm, np.asarray(S, int), RIDGE_ALPHAS)[0]

    print(f"  data: {src}")
    print(f"        pool = {pool.shape[0]} rows x {F} features; train(relevance)={n_tr}; k={a.k}")
    print(f"  XAI> with F={F} features and ~{n_tr} train rows, plain ridge can over-fit;")
    print(f"  XAI> the question is whether picking the best {a.k} features generalises better.")

    rel, red = relevance_redundancy(pool, y_rel, trm_rel)
    Cl, J = build_selection_qubo(rel, red, a.beta)
    print(f"  built relevance/redundancy QUBO (F={F} binary vars, sum=k={a.k} constraint).")

    model, ok, err = build_eqc_model(Cl, J)
    if model is not None:
        print(f"  eqc-models PolynomialModel: built; OFFLINE VALIDATION max|poly-objective| = {err:.2e} "
              f"-> {'VALID (formulation is correct)' if ok else '*** MISMATCH -- do not run on device ***'}")
    print("-" * 86)

    # three selections, scored identically -------------------------------------
    q_all = score(np.arange(F))
    S_top = topk_abscorr(rel, a.k); q_top = score(S_top)
    S_qubo, how = select_qubo_classical(Cl, J, a.k); q_qubo = score(S_qubo)

    print("SELECTION BENCHMARK (test variance-QLIKE, lower = better):")
    print(f"  (a) ridge on ALL {F} features        QLIKE {q_all:.4f}   (overfit baseline)")
    print(f"  (b) top-{a.k} by |corr| + ridge       QLIKE {q_top:.4f}   (our current readout's selection)")
    print(f"      selected: {sorted(S_top.tolist())}")
    print(f"  (c) best-subset QUBO + ridge        QLIKE {q_qubo:.4f}   (Dirac-3 target; classical {how} solve)")
    print(f"      selected: {sorted(S_qubo.tolist())}")
    print("-" * 86)
    vs_top = 100.0 * (q_top - q_qubo) / q_top
    vs_all = 100.0 * (q_all - q_qubo) / q_all
    verdict = ("GO -- best-subset beats the current readout" if q_qubo < q_top - 1e-4
               else "NO-GO here -- best-subset does not beat top-k on this data")
    print(f"  best-subset vs current readout: {vs_top:+.1f}%   vs ridge-all: {vs_all:+.1f}%")
    print(f"  VERDICT: {verdict}")
    print(f"  XAI> (c) is solved classically here as the yardstick. Dirac-3 would solve the SAME")
    print(f"  XAI> QUBO; its value is speed/scaling at large F where the exact classical solve blows up.")

    # gated Dirac-3 solve -------------------------------------------------------
    if a.dirac3 and model is not None:
        print("-" * 86)
        try:
            from eqc_models.solvers.qciclient import Dirac3IntegerCloudSolver
            model.domains = np.ones(F, dtype=int)                # binary selectors
            solver = Dirac3IntegerCloudSolver()
            print(f"  submitting selection QUBO to Dirac-3 (sum_constraint=k={a.k})...")
            resp = solver.solve(model, sum_constraint=a.k, relaxation_schedule=2)
            sol = np.array(resp["results"]["solutions"][0], int)
            S_d = np.where(sol > 0)[0]
            q_d, _ = score_subset(pool, y, trm, tem, norm, S_d, RIDGE_ALPHAS)
            print(f"  Dirac-3 selected {sorted(S_d.tolist())}  -> test QLIKE {q_d:.4f}  "
                  f"(energy {resp['results']['energies'][0]:.4f})")
        except Exception as e:                                   # noqa: BLE001
            _bi.print(f"  Dirac-3 run skipped/failed: {e}")
            _bi.print("  (needs a QCi cloud account + qci-client credentials; see eqc-models docs)")
    else:
        print("-" * 86)
        print("  Dirac-3 solve is GATED (--dirac3 + qci-client credentials). The model object above is")
        print("  exactly what Dirac3IntegerCloudSolver.solve(model, sum_constraint=k) consumes.")

    # XAI companion -------------------------------------------------------------
    try:
        from xai_report import write_xai
        table = (f"Dirac-3 sparse readout v{__version__}  (F={F}, k={a.k}, beta={a.beta})\n"
                 f"  (a) ridge-all      QLIKE {q_all:.4f}\n"
                 f"  (b) top-k |corr|   QLIKE {q_top:.4f}  (current readout)\n"
                 f"  (c) best-subset    QLIKE {q_qubo:.4f}  (Dirac-3 target; classical {how})\n"
                 f"  best-subset vs current {vs_top:+.1f}%   offline-validation err {err:.1e}")
        write_xai(
            __file__,
            title="Dirac-3 sparse readout -- offline formulation + benchmark",
            purpose=("Cast the QRC readout's feature selection as Dirac-3's best-subset QUBO, "
                     "validate the polynomial offline, and test whether it beats the current "
                     "top-k readout -- a go/no-go before spending Dirac-3 time."),
            inputs=(f"{src}; F={F} features, {int(trm.sum())}/{int(tem.sum())} train/test; "
                    f"relevance=corr^2, redundancy=corr^2; RIDGE_ALPHAS from config_baseline_db"),
            method=("relevance-minus-redundancy QUBO (minimise -sum rel_i s_i + beta sum red_ij s_i s_j, "
                    "sum s_i = k); eqc-models PolynomialModel built + offline-validated; three selections "
                    "(ridge-all / top-k-|corr| / best-subset) scored identically with ridge + variance-QLIKE."),
            outputs="dirac3_sparse_readout_xai.txt",
            results_table=table,
            interpretation=(f"On this data best-subset is {vs_top:+.1f}% vs the current readout "
                            f"({verdict}). The polynomial matches its objective to {err:.1e}, so the "
                            f"Dirac-3 formulation is correct; a real Dirac-3 run is warranted only if (c) "
                            f"beats (b). Dirac-3's edge is speed/scaling at large F."),
            caveats=[
                "(c) is solved CLASSICALLY here (exact for small F, greedy otherwise) as the yardstick; "
                "this is not a Dirac-3 result, it is the go/no-go signal.",
                "Relevance/redundancy is a corr^2 QUBO approximation to exact L0 least-squares; faithful "
                "and standard, but an approximation -- documented.",
                "Dirac-3 needs a QCi cloud account + qci-client credentials; free trial is ~10 minutes.",
                "Wire --features to the real daily-stream reservoir feature matrix next (locate that "
                "artifact first; do not guess its path).",
            ],
        )
        print(f"  wrote dirac3_sparse_readout_xai.txt")
    except Exception as e:                                       # noqa: BLE001
        _bi.print("   (xai_report unavailable:", e, ")")

    print("=" * 86)
    print(f"DONE in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
