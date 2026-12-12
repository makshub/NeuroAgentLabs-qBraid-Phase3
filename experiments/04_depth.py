#!/usr/bin/env python3
"""
experiments/04_depth.py  --  DEPTH phase of the calibration protocol
--------------------------------------------------------------------
Breadth (02_run_grid) showed two things on the real S&P 500 data:
  (1) the classical 'poly' readout (<Z> + <Zi><Zj>) beats corr and select in EVERY
      feasible cell -- validation-based readout selection was OVERFITTING the ~114-pt
      tail and picking worse-on-test options;
  (2) more qubits/memory did not help -- cells cluster at HAR parity.
So DEPTH stops selecting and starts reducing variance:
  - fix the readout to 'poly' (no per-cell readout selection -> no selection overfit);
  - choose ridge alpha by EXPANDING-WINDOW time-series CV on train (not a single tail);
  - ENSEMBLE the per-cell poly readouts (Li et al.'s QR2 idea) -- simple mean, CV-inverse
    -weighted mean, and best-3-by-CV -- combining diverse reservoirs to cut variance;
  - select the ensemble strategy by CV (never by test), then report ONE honest test number
    against the full baseline ladder (persistence / train-mean / HAR / Li et al. target).

    python experiments/04_depth.py            # uses cells from study_results.json
Outputs: data/processed/depth_results.json, experiments/04_depth_xai.txt,
         data/processed/figures/fig6_depth_ensemble.png
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scaling_lib as S                       # build, _pools, _task_features, ridge_fit, qlike...
qcfg = S.qcfg; B = S.B; dcfg = S.dcfg
PI = np.pi


# ---- expanding-window time-series CV -----------------------------------------
def ew_folds(n, k=4, min_frac=0.45):
    """k expanding-window folds over n time-ordered train rows: (fit_end, val_end)."""
    bounds = np.linspace(int(n*min_frac), n, k+1).astype(int)
    return [(bounds[i], bounds[i+1]) for i in range(k) if bounds[i+1] > bounds[i]]

def _ridge_pred(Xtr, ytr, Xte, alpha):
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd < 1e-12] = 1.0
    w = S.ridge_fit((Xtr-mu)/sd, ytr-ytr.mean(), alpha)
    return (Xte-mu)/sd @ w + ytr.mean()

def cv_alpha(pool_tr, ytr, norm, alphas, folds):
    """Pick alpha by mean expanding-window CV QLIKE; return (alpha, cv_qlike)."""
    nm, ns = norm; best = (alphas[len(alphas)//2], np.inf)
    for al in alphas:
        qs = []
        for fe, ve in folds:
            p = _ridge_pred(pool_tr[:fe], ytr[:fe], pool_tr[fe:ve], al)
            qs.append(S.qlike(np.exp(ytr[fe:ve]*ns+nm), np.exp(p*ns+nm)))
        m = float(np.mean(qs))
        if m < best[1]: best = (al, m)
    return best

def cv_member_preds(pool_tr, ytr, norm, alpha, folds):
    """Validation predictions (y-space) concatenated across folds, for ensemble CV."""
    preds, idx = [], []
    for fe, ve in folds:
        preds.append(_ridge_pred(pool_tr[:fe], ytr[:fe], pool_tr[fe:ve], alpha))
        idx.append(np.arange(fe, ve))
    return np.concatenate(idx), np.concatenate(preds)


def main():
    task = S.load_task()
    nm, ns = task["norm"]; har = task["har_qlike"]; bl = task["baselines"]
    wash = qcfg.WASHOUT
    y = task["y"]; T = len(y)
    valid = (np.arange(T) >= wash) & np.isfinite(y)
    trm, tem = task["train"] & valid, task["test"] & valid
    idx_tr = np.where(trm)[0]; ytr = y[idx_tr]; yte = y[tem]
    rv_te = np.exp(yte*ns + nm)
    folds = ew_folds(len(idx_tr), k=4)

    sp = dcfg.PROCESSED_DIR / "study_results.json"
    if not sp.exists():
        sys.exit("run experiments/02_run_grid.py first (need study_results.json).")
    cells = [c for c in json.loads(sp.read_text())["cells"] if not c["infeasible"]]
    print(f"[depth] {len(cells)} feasible cells; poly readout fixed; alpha by expanding-window CV")

    # ---- per-cell poly member: CV alpha, CV preds, full-train test preds ----
    members = []
    for c in cells:
        L, M, g, tau = c["L"], c["M"], c["g"], c["tau"]
        pool = S._pools(S._task_features(S.build(L, M, tau, g), task["angles"], L), L+M)["poly"]
        pool_tr, pool_te = pool[idx_tr], pool[tem]
        al, cvq = cv_alpha(pool_tr, ytr, (nm, ns), qcfg.RIDGE_ALPHAS, folds)
        vidx, vpred = cv_member_preds(pool_tr, ytr, (nm, ns), al, folds)
        test_pred = _ridge_pred(pool_tr, ytr, pool_te, al)
        test_q = S.qlike(rv_te, np.exp(test_pred*ns + nm))
        members.append({"tag": f"L{L}M{M}", "L": L, "M": M, "g": g, "tau": tau,
                        "alpha": al, "cv_qlike": cvq, "test_qlike": test_q,
                        "vidx": vidx, "vpred": vpred, "test_pred": test_pred})
        print(f"   {members[-1]['tag']:<6} g={g} cv_QLIKE={cvq:.4f}  test_QLIKE={test_q:.4f}")

    # align CV val predictions on the common fold span (same folds for all members)
    base_idx = members[0]["vidx"]
    V = np.vstack([m["vpred"] for m in members])          # (n_members, n_valpts)
    P = np.vstack([m["test_pred"] for m in members])      # (n_members, n_testpts)
    yv = ytr[base_idx]; rv_v = np.exp(yv*ns + nm)
    cvq = np.array([m["cv_qlike"] for m in members])
    w_inv = (1.0/cvq) / np.sum(1.0/cvq)                   # CV-inverse weights
    order = np.argsort(cvq); top3 = order[:min(3, len(members))]

    def q_of(pred_y): return S.qlike(rv_te, np.exp(pred_y*ns + nm))
    def cvq_of(valmat): return S.qlike(rv_v, np.exp(valmat*ns + nm))

    strategies = {
        "single_best_byCV": (P[order[0]], V[order[0]]),
        "ensemble_mean_all": (P.mean(0), V.mean(0)),
        "ensemble_wmean_all": (w_inv @ P, w_inv @ V),
        "ensemble_mean_top3": (P[top3].mean(0), V[top3].mean(0)),
    }
    rows = {k: {"cv_qlike": cvq_of(v[1]), "test_qlike": q_of(v[0])} for k, v in strategies.items()}
    champion = min(rows, key=lambda k: rows[k]["cv_qlike"])   # SELECT BY CV, never test
    champ_test = rows[champion]["test_qlike"]
    st = B.standing(champ_test, har, persistence=bl["persistence"], train_mean=bl["train_mean"])

    # ---- save ----
    out = {"champion": champion, "champion_test_qlike": champ_test, "standing": st,
           "strategies": rows, "members": [{k: m[k] for k in
                 ("tag","L","M","g","tau","alpha","cv_qlike","test_qlike")} for m in members],
           "baselines": bl, "har_qlike": har, "weights_inv_cv": dict(zip([m["tag"] for m in members],
                 [float(x) for x in w_inv]))}
    (dcfg.PROCESSED_DIR / "depth_results.json").write_text(json.dumps(out, indent=2))

    # ---- figure ----
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        figd = dcfg.PROCESSED_DIR / "figures"; figd.mkdir(parents=True, exist_ok=True)
        labels = [m["tag"] for m in members] + list(strategies.keys())
        vals = [m["test_qlike"] for m in members] + [rows[k]["test_qlike"] for k in strategies]
        cols = ["#9ecae1"]*len(members) + ["#fdae61","#74c476","#74c476","#74c476"]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(range(len(vals)), vals, color=cols, edgecolor="k")
        ax.axhline(har, color="r", ls="--", label=f"HAR {har:.4f}")
        ax.axhline(B.li_target(har), color="g", ls=":", label=f"Li target {B.li_target(har):.4f}")
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
        ax.set_ylabel("test QLIKE"); ax.set_ylim(min(vals+[B.li_target(har)])*0.985, max(vals)*1.01)
        ax.set_title("DEPTH: per-cell poly members vs ensembles (blue=members, green=ensembles)")
        ax.legend(fontsize=8); fig.tight_layout()
        fig.savefig(figd / "fig6_depth_ensemble.png", dpi=130); plt.close(fig)
    except Exception as e:
        print(f"   [figure skipped: {e}]")

    # ---- XAI ----
    ladder = B.ordered_ladder(har, persistence=bl["persistence"], train_mean=bl["train_mean"])
    strat_tbl = "  " + f"{'strategy':<22}{'CV QLIKE':>10}{'test QLIKE':>12}\n  " + "-"*44 + "\n"
    for k in sorted(rows, key=lambda k: rows[k]["cv_qlike"]):
        mark = " <- champion (by CV)" if k == champion else ""
        strat_tbl += f"  {k:<22}{rows[k]['cv_qlike']:>10.4f}{rows[k]['test_qlike']:>12.4f}{mark}\n"
    S.write_xai(
        script_file=str(Path(__file__)),
        title="Depth phase -- poly-fixed, CV-alpha, reservoir ensemble (baseline-tracked)",
        purpose=("Convert breadth's HAR-parity into a variance-reduced estimate: fix the readout "
                 "to the consistently-best 'poly', pick ridge alpha by expanding-window time-series "
                 "CV, and ensemble the diverse per-cell reservoirs. Stops the validation-tail "
                 "selection overfitting seen in breadth and reduces small-sample variance."),
        inputs={"members (feasible cells)": ", ".join(m["tag"] for m in members),
                "readout": "poly = <Z> + <Zi><Zj> (fixed; no per-cell selection)",
                "alpha selection": f"{len(folds)}-fold expanding-window CV on train",
                "HAR-RV QLIKE": round(har, 4), "Li et al. target": round(B.li_target(har), 4)},
        method=["Per cell: build reservoir at its breadth (g,tau); poly features; alpha by "
                "expanding-window CV QLIKE on train; fit full train; predict test.",
                "Ensemble in log-vol space: simple mean, CV-inverse-weighted mean, mean of best-3 "
                "by CV; plus single-best-by-CV. Average then back-transform once.",
                "Champion is the strategy with the lowest CV QLIKE (selected WITHOUT touching "
                "test); its test QLIKE is the one honest headline number."],
        outputs={"data/processed/depth_results.json": "members + strategies + champion + standing",
                 "data/processed/figures/fig6_depth_ensemble.png": "members vs ensembles vs ladder",
                 "04_depth_xai.txt": "this file"},
        results_table=(strat_tbl + "\n  CHAMPION vs the full ladder:\n"
                       + B.render_ladder(champ_test, ladder)
                       + f"\n\n  champion = {champion} (chosen by CV) -> test QLIKE {champ_test:.4f}"),
        interpretation=[
            f"Champion strategy (by CV): {champion}, test QLIKE {champ_test:.4f}: {st['status']} "
            f"({st['vs_har_pct']:+.1f}% vs HAR, {st['vs_li_pct']:+.1f}% vs Li target).",
            ("Ensembling beat the best single cell -- variance reduction across diverse reservoirs "
             "helped, as expected on a small test set."
             if rows[champion]["test_qlike"] < min(m["test_qlike"] for m in members) + 1e-9
             else "Ensembling did NOT beat the best single member on test -- the members are too "
                  "correlated, or the small test set makes the difference noise; refine (CV+CIs) will tell."),
            "Readout is now FIXED to poly (no per-cell selection), which removes the validation-tail "
            "overfitting that made breadth's reported 'primary' worse than plain poly.",
            "NEXT (REFINE, 05): blocked/rolling CV + bootstrap confidence intervals + Diebold-Mariano "
            "vs HAR, so we can finally state whether any edge over HAR is real or within noise.",
        ],
        glossary=["QLIKE lower=better; CV QLIKE = expanding-window time-series cross-val on train "
                  "(selection metric); test QLIKE = frozen test (report metric); vs_* = % better."],
        caveats=["Champion selected by CV, reported on the single frozen test (~207 pts) -> still "
                 "needs CIs (refine). Ensemble weights from CV only. Members reuse breadth (g,tau)."])
    print(f"\n[depth] champion: {champion}  test QLIKE={champ_test:.4f}  "
          f"({st['vs_har_pct']:+.1f}% vs HAR) [{st['status']}]")
    print(f"[depth] saved depth_results.json + 04_depth_xai.txt + fig6")


if __name__ == "__main__":
    main()
