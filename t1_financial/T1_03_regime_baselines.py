#!/usr/bin/env python3
"""
t1_financial/T1_03_regime_baselines.py
--------------------------------------
STEP T1-3: classical baselines for the regime task (spec: T1_regime_task_spec.txt).
These are the bars the QRC must beat. NO quantum here.

Models:
  M0  Persistence  : predict next regime = current regime (naive, strong on
                     persistent regimes -- but catches NO transitions by design).
  M1  Majority     : always predict the training-majority class (sanity floor).
  M2  Logistic     : CV-tuned logistic regression on causal HAR-style features
                     (logRV, trailing 3-month mean, trailing 12-month mean),
                     class_weight balanced for the class imbalance.

Tasks:
  A  Next-month regime (calm/turbulent). Metrics: accuracy, balanced accuracy,
     macro-F1, TRANSITION RECALL (caught real changes), FALSE-ALARM RATE.
  B  Early warning: at a calm month, will a calm->turbulent ONSET occur within
     H months? Metrics: hit rate, false-alarm rate, mean LEAD TIME, PR-AUC.

Run:  python t1_financial/T1_03_regime_baselines.py [--H 3]
Out:  data/processed/T1_regime_baselines.json, T1_03_regime_baselines_xai.txt
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import forecast_lib as F
S = F.S; dcfg = F.dcfg
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, average_precision_score

WASH = 12  # need 12 months of history for the trailing-12m feature


def har_features(logrv):
    """Causal HAR-style features at each t: [logRV_t, mean last 3, mean last 12]."""
    T = len(logrv); X = np.full((T, 3), np.nan)
    for t in range(T):
        if not np.isfinite(logrv[t]):
            continue
        X[t, 0] = logrv[t]
        s3 = logrv[max(0, t - 2):t + 1]; s3 = s3[np.isfinite(s3)]
        s12 = logrv[max(0, t - 11):t + 1]; s12 = s12[np.isfinite(s12)]
        X[t, 1] = s3.mean() if s3.size else np.nan
        X[t, 2] = s12.mean() if s12.size else np.nan
    return X


def taskA_metrics(r_now, r_true, r_pred):
    """r_now=current regime, r_true=true next, r_pred=predicted next (all 0/1 arrays)."""
    acc = float(np.mean(r_pred == r_true))
    bal = float(balanced_accuracy_score(r_true, r_pred))
    f1 = float(f1_score(r_true, r_pred, average="macro"))
    true_tr = r_true != r_now            # real transitions
    pred_tr = r_pred != r_now            # predicted transitions
    trec = float(np.mean(r_pred[true_tr] == r_true[true_tr])) if true_tr.any() else float("nan")
    far = float(np.mean(r_true[pred_tr] == r_now[pred_tr])) if pred_tr.any() else 0.0
    return {"accuracy": acc, "balanced_acc": bal, "macro_f1": f1,
            "transition_recall": trec, "false_alarm_rate": far,
            "n_true_transitions": int(true_tr.sum()), "n_pred_transitions": int(pred_tr.sum())}


def cv_logreg(Xtr, ytr):
    """Small 4-fold CV over C; pick best balanced accuracy; refit on all train."""
    Cs = [0.03, 0.1, 0.3, 1.0, 3.0]; n = len(ytr)
    bnds = np.linspace(int(n * 0.45), n, 5).astype(int)
    folds = [(bnds[i], bnds[i + 1]) for i in range(4) if bnds[i + 1] > bnds[i]]
    best = (1.0, -1.0)
    for C in Cs:
        sc = []
        for fe, ve in folds:
            if len(np.unique(ytr[:fe])) < 2:
                continue
            m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000)
            m.fit(Xtr[:fe], ytr[:fe]); sc.append(balanced_accuracy_score(ytr[fe:ve], m.predict(Xtr[fe:ve])))
        if sc and np.mean(sc) > best[1]:
            best = (C, float(np.mean(sc)))
    m = LogisticRegression(C=best[0], class_weight="balanced", max_iter=2000); m.fit(Xtr, ytr)
    return m, best[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--H", type=int, default=3); a = ap.parse_args()
    z = np.load(dcfg.PROCESSED_DIR / "T1_regime_labels.npz", allow_pickle=True)
    months = z["months"].astype(str); logrv = z["logrv"].astype(float)
    reg = z["regime_primary"].astype(int); train = z["train"].astype(bool); test = z["test"].astype(bool)
    T = len(reg)
    X = har_features(logrv)
    feat_ok = np.isfinite(X).all(1)

    # standardize features using TRAIN rows only
    trmask = train & feat_ok & (reg >= 0)
    mu = X[trmask].mean(0); sd = X[trmask].std(0); sd[sd < 1e-9] = 1.0
    Xz = (X - mu) / sd

    # ---------------- TASK A: predict regime[t+1] from features[t] ----------------
    idx = np.array([t for t in range(WASH, T - 1)
                    if reg[t] >= 0 and reg[t + 1] >= 0 and feat_ok[t]])
    inA = lambda t: train[t + 1]; inTe = lambda t: test[t + 1]
    trA = np.array([t for t in idx if inA(t)]); teA = np.array([t for t in idx if inTe(t)])

    Xtr, ytr = Xz[trA], reg[trA + 1]
    Xte = Xz[teA]; r_now = reg[teA]; r_true = reg[teA + 1]

    # M0 persistence
    p0 = reg[teA].copy()
    # M1 majority
    maj = int(round(reg[trA + 1].mean())); p1 = np.full(len(teA), maj)
    # M2 logistic
    clf, Cbest = cv_logreg(Xtr, ytr); p2 = clf.predict(Xte)

    A = {"M0_persistence": taskA_metrics(r_now, r_true, p0),
         "M1_majority":    taskA_metrics(r_now, r_true, p1),
         "M2_logistic":    taskA_metrics(r_now, r_true, p2)}

    # ---------------- TASK B: early warning of calm->turbulent within H ----------------
    H = a.H
    # target_B[t] = 1 if regime is turbulent somewhere in (t, t+H], evaluated at CALM months t
    def build_B(mask):
        ts, ys = [], []
        for t in range(WASH, T - H):
            if reg[t] != 0 or not feat_ok[t] or not mask[t]:
                continue
            win = reg[t + 1:t + 1 + H]
            if np.any(win < 0):
                continue
            ts.append(t); ys.append(int(np.any(win == 1)))
        return np.array(ts), np.array(ys)
    tB_tr, yB_tr = build_B(train); tB_te, yB_te = build_B(test)

    bestC = 1.0
    if len(np.unique(yB_tr)) > 1:
        clfB, bestC = cv_logreg(Xz[tB_tr], yB_tr)
        probB = clfB.predict_proba(Xz[tB_te])[:, 1]
        # choose threshold on TRAIN by best balanced accuracy
        ptr = clfB.predict_proba(Xz[tB_tr])[:, 1]
        grid = np.linspace(0.2, 0.8, 13)
        thr = max(grid, key=lambda th: balanced_accuracy_score(yB_tr, (ptr >= th).astype(int)))
        predB = (probB >= thr).astype(int)
        prauc = float(average_precision_score(yB_te, probB)) if len(np.unique(yB_te)) > 1 else float("nan")
        hit = float(np.mean(predB[yB_te == 1] == 1)) if (yB_te == 1).any() else float("nan")
        farB = float(np.mean(yB_te[predB == 1] == 0)) if (predB == 1).any() else 0.0
        # mean lead time: for each onset month t*, did we flag in [t*-H, t*-1]? earliest flag -> lead
        flagged = {int(tB_te[i]): bool(predB[i]) for i in range(len(tB_te))}
        onsets = [t for t in range(WASH + 1, T) if reg[t] == 1 and reg[t - 1] == 0 and test[t]]
        leads = []
        for ts in onsets:
            earliest = None
            for t in range(ts - H, ts):
                if flagged.get(t, False):
                    earliest = t; break
            if earliest is not None:
                leads.append(ts - earliest)
        B = {"H": H, "C": bestC, "threshold": float(thr), "pr_auc": prauc,
             "hit_rate": hit, "false_alarm_rate": farB,
             "n_onsets_test": len(onsets), "n_caught": len(leads),
             "mean_lead_time": float(np.mean(leads)) if leads else float("nan"),
             "base_rate_test": float(np.mean(yB_te))}
    else:
        B = {"H": H, "note": "only one class in Task-B train target; skipped."}

    out = {"task": "T1_regime", "label": "primary(theta70)", "C_logistic": Cbest,
           "n_train_pairs": int(len(trA)), "n_test_pairs": int(len(teA)),
           "taskA": A, "taskB": B}
    rj = dcfg.PROCESSED_DIR / "T1_regime_baselines.json"
    rj.write_text(json.dumps(out, indent=2))

    # ---------------- console ----------------
    def row(name, m):
        return (f"  {name:<16} acc {m['accuracy']:.3f}  bal {m['balanced_acc']:.3f}  "
                f"F1 {m['macro_f1']:.3f}  trans-recall {m['transition_recall']:.3f}  "
                f"false-alarm {m['false_alarm_rate']:.3f}")
    print("[T1 baselines] TASK A — next-month regime (test):")
    for k in ("M0_persistence", "M1_majority", "M2_logistic"):
        print(row(k, A[k]))
    print(f"  (true transitions in test: {A['M0_persistence']['n_true_transitions']}; "
          f"persistence catches 0 by design)")
    if "hit_rate" in B:
        print(f"[T1 baselines] TASK B — early warning H={H} (test): "
              f"onsets {B['n_onsets_test']}, caught {B['n_caught']}, "
              f"hit {B['hit_rate']:.3f}, false-alarm {B['false_alarm_rate']:.3f}, "
              f"lead {B['mean_lead_time']:.2f} mo, PR-AUC {B['pr_auc']:.3f}")
    print(f"[T1 baselines] saved {rj.name}")

    # ---------------- XAI ----------------
    tblA = "\n".join(
        f"  {k:<16} acc {A[k]['accuracy']:.3f} bal {A[k]['balanced_acc']:.3f} "
        f"F1 {A[k]['macro_f1']:.3f} trec {A[k]['transition_recall']:.3f} "
        f"far {A[k]['false_alarm_rate']:.3f}" for k in ("M0_persistence", "M1_majority", "M2_logistic"))
    tblB = (f"  H={B.get('H')} onsets={B.get('n_onsets_test')} caught={B.get('n_caught')} "
            f"hit={B.get('hit_rate')} far={B.get('false_alarm_rate')} "
            f"lead={B.get('mean_lead_time')} PR-AUC={B.get('pr_auc')}" if "hit_rate" in B else str(B))

    S.write_xai(
        script_file=str(Path(__file__)),
        title="T1 regime baselines (classical)",
        headline="Classical bars for the regime task: persistence is accurate but catches no "
                 "transitions; logistic on HAR features is the tuned classical model to beat.",
        practical_use="These baselines define what 'good' means before we add the quantum reservoir. "
                      "The QRC must beat them on transition recall and early-warning lead time, not just "
                      "raw accuracy (which persistence already inflates on persistent regimes).",
        quantum_advantage={"claim": "No quantum here -- classical baselines only.",
                           "evidence": "Persistence/majority/logistic on HAR features.",
                           "verdict": "Next step (T1_04) adds the QRC and the paired quantum-vs-classical test."},
        purpose="Establish M0/M1/M2 baselines for Task A (next-month regime) and Task B (early warning).",
        inputs={"labels": "T1_regime_labels.npz (primary 70th-pct)",
                "features": "causal HAR-style: logRV, trailing 3m, trailing 12m",
                "split": "train/test by target month; logistic CV-tuned, class_weight balanced"},
        method=["Task A: predict regime[t+1] from features[t]; report accuracy/balanced/F1 plus "
                "transition recall and false-alarm rate.",
                "Task B: at calm months, predict a calm->turbulent onset within H months; report hit "
                "rate, false-alarm rate, mean lead time, PR-AUC.",
                "Logistic regularisation C chosen by 4-fold CV on train (balanced accuracy)."],
        outputs={str(rj): "all baseline metrics", "T1_03_regime_baselines_xai.txt": "this file"},
        results_table="TASK A (next-month regime):\n" + tblA + "\n\nTASK B (early warning):\n" + tblB,
        interpretation=[
            "Persistence (M0) will show high accuracy but transition_recall ~0 -- it never predicts a "
            "change, so it is useless for the actual goal. This is why we report transition metrics.",
            "Logistic (M2) is the fair classical model; the QRC's job is to beat M2 on balanced "
            "accuracy / transition recall (Task A) and on lead time at matched false alarms (Task B).",
            "Class imbalance is handled by balanced accuracy and class_weight; raw accuracy alone is "
            "misleading here."],
        glossary=["transition_recall = of real regime changes, fraction the model predicted correctly.",
                  "false_alarm_rate = of predicted changes, fraction that were not real changes.",
                  "lead time = months between the earliest correct early-warning flag and the onset."],
        caveats=["Baselines use logRV-derived features only (HAR analogue); the QRC additionally uses "
                 "exogenous channels via the reservoir -- the clean quantum test is M4 vs M3 in T1_04.",
                 "Lead-time/hit-rate depend on the decision threshold, chosen on train (not test)."])
    print("[T1 baselines] wrote T1_03_regime_baselines_xai.txt")


if __name__ == "__main__":
    main()
