#!/usr/bin/env python3
"""
t1_financial/T1_04_regime_qrc.py
--------------------------------
STEP T1-4: the QRC regime detector and the QUANTUM-ADVANTAGE test.
Same ESP-valid reservoir drives two readouts that differ ONLY in their features:
  M3  classical surrogate : [ <Zi> , <Zi>*<Zj> ]   (products of single-qubit means)
  M4  quantum             : [ <Zi> , <ZiZj> ]      (true two-qubit correlators)
The paired M4-vs-M3 comparison (same reservoir, same months) isolates the quantum
contribution -- exactly the MNIST method, now on finance. We also run Task B
(early warning) and compare everything to the classical baselines (T1_03).

Default operating point = our locked ESP-valid config (ret+dsemi, L_rv=3, L_ex=1,
M=4, g=1.4 -> 9 qubits, ESP ~0.085). ESP is measured and reported.

Run:  python t1_financial/T1_04_regime_qrc.py [--exog_keys ret,dsemi --M 4 --g 1.4 --H 3]
Out:  data/processed/T1_regime_qrc.json, T1_regime_qrc_preds.npz, *_xai.txt
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import forecast_lib as F
from reservoir_runner import lag_window
S = F.S; qcfg = F.qcfg; dcfg = F.dcfg
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, average_precision_score


def minmax_angles(series, train_mask):
    lo, hi = np.nanmin(series[train_mask]), np.nanmax(series[train_mask])
    return np.clip((series - lo) / ((hi - lo) or 1.0), 0, 1) * np.pi


def cv_logreg(Xtr, ytr):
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
    return m


def taskA_metrics(r_now, r_true, r_pred):
    true_tr = r_true != r_now; pred_tr = r_pred != r_now
    return {"accuracy": float(np.mean(r_pred == r_true)),
            "balanced_acc": float(balanced_accuracy_score(r_true, r_pred)),
            "macro_f1": float(f1_score(r_true, r_pred, average="macro")),
            "transition_recall": float(np.mean(r_pred[true_tr] == r_true[true_tr])) if true_tr.any() else float("nan"),
            "false_alarm_rate": float(np.mean(r_true[pred_tr] == r_now[pred_tr])) if pred_tr.any() else 0.0}


def mcnemar(correct_a, correct_b):
    """paired: a=M3, b=M4. n01 = a wrong & b right; n10 = a right & b wrong."""
    n01 = int(np.sum(~correct_a & correct_b)); n10 = int(np.sum(correct_a & ~correct_b))
    if n01 + n10 == 0:
        return 1.0, n01, n10
    chi = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
    return math.erfc(math.sqrt(chi / 2)), n01, n10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exog_npz", default=str(dcfg.PROCESSED_DIR / "sp500_exog.npz"))
    ap.add_argument("--exog_keys", default="ret,dsemi")
    ap.add_argument("--L_rv", type=int, default=3); ap.add_argument("--L_ex", type=int, default=1)
    ap.add_argument("--M", type=int, default=4); ap.add_argument("--g", type=float, default=1.4)
    ap.add_argument("--tau", type=float, default=0.25); ap.add_argument("--H", type=int, default=3)
    a = ap.parse_args()
    channels = [k.strip() for k in a.exog_keys.split(",") if k.strip()]

    # labels + task
    z = np.load(dcfg.PROCESSED_DIR / "T1_regime_labels.npz", allow_pickle=True)
    months = z["months"].astype(str); reg = z["regime_primary"].astype(int)
    train = z["train"].astype(bool); test = z["test"].astype(bool)
    task = S.load_task(); angles = task["angles"]; T = len(reg)
    trm = train & np.isfinite(task["y"])

    # exog angle channels
    exA = []
    if channels:
        ez = np.load(a.exog_npz, allow_pickle=True)
        for k in channels:
            s = ez[k].astype(float)[:T]; s = np.nan_to_num(s, nan=np.nanmedian(s))
            exA.append(minmax_angles(s, trm))

    # build reservoir + features
    L = a.L_rv + len(exA) * a.L_ex
    res = S.build(L, a.M, a.tau, a.g); n = res.n
    esp = float(S.esp_maxdiff(res, L, drive_len=400))
    rvW = lag_window(angles, a.L_rv); exWs = [lag_window(x, a.L_ex) for x in exA]
    Fm = res.run(np.concatenate([rvW] + exWs, axis=1) if exWs else rvW, "zero", False, correlators=True)
    Z = Fm[:, :n]; iu, ju = np.triu_indices(n, 1)
    Q = Fm                                      # quantum: <Zi> + <ZiZj>
    Csur = np.concatenate([Z, Z[:, iu] * Z[:, ju]], axis=1)   # surrogate: <Zi> + <Zi><Zj>

    WASH = max(qcfg.WASHOUT, 12)
    idx = np.array([t for t in range(WASH, T - 1) if reg[t] >= 0 and reg[t + 1] >= 0])
    trA = np.array([t for t in idx if train[t + 1]]); teA = np.array([t for t in idx if test[t + 1]])

    def fit_predict(Feat):
        mu = Feat[trA].mean(0); sd = Feat[trA].std(0); sd[sd < 1e-9] = 1.0
        Xtr = (Feat[trA] - mu) / sd; Xte = (Feat[teA] - mu) / sd
        clf = cv_logreg(Xtr, reg[trA + 1]); return clf.predict(Xte), clf, mu, sd

    r_now = reg[teA]; r_true = reg[teA + 1]
    p3, clf3, mu3, sd3 = fit_predict(Csur)
    p4, clf4, mu4, sd4 = fit_predict(Q)
    A3 = taskA_metrics(r_now, r_true, p3); A4 = taskA_metrics(r_now, r_true, p4)
    pval, n01, n10 = mcnemar(p3 == r_true, p4 == r_true)

    # ---------------- Task B early warning ----------------
    H = a.H
    def build_B(mask, Feat):
        ts, ys = [], []
        for t in range(WASH, T - H):
            if reg[t] != 0 or not mask[t]:
                continue
            win = reg[t + 1:t + 1 + H]
            if np.any(win < 0):
                continue
            ts.append(t); ys.append(int(np.any(win == 1)))
        ts = np.array(ts); return ts, np.array(ys)

    def taskB(Feat):
        tb_tr, yb_tr = build_B(train, Feat); tb_te, yb_te = build_B(test, Feat)
        if len(np.unique(yb_tr)) < 2 or len(tb_te) == 0:
            return {"note": "Task B not evaluable (one class)."}, {}
        mu = Feat[tb_tr].mean(0); sd = Feat[tb_tr].std(0); sd[sd < 1e-9] = 1.0
        clf = cv_logreg((Feat[tb_tr] - mu) / sd, yb_tr)
        ptr = clf.predict_proba((Feat[tb_tr] - mu) / sd)[:, 1]
        prob = clf.predict_proba((Feat[tb_te] - mu) / sd)[:, 1]
        grid = np.linspace(0.2, 0.8, 13)
        thr = float(max(grid, key=lambda th: balanced_accuracy_score(yb_tr, (ptr >= th).astype(int))))
        pred = (prob >= thr).astype(int)
        flagged = {int(tb_te[i]): bool(pred[i]) for i in range(len(tb_te))}
        onsets = [t for t in range(WASH + 1, T) if reg[t] == 1 and reg[t - 1] == 0 and test[t]]
        leads = []
        for ts in onsets:
            for t in range(ts - H, ts):
                if flagged.get(t, False):
                    leads.append(ts - t); break
        met = {"H": H, "pr_auc": float(average_precision_score(yb_te, prob)) if len(np.unique(yb_te)) > 1 else float("nan"),
               "hit_rate": float(np.mean(pred[yb_te == 1] == 1)) if (yb_te == 1).any() else float("nan"),
               "false_alarm_rate": float(np.mean(yb_te[pred == 1] == 0)) if (pred == 1).any() else 0.0,
               "n_onsets_test": len(onsets), "n_caught": len(leads),
               "mean_lead_time": float(np.mean(leads)) if leads else float("nan")}
        return met, {"t": tb_te, "y": yb_te, "prob": prob, "pred": pred}
    B3, _ = taskB(Csur); B4, b4arr = taskB(Q)

    # baselines for side-by-side (if present)
    base = {}
    bj = dcfg.PROCESSED_DIR / "T1_regime_baselines.json"
    if bj.exists():
        base = json.loads(bj.read_text())

    out = {"operating_point": {"exog": channels, "L_rv": a.L_rv, "L_ex": a.L_ex, "M": a.M,
                               "g": a.g, "tau": a.tau, "N": int(n), "esp": esp, "esp_valid": esp < S.ESP_OK},
           "taskA": {"M3_surrogate": A3, "M4_quantum": A4,
                     "mcnemar_p": pval, "n01_surr_wrong_quant_right": n01,
                     "n10_surr_right_quant_wrong": n10},
           "taskB": {"M3_surrogate": B3, "M4_quantum": B4}}
    rj = dcfg.PROCESSED_DIR / "T1_regime_qrc.json"; rj.write_text(json.dumps(out, indent=2))
    # save per-month test predictions for the report/timeline
    np.savez(dcfg.PROCESSED_DIR / "T1_regime_qrc_preds.npz",
             months_test=months[teA + 1], r_now=r_now, r_true=r_true, p_M3=p3, p_M4=p4)

    # ---------------- console ----------------
    print(f"[T1 QRC] operating point N={n} ESP={esp:.3f} ({'valid' if esp<S.ESP_OK else 'INVALID'}) "
          f"exog={'+'.join(channels)}")
    print(f"[T1 QRC] TASK A (next-month regime, test):")
    print(f"  M3 surrogate  bal {A3['balanced_acc']:.3f}  trans-recall {A3['transition_recall']:.3f}  "
          f"false-alarm {A3['false_alarm_rate']:.3f}")
    print(f"  M4 quantum    bal {A4['balanced_acc']:.3f}  trans-recall {A4['transition_recall']:.3f}  "
          f"false-alarm {A4['false_alarm_rate']:.3f}")
    print(f"  QUANTUM vs SURROGATE: McNemar p={pval:.4g} (n01={n01} surr-wrong/quant-right, "
          f"n10={n10} surr-right/quant-wrong)")
    if base:
        bm = base.get("taskA", {})
        print(f"  baselines: persistence bal {bm.get('M0_persistence',{}).get('balanced_acc',float('nan')):.3f} "
              f"(trec 0.000) | logistic bal {bm.get('M2_logistic',{}).get('balanced_acc',float('nan')):.3f} "
              f"(trec {bm.get('M2_logistic',{}).get('transition_recall',float('nan')):.3f})")
    if "hit_rate" in B4:
        print(f"[T1 QRC] TASK B (early warning H={H}): M4 hit {B4['hit_rate']:.3f}, "
              f"false-alarm {B4['false_alarm_rate']:.3f}, lead {B4['mean_lead_time']:.2f} mo, "
              f"PR-AUC {B4['pr_auc']:.3f}  (caught {B4['n_caught']}/{B4['n_onsets_test']})")
    print(f"[T1 QRC] saved {rj.name} + T1_regime_qrc_preds.npz")

    # ---------------- XAI ----------------
    verdict = ("Quantum readout BEATS surrogate" if (A4['balanced_acc'] > A3['balanced_acc'] and pval < 0.05)
               else "Quantum readout does NOT significantly beat surrogate")
    S.write_xai(
        script_file=str(Path(__file__)),
        title="T1 QRC regime detector (quantum vs surrogate)",
        headline=f"{verdict}: M4 bal {A4['balanced_acc']:.3f} vs M3 {A3['balanced_acc']:.3f}, "
                 f"McNemar p={pval:.3g}; ESP {esp:.3f} ({'valid' if esp<S.ESP_OK else 'INVALID'}).",
        practical_use="Detects volatility regime and warns of calm->turbulent onsets. The paired "
                      "quantum-vs-surrogate test shows whether genuine quantum correlations add value on "
                      "this nonlinear finance task.",
        quantum_advantage={"claim": "Two-qubit correlators <ZiZj> beat their classical surrogate <Zi><Zj> "
                                    "on regime detection.",
                           "evidence": f"M4 bal {A4['balanced_acc']:.3f} vs M3 {A3['balanced_acc']:.3f}; "
                                       f"trans-recall {A4['transition_recall']:.3f} vs {A3['transition_recall']:.3f}; "
                                       f"McNemar p={pval:.3g} (n01={n01}, n10={n10}).",
                           "verdict": verdict},
        purpose="Train M3 (surrogate) and M4 (quantum) readouts on the SAME ESP-valid reservoir and test "
                "the paired difference; evaluate Task A (next-month regime) and Task B (early warning).",
        inputs={"operating_point": f"exog {'+'.join(channels)}, L_rv {a.L_rv}, L_ex {a.L_ex}, M {a.M}, "
                                    f"g {a.g}, N {n}, ESP {esp:.3f}",
                "labels": "T1_regime_labels.npz (primary 70th-pct)"},
        method=["Drive the reservoir with logRV + exogenous lags; read each month's state.",
                "M4 features = <Zi> + true correlators <ZiZj>; M3 features = <Zi> + products <Zi><Zj>.",
                "Logistic (CV-tuned C, class_weight balanced) on each; paired McNemar on test.",
                "Task B: early-warning logistic on reservoir features at calm months."],
        outputs={str(rj): "Task A/B metrics + McNemar", "T1_regime_qrc_preds.npz": "per-month test preds",
                 "T1_04_regime_qrc_xai.txt": "this file"},
        results_table=(f"TASK A (test):\n"
                       f"  M3 surrogate  bal {A3['balanced_acc']:.3f} trec {A3['transition_recall']:.3f} "
                       f"far {A3['false_alarm_rate']:.3f}\n"
                       f"  M4 quantum    bal {A4['balanced_acc']:.3f} trec {A4['transition_recall']:.3f} "
                       f"far {A4['false_alarm_rate']:.3f}\n"
                       f"  McNemar p={pval:.4g} (n01={n01}, n10={n10})\n"
                       f"TASK B (H={H}): " + (f"M4 hit {B4.get('hit_rate'):.3f} far {B4.get('false_alarm_rate'):.3f} "
                       f"lead {B4.get('mean_lead_time'):.2f} PR-AUC {B4.get('pr_auc'):.3f}" if 'hit_rate' in B4 else str(B4))),
        interpretation=[
            "The paired McNemar isolates the QUANTUM contribution -- only the readout differs, so a "
            "significant M4>M3 is evidence quantum correlations help on nonlinear regime detection.",
            "Compare M4 to the classical baselines (T1_03): the practical win is beating logistic on "
            "balanced accuracy / transition recall, and beating its early-warning lead time.",
            "If M4 does not beat M3, the honest read is the regime edge (if any) is structural (exogenous "
            "inputs), not from quantum correlators -- same shape as the continuous-forecast finding."],
        glossary=["McNemar p = significance of the paired difference in correct/incorrect between M3 and M4.",
                  "trec = transition recall; far = false-alarm rate."],
        caveats=[f"Single operating point (ESP {esp:.3f}); robustness across label variants/thresholds is a "
                 "separate check. Density-matrix engine; larger N needs qBraid."])
    print("[T1 QRC] wrote T1_04_regime_qrc_xai.txt")


if __name__ == "__main__":
    main()
