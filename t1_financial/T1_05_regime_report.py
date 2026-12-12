#!/usr/bin/env python3
"""
t1_financial/T1_05_regime_report.py
-----------------------------------
STEP T1-5: consolidate everything into the Track-1 regime verdict.
Reads the classical baselines (T1_03) and the QRC detector (T1_04), builds the
final side-by-side comparison, evaluates the PRE-REGISTERED success criteria
(C1 quantum advantage, C2 practical Task A, C3 early warning), and draws two
figures: a model-comparison bar chart and a regime timeline with QRC predictions.

Run:  python t1_financial/T1_05_regime_report.py
Out:  data/processed/T1_regime_verdict.json, figures, T1_05_regime_report_xai.txt
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import forecast_lib as F
S = F.S; dcfg = F.dcfg
P = dcfg.PROCESSED_DIR


def load(name):
    p = P / name
    if not p.exists():
        sys.exit(f"missing {name}; run the earlier T1 steps first.")
    return json.loads(p.read_text())


def g(d, *ks, default=float("nan")):
    for k in ks:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def main():
    base = load("T1_regime_baselines.json"); qrc = load("T1_regime_qrc.json")

    # ---- assemble Task A comparison ----
    A = {
        "M0_persistence": g(base, "taskA", "M0_persistence"),
        "M1_majority":    g(base, "taskA", "M1_majority"),
        "M2_logistic":    g(base, "taskA", "M2_logistic"),
        "M3_surrogate":   g(qrc, "taskA", "M3_surrogate"),
        "M4_quantum":     g(qrc, "taskA", "M4_quantum"),
    }
    mcp = g(qrc, "taskA", "mcnemar_p")
    # ---- Task B comparison ----
    B = {"M2_logistic": g(base, "taskB"), "M3_surrogate": g(qrc, "taskB", "M3_surrogate"),
         "M4_quantum": g(qrc, "taskB", "M4_quantum")}

    bal = lambda m: g(A, m, "balanced_acc")
    trec = lambda m: g(A, m, "transition_recall")

    # ---- pre-registered criteria ----
    C1 = bool(bal("M4_quantum") > bal("M3_surrogate") and np.isfinite(mcp) and mcp < 0.05)
    C2 = bool(bal("M4_quantum") > bal("M2_logistic") and bal("M4_quantum") > bal("M0_persistence")
              and trec("M4_quantum") > trec("M2_logistic"))
    leadQ = g(B, "M4_quantum", "mean_lead_time"); leadC = g(B, "M2_logistic", "mean_lead_time")
    farQ = g(B, "M4_quantum", "false_alarm_rate"); farC = g(B, "M2_logistic", "false_alarm_rate")
    C3 = bool(np.isfinite(leadQ) and np.isfinite(leadC) and leadQ > leadC and
              (not np.isfinite(farQ) or not np.isfinite(farC) or farQ <= farC + 1e-9))

    if C1:
        headline = ("QUANTUM ADVANTAGE on regime detection: quantum correlators beat the classical "
                    "surrogate (paired, significant).")
    elif C2:
        headline = ("QRC beats classical baselines on regime detection, but the edge is STRUCTURAL "
                    "(exogenous inputs), not from quantum correlators.")
    else:
        headline = ("QRC does not yet beat the classical baselines on this operating point; honest "
                    "negative/Inconclusive result.")

    verdict = {"headline": headline, "criteria": {"C1_quantum_advantage": C1,
               "C2_practical_taskA": C2, "C3_early_warning": C3},
               "mcnemar_p": mcp, "operating_point": g(qrc, "operating_point"),
               "taskA": A, "taskB": B}
    (P / "T1_regime_verdict.json").write_text(json.dumps(verdict, indent=2))

    # ---- console table ----
    print("=" * 72)
    print("TRACK 1 — REGIME DETECTION: FINAL COMPARISON")
    print("=" * 72)
    print(f"{'model':<16}{'bal-acc':>9}{'trans-rec':>11}{'false-alarm':>13}{'macro-F1':>10}")
    for m in ("M0_persistence", "M1_majority", "M2_logistic", "M3_surrogate", "M4_quantum"):
        print(f"{m:<16}{bal(m):>9.3f}{trec(m):>11.3f}{g(A,m,'false_alarm_rate'):>13.3f}"
              f"{g(A,m,'macro_f1'):>10.3f}")
    print(f"\nQuantum vs surrogate (M4 vs M3): McNemar p = {mcp:.4g}")
    print("\nTASK B — early warning (lead time / false alarm / PR-AUC):")
    for m in ("M2_logistic", "M3_surrogate", "M4_quantum"):
        bm = B[m]
        if isinstance(bm, dict) and "hit_rate" in bm:
            print(f"  {m:<14} hit {bm['hit_rate']:.3f}  far {bm['false_alarm_rate']:.3f}  "
                  f"lead {bm['mean_lead_time']:.2f} mo  PR-AUC {bm['pr_auc']:.3f}")
    print("\nPRE-REGISTERED CRITERIA:")
    print(f"  C1 quantum advantage (M4>M3, McNemar<0.05) : {C1}")
    print(f"  C2 practical Task A (M4>logistic & persistence, better trans-recall) : {C2}")
    print(f"  C3 early warning (M4 lead>logistic at <= false alarm) : {C3}")
    print(f"\n>>> {headline}")

    # ---- figures ----
    figd = P / "figures"; figd.mkdir(parents=True, exist_ok=True)
    fig_ok = False
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        # FIG 1: model comparison (balanced acc + transition recall)
        models = ["M0_persistence", "M2_logistic", "M3_surrogate", "M4_quantum"]
        labels = ["persist", "logistic", "surrogate", "quantum"]
        balv = [bal(m) for m in models]; trv = [trec(m) for m in models]
        x = np.arange(len(models)); w = 0.38
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        ax.bar(x - w/2, balv, w, label="balanced accuracy", color="#4575b4")
        ax.bar(x + w/2, trv, w, label="transition recall", color="#d73027")
        ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(0, 1)
        ax.axhline(bal("M0_persistence"), ls=":", color="#888", alpha=0.7)
        ax.set_title("Track 1 regime detection — higher is better"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(figd / "figT1_regime_models.png", dpi=130); plt.close(fig)

        # FIG 2: regime timeline (test) with QRC predictions
        pp = P / "T1_regime_qrc_preds.npz"
        if pp.exists():
            d = np.load(pp, allow_pickle=True)
            mo = d["months_test"].astype(str); r_true = d["r_true"]; p4 = d["p_M4"]; r_now = d["r_now"]
            t = np.arange(len(mo))
            fig, ax = plt.subplots(figsize=(11, 3.4))
            ax.fill_between(t, 0, r_true, step="mid", color="#d73027", alpha=0.18, label="actual turbulent")
            ax.plot(t, p4, drawstyle="steps-mid", color="#1a9850", lw=1.3, label="QRC (M4) predicted")
            # mark caught vs missed true transitions
            tr = np.where(r_true != r_now)[0]
            caught = [i for i in tr if p4[i] == r_true[i]]; missed = [i for i in tr if p4[i] != r_true[i]]
            ax.scatter(caught, [1.05]*len(caught), marker="v", color="#1a9850", s=20, label="transition caught")
            ax.scatter(missed, [1.05]*len(missed), marker="x", color="#d73027", s=24, label="transition missed")
            step = max(1, len(mo)//12)
            ax.set_xticks(t[::step]); ax.set_xticklabels(mo[::step], rotation=45, ha="right", fontsize=7)
            ax.set_ylim(-0.05, 1.15); ax.set_yticks([0, 1]); ax.set_yticklabels(["calm", "turb"])
            ax.set_title("Track 1 — actual regime vs QRC prediction (test)"); ax.legend(fontsize=7, ncol=4, loc="lower left")
            fig.tight_layout(); fig.savefig(figd / "figT1_regime_timeline.png", dpi=130); plt.close(fig)
        fig_ok = True
    except Exception as e:
        print(f"  [figures skipped: {e}]")

    # ---- XAI ----
    tblA = "\n".join(f"  {m:<16} bal {bal(m):.3f} trec {trec(m):.3f} "
                     f"far {g(A,m,'false_alarm_rate'):.3f} F1 {g(A,m,'macro_f1'):.3f}"
                     for m in ("M0_persistence","M1_majority","M2_logistic","M3_surrogate","M4_quantum"))
    S.write_xai(
        script_file=str(Path(__file__)),
        title="T1 regime report (final verdict)",
        headline=headline,
        practical_use="The consolidated Track-1 regime result: whether the QRC (and specifically its "
                      "quantum correlations) detect volatility regime change and give early warning "
                      "better than standard classical models a risk desk would use.",
        quantum_advantage={"claim": "Quantum correlators add value on nonlinear regime detection.",
                           "evidence": f"M4 bal {bal('M4_quantum'):.3f} vs M3 {bal('M3_surrogate'):.3f}, "
                                       f"McNemar p={mcp:.3g}.",
                           "verdict": "C1 met" if C1 else "C1 not met (see headline)"},
        purpose="Combine baselines + QRC, evaluate pre-registered criteria, produce comparison + timeline.",
        inputs={"baselines": "T1_regime_baselines.json", "qrc": "T1_regime_qrc.json",
                "operating_point": str(g(qrc, "operating_point"))},
        method=["Assemble Task A (M0..M4) and Task B (logistic/M3/M4) metrics side by side.",
                "Evaluate C1 (M4>M3 & McNemar<0.05), C2 (M4 beats classical baselines on bal-acc & "
                "transition recall), C3 (M4 early-warning lead > logistic at <= false alarm).",
                "Draw model-comparison bars and the actual-vs-predicted regime timeline."],
        outputs={str(P / "T1_regime_verdict.json"): "verdict + full tables",
                 str(figd / "figT1_regime_models.png"): "model comparison",
                 str(figd / "figT1_regime_timeline.png"): "regime timeline",
                 "T1_05_regime_report_xai.txt": "this file"},
        results_table="TASK A:\n" + tblA + f"\n  McNemar p (M4 vs M3) = {mcp:.4g}\n"
                      f"CRITERIA: C1={C1}  C2={C2}  C3={C3}",
        interpretation=[
            headline,
            "C1 is the scientific prize: quantum correlators beating their surrogate on a FINANCE task "
            "(mirroring the MNIST result).",
            "C2/C3 are the practical claims: usefully better regime calls and earlier warnings than the "
            "classical baselines.",
            "If only C2/C3 hold, the win is structural (exogenous inputs via the reservoir); if none hold, "
            "we report it honestly and the continuous-forecast result remains our locked T1 deliverable."],
        glossary=["bal=balanced accuracy, trec=transition recall, far=false-alarm rate.",
                  "C1/C2/C3 = the success criteria fixed in the task spec before modelling."],
        caveats=["Single operating point + single label threshold; pre-registered robustness (60/80, "
                 "hysteresis, smoothing) is a follow-up. Density-matrix engine; 15-20 qubits need qBraid."])
    print(f"[T1 report] saved T1_regime_verdict.json" + (" + figures" if fig_ok else ""))
    print("[T1 report] wrote T1_05_regime_report_xai.txt")


if __name__ == "__main__":
    main()
