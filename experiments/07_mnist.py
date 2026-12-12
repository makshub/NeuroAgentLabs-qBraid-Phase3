#!/usr/bin/env python3
"""
experiments/07_mnist.py  --  QUANTUM ADVANTAGE on a NONLINEAR task (all-timestep readout)
-----------------------------------------------------------------------------------------
v2 FIX: the v1 last-step readout scored only ~26% because the reservoir's ECHO-STATE
property (which we engineered for forecasting) makes the FINAL state forget the early
rows of the image -- last-step readout sees only the bottom of the digit. The fix is
standard reservoir-computing practice: read EVERY timestep, not just the last, so the
whole image is represented.

  readout 'all'  : concatenate features from all 28 steps  (default; retains whole image)
  readout 'pool' : mean over steps + last step             (compact)
  readout 'last' : last step only                          (the broken v1 baseline)

Quantum-advantage test (unchanged): same reservoir, same images, two equal-dimension
readouts -- classical products [<Z>,<Zi><Zj>] vs quantum correlators [<Z>,<ZiZj>] at
EACH step. If quantum wins, the entangling dynamics do non-classical work.

    python experiments/07_mnist.py --n_train 5000 --n_test 1000 --M 5 --g 1.5 --readout all
Outputs: data/processed/mnist_results.json, experiments/07_mnist_xai.txt,
         data/processed/figures/fig9_mnist_quantum_advantage.png
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forecast_lib as F
S = F.S; qcfg = F.qcfg; B = F.B; dcfg = F.dcfg
PI = np.pi


def per_step_features(res, seq_angles):
    """Full per-step feature matrix for one image: (T_steps, n + C(n,2)) = [<Z>, <ZiZj>]."""
    W = seq_angles.reshape(-1, 1)
    return res.run(W, "zero", apply_washout=False, correlators=True)

def to_readout(feat_steps, n, kind, readout):
    """feat_steps: (T, n+C(n,2)). kind in {classical,quantum}; readout in {all,pool,last}."""
    Z = feat_steps[:, :n]; iu, ju = np.triu_indices(n, 1)
    if kind == "classical":
        block = Z[:, iu] * Z[:, ju]                  # <Zi><Zj> per step
        rows = np.concatenate([Z, block], axis=1)
    else:
        rows = feat_steps                            # [<Z>, <ZiZj>] per step
    if readout == "last":
        return rows[-1]
    if readout == "pool":
        return np.concatenate([rows.mean(0), rows[-1]])
    return rows.reshape(-1)                           # 'all': flatten every step


def ridge_multiclass(Xtr, ytr, Xte, alpha, n_class=10):
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd < 1e-12] = 1.0
    Xtr = (Xtr-mu)/sd; Xte = (Xte-mu)/sd
    Y = np.eye(n_class)[ytr]
    W = np.linalg.solve(Xtr.T@Xtr + alpha*np.eye(Xtr.shape[1]), Xtr.T@Y)
    return np.argmax(Xte@W, axis=1)

def acc(yp, yt): return float(np.mean(yp == yt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=5000)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--L", type=int, default=1)
    ap.add_argument("--M", type=int, default=5)
    ap.add_argument("--g", type=float, default=1.5)
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--alpha", type=float, default=10.0)
    ap.add_argument("--readout", choices=["all", "pool", "last"], default="all")
    a = ap.parse_args()

    enc = dict(np.load(dcfg.PROCESSED_DIR / "encoded_circuits.npz", allow_pickle=True))
    Xtr_a = enc["mnist_train_angles"]; ytr = enc["mnist_y_train"].astype(int)
    Xte_a = enc["mnist_test_angles"];  yte = enc["mnist_y_test"].astype(int)
    rng = np.random.default_rng(qcfg.SEED)
    tri = rng.choice(len(Xtr_a), min(a.n_train, len(Xtr_a)), replace=False)
    tei = rng.choice(len(Xte_a), min(a.n_test, len(Xte_a)), replace=False)
    Xtr_a, ytr = Xtr_a[tri], ytr[tri]; Xte_a, yte = Xte_a[tei], yte[tei]

    res = S.build(a.L, a.M, a.tau, a.g); n = res.n
    nsteps = Xtr_a.shape[1]
    print(f"[mnist] N={n} (L={a.L},M={a.M},g={a.g}); readout='{a.readout}'; "
          f"{len(ytr)} train / {len(yte)} test; {nsteps}-step sequences ...")

    def build_feats(Xa, kind, tag):
        rows = []
        for i in range(len(Xa)):
            fs = per_step_features(res, Xa[i])
            rows.append(to_readout(fs, n, kind, a.readout))
            if (i+1) % 2000 == 0: print(f"   [{tag}/{kind}] {i+1}/{len(Xa)}", flush=True)
        return np.asarray(rows, dtype=np.float32)

    # reuse the reservoir run: compute per-step features ONCE per image, derive both readouts
    def both_feats(Xa, tag):
        cl, qu = [], []
        for i in range(len(Xa)):
            fs = per_step_features(res, Xa[i])
            cl.append(to_readout(fs, n, "classical", a.readout))
            qu.append(to_readout(fs, n, "quantum", a.readout))
            if (i+1) % 2000 == 0: print(f"   [{tag}] {i+1}/{len(Xa)}", flush=True)
        return np.asarray(cl, np.float32), np.asarray(qu, np.float32)

    cl_tr, qu_tr = both_feats(Xtr_a, "train"); cl_te, qu_te = both_feats(Xte_a, "test")
    results = {}
    for name, Xtr, Xte in (("classical_products", cl_tr, cl_te),
                           ("quantum_correlators", qu_tr, qu_te)):
        yp = ridge_multiclass(Xtr, ytr, Xte, a.alpha)
        results[name] = {"accuracy": acc(yp, yte), "n_features": Xtr.shape[1]}
        print(f"   {name:<22} acc = {results[name]['accuracy']:.4f} ({Xtr.shape[1]} features)")

    cl = results["classical_products"]["accuracy"]; qa_acc = results["quantum_correlators"]["accuracy"]
    lift = qa_acc - cl; lift_pct = 100*lift/cl if cl > 0 else 0.0
    base = float(np.max(np.bincount(yte)) / len(yte))

    out = {"reservoir": {"L": a.L, "M": a.M, "N": n, "g": a.g, "tau": a.tau},
           "readout": a.readout, "n_train": len(ytr), "n_test": len(yte),
           "majority_baseline": base, "classical_products_acc": cl,
           "quantum_correlators_acc": qa_acc, "quantum_lift_abs": lift,
           "quantum_lift_pct": lift_pct, "quantum_advantage": bool(lift > 0)}
    (dcfg.PROCESSED_DIR / "mnist_results.json").write_text(json.dumps(out, indent=2))

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        figd = dcfg.PROCESSED_DIR / "figures"; figd.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(5.5, 4))
        bars = ax.bar(["majority\nbaseline","classical\n<Zi><Zj>","quantum\n<ZiZj>"],
                      [base, cl, qa_acc], color=["#bbb","#4575b4","#1a9850"], edgecolor="k")
        ax.set_ylabel("test accuracy"); ax.set_ylim(0, 1)
        ax.set_title(f"MNIST ({a.readout} readout, N={n}): quantum vs classical\n"
                     f"quantum lift = {lift:+.3f} ({lift_pct:+.1f}%)")
        for b, v in zip(bars, [base, cl, qa_acc]):
            ax.text(b.get_x()+b.get_width()/2, v+0.01, f"{v:.3f}", ha="center", fontsize=9)
        fig.tight_layout(); fig.savefig(figd / "fig9_mnist_quantum_advantage.png", dpi=130); plt.close(fig)
    except Exception as e:
        print(f"   [figure skipped: {e}]")

    headline = (f"MNIST ({a.readout} readout, N={n}): quantum {qa_acc:.3f} vs classical {cl:.3f} "
                f"({lift_pct:+.1f}%), both vs {base:.3f} baseline -- "
                + ("QUANTUM READOUT WINS." if lift > 0 else "no quantum edge at this size."))
    practical = ("Image/pattern classification is the canonical nonlinear ML task. A quantum "
                 "reservoir that classifies MNIST well -- and where genuine two-body quantum "
                 "features beat their classical surrogate -- shows the device does useful, "
                 "non-classical computation, complementing the time-series forecasting use case.")
    qa = {"claim": "Two-body correlations <ZiZj> from the entangled reservoir add nonlinear "
                   "discriminative power that classical products <Zi><Zj> of the same measurements "
                   "cannot reproduce.",
          "evidence": f"Same reservoir & images, only the readout differs: quantum {qa_acc:.3f} vs "
                      f"classical {cl:.3f} ({lift_pct:+.1f}%); both >> {base:.3f} majority floor; "
                      f"all-timestep readout ({a.readout}) retains the whole image.",
          "verdict": ("QUANTUM ADVANTAGE on a nonlinear task -- the complement to the (linear) "
                      "volatility result where correlators did not help."
                      if lift > 0 else
                      "No quantum edge yet -- scale N (g-unlocked) and images; capacity probe says "
                      "the correlator advantage grows with N.")}

    S.write_xai(
        script_file=str(Path(__file__)),
        title="MNIST classification -- quantum correlators vs classical products (all-timestep)",
        headline=headline, practical_use=practical, quantum_advantage=qa,
        purpose=("Quantum-advantage test on a nonlinear task with the corrected ALL-TIMESTEP "
                 "readout: does <ZiZj> beat <Zi><Zj> on MNIST, same reservoir & images?"),
        inputs={"reservoir": f"Ising L={a.L},M={a.M},N={n},g={a.g},tau={a.tau}",
                "readout": f"{a.readout} (all-timestep retains the whole {nsteps}-row image)",
                "images": f"{len(ytr)} train / {len(yte)} test (subsampled)",
                "classifier": f"ridge one-vs-rest, alpha={a.alpha}"},
        method=["Run each image's row-sequence through the reservoir; collect per-step features "
                "with correlators.",
                f"Readout='{a.readout}': 'all' flattens every step (whole image), 'pool' uses "
                "mean+last, 'last' is the broken v1 baseline.",
                "Build equal-dimension classical-product vs quantum-correlator readouts (only the "
                "pair-block differs); ridge multiclass; compare accuracy and the quantum lift."],
        outputs={"data/processed/mnist_results.json": "accuracies + quantum lift",
                 "data/processed/figures/fig9_mnist_quantum_advantage.png": "accuracy bars",
                 "07_mnist_xai.txt": "this file"},
        results_table=(
            f"  readout = {a.readout}   reservoir N={n}   features/readout = "
            f"{results['classical_products']['n_features']}\n"
            f"  majority-class baseline : {base:.4f}\n"
            f"  classical <Zi><Zj>      : {cl:.4f}\n"
            f"  quantum   <ZiZj>        : {qa_acc:.4f}\n"
            f"  ----------------------------------------\n"
            f"  quantum lift            : {lift:+.4f}  ({lift_pct:+.1f}%)"),
        interpretation=[
            headline,
            "v1 used last-step readout and scored ~26% because echo-state fading memory makes the "
            "final state forget the top of the image; the all-timestep readout fixes that.",
            "Equal dimension + shared <Z> block means any quantum-vs-classical gap is due to the "
            "two-body correlations specifically, not feature count.",
            "Scaling: capacity probe shows C2_corr grows with N, so push N (g-unlocked to N=8) and "
            "image count -- the clean quantum-advantage demonstration for qBraid at 10-20 qubits.",
        ],
        glossary=["accuracy higher=better; quantum lift = quantum_acc - classical_acc; readout "
                  "'all' = features from every timestep (retains whole image)."],
        caveats=["Subsampled MNIST for the density-matrix engine; accuracy rises with more images "
                 "and larger N. Single split; alpha not tuned per readout."])
    print(f"\n[mnist] readout={a.readout} quantum lift {lift:+.4f} ({lift_pct:+.1f}%) advantage={lift>0}")
    print(f"[mnist] classical {cl:.4f} | quantum {qa_acc:.4f} | baseline {base:.4f}")
    print(f"[mnist] saved mnist_results.json + 07_mnist_xai.txt + fig9")


if __name__ == "__main__":
    main()
