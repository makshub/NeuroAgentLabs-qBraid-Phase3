#!/usr/bin/env python3
"""
experiments/10_mnist_scaling.py  --  QUANTUM-LIFT-vs-N scaling curve (the headline figure)
------------------------------------------------------------------------------------------
The capacity probe predicts the two-body-correlation advantage <ZiZj> over its classical
surrogate <Zi><Zj> GROWS with reservoir size N. This sweeps N (default 6,7,8; L=1 input,
M=N-1 memory; g unlocked so higher N keeps the echo-state property) and, at each N, runs
the same quantum-advantage test as 07 (all-timestep readout, equal-dimension classical vs
quantum readouts) with a McNemar paired test + bootstrap CI on the accuracy gap.

Output is a lift-vs-N curve: a RISING curve is the single most compelling quantum-advantage
result we can show, and it directly motivates the qBraid 10-20 qubit scale-up.

IMPORTANT (compute): the density-matrix engine cost rises steeply with N (state is 2^N x 2^N).
Rough wall-times at n_train=2000,n_test=1000: N=6 ~2 min, N=7 ~4 min, N=8 ~10-20 min.
Use --N_list 6,7 first if you want a quick look, then add 8 (or run it alone) later.

    python experiments/10_mnist_scaling.py
    python experiments/10_mnist_scaling.py --N_list 6,7 --n_train 3000 --n_test 1500
    python experiments/10_mnist_scaling.py --N_list 8 --n_train 1500 --n_test 1000 --g 2.0
Outputs: data/processed/mnist_scaling_results.json, experiments/10_mnist_scaling_xai.txt,
         data/processed/figures/fig12_mnist_quantum_lift_vs_N.png
"""
from __future__ import annotations
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forecast_lib as F
S = F.S; qcfg = F.qcfg; dcfg = F.dcfg


def fit_pred(Xtr, ytr, Xte, alpha):
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd < 1e-12] = 1.0
    Xtr = (Xtr-mu)/sd; Xte = (Xte-mu)/sd; Y = np.eye(10)[ytr]
    W = np.linalg.solve(Xtr.T@Xtr + alpha*np.eye(Xtr.shape[1]), Xtr.T@Y)
    return np.argmax(Xte@W, axis=1)

def run_one_N(N, Xtr_a, ytr, Xte_a, yte, g, tau, alpha):
    res = S.build(1, N-1, tau, g); n = res.n; iu, ju = np.triu_indices(n, 1)
    def both(Xa, tag):
        cl, qu = [], []
        for i, img in enumerate(Xa):
            fs = res.run(img.reshape(-1, 1), "zero", False, correlators=True)
            Z = fs[:, :n]
            cl.append(np.concatenate([Z, Z[:, iu]*Z[:, ju]], axis=1).reshape(-1))
            qu.append(fs.reshape(-1))
            if (i+1) % 1000 == 0: print(f"      [N={n} {tag}] {i+1}/{len(Xa)}", flush=True)
        return np.asarray(cl, np.float32), np.asarray(qu, np.float32)
    cl_tr, qu_tr = both(Xtr_a, "train"); cl_te, qu_te = both(Xte_a, "test")
    yp_cl = fit_pred(cl_tr, ytr, cl_te, alpha); yp_qu = fit_pred(qu_tr, ytr, qu_te, alpha)
    cl_hit = (yp_cl == yte); qu_hit = (yp_qu == yte)
    acc_cl = float(cl_hit.mean()); acc_qu = float(qu_hit.mean())
    n01 = int(np.sum(~cl_hit & qu_hit)); n10 = int(np.sum(cl_hit & ~qu_hit))
    stat = (abs(n01-n10)-1)**2 / max(n01+n10, 1)
    p = math.erfc(math.sqrt(stat/2)) if (n01+n10) > 0 else 1.0
    rng = np.random.default_rng(qcfg.SEED); gaps = []
    for _ in range(3000):
        idx = rng.integers(0, len(yte), len(yte)); gaps.append(qu_hit[idx].mean()-cl_hit[idx].mean())
    ci = (float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5)))
    return {"N": n, "n_features": cl_tr.shape[1], "acc_classical": acc_cl,
            "acc_quantum": acc_qu, "lift": acc_qu-acc_cl,
            "lift_pct": 100*(acc_qu-acc_cl)/acc_cl if acc_cl > 0 else 0.0,
            "lift_ci95": ci, "mcnemar_p": float(p), "n01_qu_right": n01,
            "n10_cl_right": n10, "significant": bool(p < 0.05 and acc_qu > acc_cl)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N_list", default="6,7,8")
    ap.add_argument("--n_train", type=int, default=2000)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--g", type=float, default=1.5)
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--alpha", type=float, default=10.0)
    ap.add_argument("--append", action="store_true",
                    help="merge these N into existing mnist_scaling_results.json "
                         "(same g/tau/images) instead of overwriting -- saves re-running costly N")
    a = ap.parse_args()
    Ns = [int(x) for x in a.N_list.split(",") if x.strip()]

    enc = dict(np.load(dcfg.PROCESSED_DIR / "encoded_circuits.npz", allow_pickle=True))
    Xtr_a = enc["mnist_train_angles"]; ytr = enc["mnist_y_train"].astype(int)
    Xte_a = enc["mnist_test_angles"];  yte = enc["mnist_y_test"].astype(int)
    rng = np.random.default_rng(qcfg.SEED)   # SAME subsample for every N -> clean curve
    tri = rng.choice(len(Xtr_a), min(a.n_train, len(Xtr_a)), replace=False)
    tei = rng.choice(len(Xte_a), min(a.n_test, len(Xte_a)), replace=False)
    Xtr_a, ytr = Xtr_a[tri], ytr[tri]; Xte_a, yte = Xte_a[tei], yte[tei]
    base = float(np.max(np.bincount(yte)) / len(yte))
    print(f"[scaling] N_list={Ns}  {len(ytr)} train / {len(yte)} test  g={a.g} tau={a.tau}")

    rows = []
    for N in Ns:
        t0 = time.time(); print(f"  [N={N}] building features (L=1, M={N-1}) ...", flush=True)
        r = run_one_N(N, Xtr_a, ytr, Xte_a, yte, a.g, a.tau, a.alpha)
        r["seconds"] = round(time.time()-t0, 1); rows.append(r)
        print(f"  [N={N}] classical {r['acc_classical']:.4f} | quantum {r['acc_quantum']:.4f} | "
              f"lift {r['lift']:+.4f} ({r['lift_pct']:+.1f}%) | McNemar p={r['mcnemar_p']:.2e} | "
              f"{r['seconds']}s", flush=True)

    rj = dcfg.PROCESSED_DIR / "mnist_scaling_results.json"
    if a.append and rj.exists():
        prev = json.loads(rj.read_text())
        same = (abs(prev.get("g", -1) - a.g) < 1e-9 and abs(prev.get("tau", -1) - a.tau) < 1e-9
                and prev.get("n_train") == len(ytr) and prev.get("n_test") == len(yte))
        if same:
            merged = {r["N"]: r for r in prev.get("rows", [])}
            for r in rows: merged[r["N"]] = r          # new N replaces / adds
            rows = [merged[k] for k in sorted(merged)]
            print(f"  [append] merged with existing -> N={[r['N'] for r in rows]}")
        else:
            print("  [append] WARNING: existing results have different g/tau/images -- not merging, overwriting.")
    out = {"N_list": [r["N"] for r in rows], "n_train": len(ytr), "n_test": len(yte),
           "g": a.g, "tau": a.tau, "majority_baseline": base, "rows": rows}
    (dcfg.PROCESSED_DIR / "mnist_scaling_results.json").write_text(json.dumps(out, indent=2))

    # trend: does lift rise with N?
    Nv = np.array([r["N"] for r in rows], float); lift = np.array([r["lift"] for r in rows])
    slope = float(np.polyfit(Nv, lift, 1)[0]) if len(rows) > 1 else 0.0
    rising = slope > 0
    allsig = all(r["significant"] for r in rows)
    if len(rows) >= 2:
        span = slope * (Nv.max() - Nv.min())
        halfw = float(np.mean([(r["lift_ci95"][1]-r["lift_ci95"][0])/2 for r in rows]))
        if abs(span) <= halfw:
            trend = f"FLAT/sustained (~{lift.mean():+.3f})" + (", all significant" if allsig else "")
        else:
            trend = (("RISING with N" if span > 0 else "DECLINING with N")
                     + (", all significant" if allsig else ""))
    else:
        trend = f"single point ({lift.mean():+.3f})"

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        figd = dcfg.PROCESSED_DIR / "figures"; figd.mkdir(parents=True, exist_ok=True)
        fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.2))
        axL.plot(Nv, [r["acc_classical"] for r in rows], "o-", color="#4575b4", label="classical <Zi><Zj>")
        axL.plot(Nv, [r["acc_quantum"] for r in rows], "s-", color="#1a9850", label="quantum <ZiZj>")
        axL.axhline(base, ls="--", color="#999", label="majority baseline")
        axL.set_xlabel("reservoir size N (qubits)"); axL.set_ylabel("test accuracy")
        axL.set_title("Accuracy vs N"); axL.set_xticks(Nv); axL.legend(fontsize=8)
        lo = [r["lift"]-r["lift_ci95"][0] for r in rows]; hi = [r["lift_ci95"][1]-r["lift"] for r in rows]
        axR.errorbar(Nv, lift, yerr=[lo, hi], fmt="o-", color="#1a9850", capsize=4, lw=2)
        axR.axhline(0, ls="--", color="#d73027")
        for r in rows:
            axR.annotate(("p=%.0e" % r["mcnemar_p"]) + ("*" if r["significant"] else ""),
                         (r["N"], r["lift"]), textcoords="offset points", xytext=(0, 8),
                         ha="center", fontsize=8)
        axR.set_xlabel("reservoir size N (qubits)"); axR.set_ylabel("quantum lift (acc gap)")
        axR.set_title(f"Quantum lift vs N  (trend {'RISING' if rising else 'flat/falling'}, "
                      f"slope={slope:+.4f}/qubit)"); axR.set_xticks(Nv)
        fig.tight_layout(); fig.savefig(figd / "fig12_mnist_quantum_lift_vs_N.png", dpi=130); plt.close(fig)
    except Exception as e:
        print(f"   [figure skipped: {e}]")

    tbl = "  N   classical  quantum    lift    lift%   McNemar p   sig  feats  sec\n  " + "-"*68 + "\n"
    for r in rows:
        tbl += (f"  {r['N']:<3} {r['acc_classical']:>8.4f} {r['acc_quantum']:>8.4f} "
                f"{r['lift']:>+8.4f} {r['lift_pct']:>6.1f}  {r['mcnemar_p']:>9.2e}  "
                f"{'*' if r['significant'] else ' '}    {r['n_features']:>4}  {r['seconds']:>4}\n")

    headline = (f"MNIST quantum lift vs N (g={a.g}): " +
                " -> ".join(f"N={r['N']}:{r['lift']:+.3f}" + ("*" if r['significant'] else "")
                            for r in rows) +
                f"  (trend: {trend}; slope {slope:+.4f}/qubit). " +
                ("Quantum advantage holds and stays significant as N grows (ESP maintained via g)."
                 if allsig else "Some sizes not significant -- check ESP (raise g) / image count."))
    qa = {"claim": "The two-body-correlation advantage <ZiZj> over the classical surrogate "
                   "<Zi><Zj> grows with reservoir size N, as predicted by the capacity probe.",
          "evidence": headline,
          "verdict": (f"Quantum advantage {trend}; significant at every tested N -- supports the "
                      "10-20 qubit scale-up on qBraid (ESP must be maintained via g=h/J)."
                      if allsig else
                      f"Quantum advantage {trend}, but not significant at all N -- raise g to keep "
                      "ESP at higher N, and/or increase image count.")}

    S.write_xai(
        script_file=str(Path(__file__)),
        title="MNIST quantum-lift-vs-N scaling curve",
        headline=headline, quantum_advantage=qa,
        practical_use="A rising quantum-lift-vs-N curve is the clearest demonstration that the "
                      "device's non-classical features become MORE valuable as the quantum system "
                      "grows -- the core argument for scaling to real quantum hardware.",
        purpose="Sweep reservoir size N and measure how the quantum-correlator advantage on MNIST "
                "scales, testing the capacity-probe prediction that it grows with N.",
        inputs={"N values": str(Ns), "reservoir": f"L=1, M=N-1, g={a.g}, tau={a.tau}",
                "images": f"{len(ytr)} train / {len(yte)} test (same subsample across N)",
                "classifier": f"ridge one-vs-rest alpha={a.alpha}, all-timestep readout"},
        method=["For each N: build reservoir, run all images (all-timestep readout), form "
                "equal-dimension classical vs quantum readouts, fit ridge, measure accuracy.",
                "Significance per N: McNemar paired test + bootstrap CI on the accuracy gap.",
                "Fit a line to lift-vs-N; a positive slope confirms the capacity prediction."],
        outputs={"data/processed/mnist_scaling_results.json": "per-N accuracies, lifts, CIs, p",
                 "data/processed/figures/fig12_mnist_quantum_lift_vs_N.png": "the scaling curve",
                 "10_mnist_scaling_xai.txt": "this file"},
        results_table=tbl,
        interpretation=[
            headline,
            "Each N uses the SAME images and an equal-dimension readout, so any change in lift is "
            "due to N (more qubits -> richer two-body correlation structure), not data or feature count.",
            "If rising: the qBraid 10-20 qubit port should widen the advantage further -- the curve "
            "is the extrapolation argument. If flat: raise g toward 2.0 to keep ESP at higher N, and "
            "increase image count for tighter estimates.",
        ],
        glossary=["lift = quantum_acc - classical_acc; slope = OLS slope of lift vs N (per qubit); "
                  "McNemar p<0.05 = the two classifiers differ significantly on the same test set."],
        caveats=["Density-matrix engine cost rises steeply with N; image counts kept modest so N=8 "
                 "is feasible locally. Single subsample per N (shared across N); g/tau fixed. ESP at "
                 "higher N relies on g>=1.5 -- if accuracy collapses at large N, raise g."])
    print(f"\n[scaling] trend: {trend} (slope {slope:+.4f}/qubit); all-significant={allsig}")
    print(f"[scaling] saved mnist_scaling_results.json + 10_mnist_scaling_xai.txt + fig12")


if __name__ == "__main__":
    main()
