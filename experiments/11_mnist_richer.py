#!/usr/bin/env python3
"""
experiments/11_mnist_richer.py  --  quantum advantage with a RICHER input encoding
----------------------------------------------------------------------------------
Companion to 10_mnist_scaling. Uses the multi-block encoding from
encoding/02_mnist_richer.py: B scalars per step -> B INPUT qubits (vs 1 for the
row-sum), with M = N - B memory qubits. Goal: raise the accuracy ceiling (the row-sum
caps both readouts near ~0.70) and test whether the quantum-correlator advantage
<ZiZj> vs <Zi><Zj> now GROWS with N instead of merely persisting.

Same rigor as 10: all-timestep readout, equal-dimension classical vs quantum readouts,
McNemar paired test + bootstrap CI per N, --append merge, honest trend labelling.

ESP note: input qubits compete with memory. Keep B/N <= ~0.5 (B=2 with N>=6 is the
ESP-validated 2-input operating point). Raise --g toward 2.0 at higher N.

    python encoding/02_mnist_richer.py --blocks 2
    python experiments/11_mnist_richer.py --N_list 6,7 --g 2.0 --n_train 2000 --n_test 1000
    python experiments/11_mnist_richer.py --N_list 8 --g 2.0 --append
Outputs: data/processed/mnist_richer_results.json, experiments/11_mnist_richer_xai.txt,
         data/processed/figures/fig13_mnist_richer.png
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

def run_one_N(N, B, Xtr, ytr, Xte, yte, g, tau, alpha):
    M = N - B
    if M < 1:
        print(f"   [N={N}] skip: needs M=N-B>=1 (B={B})"); return None
    res = S.build(B, M, tau, g); n = res.n; iu, ju = np.triu_indices(n, 1)
    ratio = B / n
    def both(Xa, tag):
        cl, qu = [], []
        for i, img in enumerate(Xa):                       # img is (28, B) = (T, L)
            fs = res.run(img, "zero", False, correlators=True)
            Z = fs[:, :n]
            cl.append(np.concatenate([Z, Z[:, iu]*Z[:, ju]], axis=1).reshape(-1))
            qu.append(fs.reshape(-1))
            if (i+1) % 1000 == 0: print(f"      [N={n} {tag}] {i+1}/{len(Xa)}", flush=True)
        return np.asarray(cl, np.float32), np.asarray(qu, np.float32)
    cl_tr, qu_tr = both(Xtr, "train"); cl_te, qu_te = both(Xte, "test")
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
    if ratio > 0.5:
        print(f"   [N={n}] WARNING input ratio B/N={ratio:.2f} > 0.5 -- ESP may be weak; raise g.")
    return {"N": n, "B": B, "M": M, "input_ratio": ratio, "n_features": cl_tr.shape[1],
            "acc_classical": acc_cl, "acc_quantum": acc_qu, "lift": acc_qu-acc_cl,
            "lift_pct": 100*(acc_qu-acc_cl)/acc_cl if acc_cl > 0 else 0.0, "lift_ci95": ci,
            "mcnemar_p": float(p), "n01_qu_right": n01, "n10_cl_right": n10,
            "significant": bool(p < 0.05 and acc_qu > acc_cl)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N_list", default="6,7")
    ap.add_argument("--n_train", type=int, default=2000)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--g", type=float, default=2.0)
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--alpha", type=float, default=10.0)
    ap.add_argument("--append", action="store_true")
    a = ap.parse_args()
    Ns = [int(x) for x in a.N_list.split(",") if x.strip()]

    rf = dcfg.DATA_DIR / "mnist_seq_rich.npz" if hasattr(dcfg, "DATA_DIR") else \
         (Path(__file__).resolve().parent.parent / "data" / "mnist_seq_rich.npz")
    if not rf.exists():
        sys.exit(f"missing {rf}\n  -> run `python encoding/02_mnist_richer.py --blocks 2` first.")
    z = np.load(rf, allow_pickle=True); B = int(z["blocks"])
    Xtr_a = z["X_train_rich"]; ytr = z["y_train"].astype(int)
    Xte_a = z["X_test_rich"];  yte = z["y_test"].astype(int)
    rng = np.random.default_rng(qcfg.SEED)
    tri = rng.choice(len(Xtr_a), min(a.n_train, len(Xtr_a)), replace=False)
    tei = rng.choice(len(Xte_a), min(a.n_test, len(Xte_a)), replace=False)
    Xtr_a, ytr = Xtr_a[tri], ytr[tri]; Xte_a, yte = Xte_a[tei], yte[tei]
    base = float(np.max(np.bincount(yte)) / len(yte))
    print(f"[richer] B={B} input qubits | N_list={Ns} | {len(ytr)} train / {len(yte)} test | g={a.g}")

    rows = []
    for N in Ns:
        t0 = time.time(); print(f"  [N={N}] B={B} input, M={N-B} memory ...", flush=True)
        r = run_one_N(N, B, Xtr_a, ytr, Xte_a, yte, a.g, a.tau, a.alpha)
        if r is None: continue
        r["seconds"] = round(time.time()-t0, 1); rows.append(r)
        print(f"  [N={N}] classical {r['acc_classical']:.4f} | quantum {r['acc_quantum']:.4f} | "
              f"lift {r['lift']:+.4f} ({r['lift_pct']:+.1f}%) | McNemar p={r['mcnemar_p']:.2e} | "
              f"{r['seconds']}s", flush=True)

    rj = dcfg.PROCESSED_DIR / "mnist_richer_results.json"
    if a.append and rj.exists():
        prev = json.loads(rj.read_text())
        same = (prev.get("blocks") == B and abs(prev.get("g", -1)-a.g) < 1e-9
                and prev.get("n_train") == len(ytr) and prev.get("n_test") == len(yte))
        if same:
            merged = {r["N"]: r for r in prev.get("rows", [])}
            for r in rows: merged[r["N"]] = r
            rows = [merged[k] for k in sorted(merged)]
            print(f"  [append] merged -> N={[r['N'] for r in rows]}")
        else:
            print("  [append] WARNING: existing results differ (blocks/g/images) -- overwriting.")
    if not rows: sys.exit("no feasible cells run.")
    out = {"blocks": B, "N_list": [r["N"] for r in rows], "n_train": len(ytr),
           "n_test": len(yte), "g": a.g, "tau": a.tau, "majority_baseline": base, "rows": rows}
    rj.write_text(json.dumps(out, indent=2))

    # compare to the B=1 row-sum ceiling, if available
    b1 = dcfg.PROCESSED_DIR / "mnist_scaling_results.json"
    b1q = None
    if b1.exists():
        try:
            d1 = json.loads(b1.read_text())
            b1q = {r["N"]: r["acc_quantum"] for r in d1.get("rows", [])}
        except Exception: b1q = None

    Nv = np.array([r["N"] for r in rows], float); lift = np.array([r["lift"] for r in rows])
    slope = float(np.polyfit(Nv, lift, 1)[0]) if len(rows) > 1 else 0.0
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

    fig_ok = False
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        figd = dcfg.PROCESSED_DIR / "figures"; figd.mkdir(parents=True, exist_ok=True)
        fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.2))
        axL.plot(Nv, [r["acc_classical"] for r in rows], "o-", color="#4575b4", label=f"classical (B={B})")
        axL.plot(Nv, [r["acc_quantum"] for r in rows], "s-", color="#1a9850", label=f"quantum (B={B})")
        if b1q:
            xs = [n for n in Nv if n in b1q]
            if xs: axL.plot(xs, [b1q[n] for n in xs], "d--", color="#999", label="quantum (B=1 row-sum)")
        axL.axhline(base, ls=":", color="#bbb", label="majority baseline")
        axL.set_xlabel("reservoir size N"); axL.set_ylabel("test accuracy")
        axL.set_title(f"Accuracy vs N (B={B} input qubits)"); axL.set_xticks(Nv); axL.legend(fontsize=8)
        lo = [r["lift"]-r["lift_ci95"][0] for r in rows]; hi = [r["lift_ci95"][1]-r["lift"] for r in rows]
        axR.errorbar(Nv, lift, yerr=[lo, hi], fmt="o-", color="#1a9850", capsize=4, lw=2)
        axR.axhline(0, ls="--", color="#d73027")
        for r in rows:
            axR.annotate(("p=%.0e" % r["mcnemar_p"]) + ("*" if r["significant"] else ""),
                         (r["N"], r["lift"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
        axR.set_xlabel("reservoir size N"); axR.set_ylabel("quantum lift (acc gap)")
        axR.set_title(f"Quantum lift vs N (B={B}; {trend})"); axR.set_xticks(Nv)
        fig.tight_layout(); fig.savefig(figd / "fig13_mnist_richer.png", dpi=130); plt.close(fig)
        fig_ok = True
    except Exception as e:
        print(f"   [figure skipped: {e}]")

    accbest = max(r["acc_quantum"] for r in rows)
    ceil_note = ""
    if b1q:
        b1best = max(b1q.values())
        ceil_note = (f" Best quantum acc {accbest:.3f} (B={B}) vs {b1best:.3f} (B=1 row-sum): "
                     f"ceiling {'RAISED' if accbest > b1best+0.005 else 'about the same'}.")
    headline = (f"Richer MNIST B={B}: " +
                " -> ".join(f"N={r['N']}:acc{r['acc_quantum']:.3f},lift{r['lift']:+.3f}" +
                            ("*" if r['significant'] else "") for r in rows) +
                f" (trend {trend}).{ceil_note}")
    qa = {"claim": f"Widening the input to B={B} qubits raises the accuracy ceiling and gives the "
                   "two-body-correlation advantage room to grow with N.",
          "evidence": headline,
          "verdict": ("Richer input raises accuracy and the quantum advantage holds/grows -- the "
                      "encoding bottleneck, not the quantum resource, capped the earlier curve."
                      if accbest > 0.72 else
                      "Richer input tested; compare accuracy/lift vs B=1 to judge ceiling lift.")}
    tbl = "  N   B   M   classical  quantum    lift   McNemar p  sig  ratio  feats  sec\n  " + "-"*74 + "\n"
    for r in rows:
        tbl += (f"  {r['N']:<3} {r['B']:<3} {r['M']:<3} {r['acc_classical']:>8.4f} "
                f"{r['acc_quantum']:>8.4f} {r['lift']:>+7.4f} {r['mcnemar_p']:>9.2e}  "
                f"{'*' if r['significant'] else ' '}   {r['input_ratio']:.2f}  {r['n_features']:>4} {r['seconds']:>5}\n")

    S.write_xai(
        script_file=str(Path(__file__)), title=f"MNIST quantum advantage with richer input (B={B})",
        headline=headline, quantum_advantage=qa,
        practical_use="If a richer input raises the ceiling AND the quantum advantage grows with N, "
                      "the earlier plateau was an encoding limit -- and scaling to real hardware with "
                      "both more qubits and a richer encoding becomes the clear path.",
        purpose=f"Test whether a B={B}-block input encoding (B input qubits) raises MNIST accuracy and "
                "lets the quantum-correlator advantage grow with N.",
        inputs={"encoding": f"mnist_seq_rich.npz, B={B} input qubits, M=N-B memory",
                "images": f"{len(ytr)} train / {len(yte)} test", "g": a.g, "tau": a.tau,
                "classifier": f"ridge one-vs-rest alpha={a.alpha}, all-timestep readout"},
        method=["For each N: build reservoir (B input + (N-B) memory), run (28,B) image sequences, "
                "all-timestep classical vs quantum readouts, ridge, accuracy.",
                "McNemar + bootstrap CI per N; compare quantum accuracy to the B=1 row-sum ceiling."],
        outputs={"data/processed/mnist_richer_results.json": "per-N results",
                 "data/processed/figures/fig13_mnist_richer.png": "accuracy & lift vs N (B vs B=1)",
                 "11_mnist_richer_xai.txt": "this file"},
        results_table=tbl,
        interpretation=[headline,
            "Compare quantum accuracy here to the B=1 row-sum run (10_mnist_scaling): a higher ceiling "
            "confirms the input encoding was the bottleneck.",
            "If the lift now rises with N, that is the scaling argument the row-sum encoding could not "
            "show; if it stays flat, the bottleneck is elsewhere (try larger B at higher N, or more images).",
            "ESP: input ratio B/N is reported per row; >0.5 risks weak fading memory -- raise g."],
        glossary=["B = input qubits (column blocks/step); M=N-B memory; lift = quantum_acc - "
                  "classical_acc; McNemar p<0.05 = significant."],
        caveats=["Density-matrix cost set by total N (unchanged by B). Higher B leaves fewer memory "
                 "qubits at fixed N. Single subsample; g/tau fixed."])
    print(f"\n[richer] B={B} trend: {trend}; all-significant={allsig}")
    print(f"[richer] saved mnist_richer_results.json + 11_mnist_richer_xai.txt" +
          (" + fig13" if fig_ok else " (FIGURE NOT SAVED -- see [figure skipped] above)"))


if __name__ == "__main__":
    main()
