#!/usr/bin/env python3
"""
experiments/12_mnist_input_scaling.py  --  quantum-lift-vs-INPUT-RICHNESS (B) curve
-----------------------------------------------------------------------------------
10_mnist_scaling showed the quantum advantage is flat in N (memory). 11_mnist_richer
showed it QUADRUPLED (lift +0.02 -> +0.08) going from B=1 to B=2 input qubits. That
identifies the real scaling axis: INPUT RICHNESS, not memory. This sweeps B=1,2,3,4 at
(roughly) FIXED memory M and measures the quantum-correlator lift vs B.

Why B should help: each extra input qubit creates genuine cross-correlations
<Z_input_i . Z_memory_j / Z_input_j> between different parts of the image -- nonlinear
structure the classical product surrogate <Zi><Zj> cannot reproduce. A rising lift-vs-B
curve is the scaling argument that maps onto richer encodings on more qubits at qBraid.

Holds memory fixed (--M, default 4 = ESP-validated) so N = B + M (B=1..4 -> N=5..8).
Reuses encoding/02_mnist_richer.block_encode in-memory (no re-fetch). Same rigor as
10/11: all-timestep readout, equal-dim classical vs quantum, McNemar + bootstrap CI,
--append merge, honest (noise-aware) trend labelling, truthful figure-save message.

    python experiments/12_mnist_input_scaling.py --B_list 1,2,3 --M 4 --g 2.0
    python experiments/12_mnist_input_scaling.py --B_list 4 --M 4 --g 2.0 --append   # add B=4 (N=8, ~28min)
Outputs: data/processed/mnist_input_scaling_results.json,
         experiments/12_mnist_input_scaling_xai.txt,
         data/processed/figures/fig14_mnist_lift_vs_B.png
"""
from __future__ import annotations
import argparse, importlib.util, json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import forecast_lib as F
S = F.S; qcfg = F.qcfg; dcfg = F.dcfg

# reuse the richer-encoding helpers (block_encode, _read_idx, RAW, FILES) in-memory
_spec = importlib.util.spec_from_file_location("enc02", ROOT / "encoding" / "02_mnist_richer.py")
enc02 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(enc02)


def fit_pred(Xtr, ytr, Xte, alpha):
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd < 1e-12] = 1.0
    Xtr = (Xtr-mu)/sd; Xte = (Xte-mu)/sd; Y = np.eye(10)[ytr]
    W = np.linalg.solve(Xtr.T@Xtr + alpha*np.eye(Xtr.shape[1]), Xtr.T@Y)
    return np.argmax(Xte@W, axis=1)

def run_one_B(B, M, raw_tr, ytr, raw_te, yte, g, tau, alpha):
    Xtr = enc02.block_encode(raw_tr, B); Xte = enc02.block_encode(raw_te, B)   # (n,28,B)
    res = S.build(B, M, tau, g); n = res.n; iu, ju = np.triu_indices(n, 1)
    ratio = B / n
    def both(Xa, tag):
        cl, qu = [], []
        for i, img in enumerate(Xa):
            fs = res.run(img, "zero", False, correlators=True)
            Z = fs[:, :n]
            cl.append(np.concatenate([Z, Z[:, iu]*Z[:, ju]], axis=1).reshape(-1))
            qu.append(fs.reshape(-1))
            if (i+1) % 1000 == 0: print(f"      [B={B} {tag}] {i+1}/{len(Xa)}", flush=True)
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
        print(f"   [B={B}] WARNING input ratio B/N={ratio:.2f} > 0.5 -- ESP may be weak; raise g.")
    return {"B": B, "M": M, "N": n, "input_ratio": ratio, "n_features": cl_tr.shape[1],
            "acc_classical": acc_cl, "acc_quantum": acc_qu, "lift": acc_qu-acc_cl,
            "lift_pct": 100*(acc_qu-acc_cl)/acc_cl if acc_cl > 0 else 0.0, "lift_ci95": ci,
            "mcnemar_p": float(p), "n01_qu_right": n01, "n10_cl_right": n10,
            "significant": bool(p < 0.05 and acc_qu > acc_cl)}


def honest_trend(rows, axis_key, axis_name):
    """Label a trend only if the change exceeds CI noise; detect an interior PEAK."""
    if len(rows) < 2:
        return f"single point ({rows[0]['lift']:+.3f})", 0.0
    xv = np.array([r[axis_key] for r in rows], float); lf = np.array([r["lift"] for r in rows])
    slope = float(np.polyfit(xv, lf, 1)[0])
    span = slope * (xv.max() - xv.min())
    halfw = float(np.mean([(r["lift_ci95"][1]-r["lift_ci95"][0])/2 for r in rows]))
    allsig = all(r["significant"] for r in rows)
    sig = ", all significant" if allsig else ""
    imax = int(np.argmax(lf))
    # interior peak: rose to it and fell from it, both beyond noise
    if (0 < imax < len(rows)-1 and (lf[imax]-lf[0]) > halfw and (lf[imax]-lf[-1]) > halfw):
        return f"PEAKS at {axis_name}={int(xv[imax])} (~{lf[imax]:+.3f}), declines after" + sig, slope
    if abs(span) <= halfw:
        return f"FLAT/sustained (~{lf.mean():+.3f})" + sig, slope
    return ((f"RISING with {axis_name}" if span > 0 else f"DECLINING with {axis_name}") + sig), slope


def _report(rows, M, gval, base, ntr, nte, alpha, rj):
    trend, slope = honest_trend(rows, "B", "B")
    allsig = all(r["significant"] for r in rows)
    Bv = np.array([r["B"] for r in rows], float); lift = np.array([r["lift"] for r in rows])

    fig_ok = False
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        figd = dcfg.PROCESSED_DIR / "figures"; figd.mkdir(parents=True, exist_ok=True)
        fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.2))
        axL.plot(Bv, [r["acc_classical"] for r in rows], "o-", color="#4575b4", label="classical <Zi><Zj>")
        axL.plot(Bv, [r["acc_quantum"] for r in rows], "s-", color="#1a9850", label="quantum <ZiZj>")
        axL.axhline(base, ls=":", color="#bbb", label="majority baseline")
        axL.set_xlabel("input richness B (input qubits)"); axL.set_ylabel("test accuracy")
        axL.set_title(f"Accuracy vs B (M={M} fixed)"); axL.set_xticks(Bv); axL.legend(fontsize=8)
        lo = [r["lift"]-r["lift_ci95"][0] for r in rows]; hi = [r["lift_ci95"][1]-r["lift"] for r in rows]
        axR.errorbar(Bv, lift, yerr=[lo, hi], fmt="o-", color="#1a9850", capsize=4, lw=2)
        axR.axhline(0, ls="--", color="#d73027")
        for r in rows:
            axR.annotate(("p=%.0e" % r["mcnemar_p"]) + ("*" if r["significant"] else ""),
                         (r["B"], r["lift"]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
        axR.set_xlabel("input richness B (input qubits)"); axR.set_ylabel("quantum lift (acc gap)")
        axR.set_title(f"Quantum lift vs B  ({trend})"); axR.set_xticks(Bv)
        fig.tight_layout(); fig.savefig(figd / "fig14_mnist_lift_vs_B.png", dpi=130); plt.close(fig)
        fig_ok = True
    except Exception as e:
        print(f"   [figure skipped: {e}]")

    headline = (f"MNIST quantum lift vs INPUT RICHNESS B (M={M}): " +
                " -> ".join(f"B={r['B']}(N={r['N']}):{r['lift']:+.3f}" + ("*" if r['significant'] else "")
                            for r in rows) + f"  (trend: {trend}).")
    qa = {"claim": "The quantum-correlator advantage scales with INPUT richness B (more input qubits "
                   "-> more cross-part image correlations), not with memory N.",
          "evidence": headline + " (B=1 is the original row-sum encoding.)",
          "verdict": ("RISING with B -- richer encodings on more qubits at qBraid should widen it."
                      if trend.startswith("RISING") else
                      f"{trend}. Optimal input richness at fixed memory M -- to push B higher the "
                      "memory must grow too (higher N), which needs qBraid-scale hardware.")}
    tbl = "  B   M   N   classical  quantum    lift   McNemar p  sig  ratio  feats  sec\n  " + "-"*74 + "\n"
    for r in rows:
        tbl += (f"  {r['B']:<3} {r['M']:<3} {r['N']:<3} {r['acc_classical']:>8.4f} "
                f"{r['acc_quantum']:>8.4f} {r['lift']:>+7.4f} {r['mcnemar_p']:>9.2e}  "
                f"{'*' if r['significant'] else ' '}   {r['input_ratio']:.2f}  {r['n_features']:>4} {r['seconds']:>5}\n")

    S.write_xai(
        script_file=str(Path(__file__)), title="MNIST quantum lift vs input richness B",
        headline=headline, quantum_advantage=qa,
        practical_use="Identifies the lever that actually scales the quantum advantage: feeding more "
                      "of the input through more input qubits. This is the design rule for getting "
                      "value from larger quantum hardware -- scale the encoding, not just the memory.",
        purpose="Sweep input richness B (input qubits) at fixed memory M and measure how the "
                "quantum-correlator advantage on MNIST scales with B.",
        inputs={"B values": str([r["B"] for r in rows]), "fixed memory M": M, "N": "B + M",
                "images": f"{ntr} train / {nte} test (same across B)", "g": gval,
                "classifier": f"ridge one-vs-rest alpha={alpha}, all-timestep readout"},
        method=["For each B: block-encode images into B scalars/step, build reservoir (B input + M "
                "memory), all-timestep classical vs quantum readouts, ridge, accuracy.",
                "McNemar + bootstrap CI per B; honest trend label (only call a direction if the "
                "change across B exceeds the CI noise). B=1 reproduces the original row-sum encoding."],
        outputs={"data/processed/mnist_input_scaling_results.json": "per-B results",
                 "data/processed/figures/fig14_mnist_lift_vs_B.png": "accuracy & lift vs B",
                 "12_mnist_input_scaling_xai.txt": "this file"},
        results_table=tbl,
        interpretation=[headline,
            "Memory M is fixed, so any change in lift is due to input richness B, not memory.",
            "B=1 is the original row-sum (the 10_mnist_scaling baseline); the B=1->2 jump already "
            "quadrupled the lift. A rising lift-vs-B curve is the scaling argument for qBraid.",
            "If RISING continues at B=3,4: richer encodings on more qubits widen the advantage. If it "
            "saturates: there is an optimal input richness for this task/encoding.",
            "ESP: input ratio B/N rises with B at fixed M; keep it <= ~0.5 or raise g."],
        glossary=["B = input qubits (column blocks/step); M = fixed memory; N=B+M; lift = quantum_acc "
                  "- classical_acc; trend labelled RISING/DECLINING only if it exceeds CI noise."],
        caveats=["Density-matrix cost set by N=B+M, so larger B costs more (B=4 -> N=8). Single "
                 "subsample (shared across B); g/tau fixed. Input ratio grows with B."])
    print(f"\n[input-scaling] trend: {trend} (slope {slope:+.4f}/B); all-significant={allsig}")
    print(f"[input-scaling] saved mnist_input_scaling_results.json + 12_mnist_input_scaling_xai.txt" +
          (" + fig14" if fig_ok else " (FIGURE NOT SAVED -- see [figure skipped] above)"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B_list", default="1,2,3,4")
    ap.add_argument("--M", type=int, default=4, help="fixed memory qubits; N = B + M")
    ap.add_argument("--n_train", type=int, default=2000)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--g", type=float, default=2.0)
    ap.add_argument("--tau", type=float, default=0.2)
    ap.add_argument("--alpha", type=float, default=10.0)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--replot", action="store_true",
                    help="regenerate figure + XAI from existing JSON (no reservoir runs)")
    a = ap.parse_args()
    Bs = [int(x) for x in a.B_list.split(",") if x.strip()]

    rj = dcfg.PROCESSED_DIR / "mnist_input_scaling_results.json"
    if a.replot:
        if not rj.exists(): sys.exit(f"no existing {rj} to replot.")
        prev = json.loads(rj.read_text())
        rows = prev["rows"]; M = prev["M"]; gval = prev["g"]; base = prev["majority_baseline"]
        ntr = prev["n_train"]; nte = prev["n_test"]; alpha = a.alpha
        print(f"[input-scaling] REPLOT from {rj}: B={[r['B'] for r in rows]} (no reservoir runs)")
        _report(rows, M, gval, base, ntr, nte, alpha, rj); return

    miss = [f for f in enc02.FILES.values() if not (enc02.RAW / f).exists()]
    if miss: sys.exit(f"missing cached IDX in {enc02.RAW}: {miss}\n  -> run `python data/03_fetch_mnist.py` first.")
    tr_img = enc02._read_idx(enc02.RAW / enc02.FILES["train_images"])
    tr_lbl = enc02._read_idx(enc02.RAW / enc02.FILES["train_labels"]).astype(int)
    te_img = enc02._read_idx(enc02.RAW / enc02.FILES["test_images"])
    te_lbl = enc02._read_idx(enc02.RAW / enc02.FILES["test_labels"]).astype(int)
    rng = np.random.default_rng(qcfg.SEED)               # SAME images for every B
    tri = rng.choice(len(tr_img), min(a.n_train, len(tr_img)), replace=False)
    tei = rng.choice(len(te_img), min(a.n_test, len(te_img)), replace=False)
    raw_tr, ytr = tr_img[tri], tr_lbl[tri]; raw_te, yte = te_img[tei], te_lbl[tei]
    base = float(np.max(np.bincount(yte)) / len(yte))
    print(f"[input-scaling] B_list={Bs} | M={a.M} (N=B+M) | {len(ytr)} train / {len(yte)} test | g={a.g}")

    rows = []
    for B in Bs:
        t0 = time.time(); print(f"  [B={B}] N={B+a.M} (B input + {a.M} memory) ...", flush=True)
        r = run_one_B(B, a.M, raw_tr, ytr, raw_te, yte, a.g, a.tau, a.alpha)
        r["seconds"] = round(time.time()-t0, 1); rows.append(r)
        print(f"  [B={B}] classical {r['acc_classical']:.4f} | quantum {r['acc_quantum']:.4f} | "
              f"lift {r['lift']:+.4f} ({r['lift_pct']:+.1f}%) | McNemar p={r['mcnemar_p']:.2e} | "
              f"{r['seconds']}s", flush=True)

    rj = dcfg.PROCESSED_DIR / "mnist_input_scaling_results.json"
    if a.append and rj.exists():
        prev = json.loads(rj.read_text())
        same = (prev.get("M") == a.M and abs(prev.get("g", -1)-a.g) < 1e-9
                and prev.get("n_train") == len(ytr) and prev.get("n_test") == len(yte))
        if same:
            merged = {r["B"]: r for r in prev.get("rows", [])}
            for r in rows: merged[r["B"]] = r
            rows = [merged[k] for k in sorted(merged)]
            print(f"  [append] merged -> B={[r['B'] for r in rows]}")
        else:
            print("  [append] WARNING: existing results differ (M/g/images) -- overwriting.")
    out = {"M": a.M, "B_list": [r["B"] for r in rows], "n_train": len(ytr), "n_test": len(yte),
           "g": a.g, "tau": a.tau, "majority_baseline": base, "rows": rows}
    rj.write_text(json.dumps(out, indent=2))

    _report(rows, a.M, a.g, base, len(ytr), len(yte), a.alpha, rj)


if __name__ == "__main__":
    main()
