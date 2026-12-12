#!/usr/bin/env python3
"""
experiments/13_param_sweep.py  --  1-D and 2-D parameter sweeps with ESP overlay
---------------------------------------------------------------------------------
A reusable workshop tool: sweep ONE reservoir parameter (g, tau, L_rv, L_ex, M, B)
for either task and plot the performance metric vs the parameter, with the echo-state
property (ESP) overlaid so the FEASIBLE optimum is visible. A 2-D mode sweeps two
parameters (default g x tau) and draws a heatmap with ESP-invalid cells masked.

Tasks / metric:
  volatility : metric = multivariate-poly QRC QLIKE vs HAR (LOWER is better).
  mnist      : metric = quantum-correlator lift (acc_quantum - acc_classical, HIGHER better).

Honesty rule: the operating point is selected by VALIDATION (a held-out 20% of train),
not by the test metric. The plotted curve is the TEST metric (for understanding); the
validation-selected optimum is marked separately. ESP-invalid points are never selected.

  # volatility g-sweep (start here):
  python experiments/13_param_sweep.py --task volatility --param g \\
      --values 1.2,1.3,1.4,1.5,1.6,1.7,1.8 \\
      --exog_npz data/processed/sp500_exog.npz --exog_keys ret,dsemi --L_rv 3 --L_ex 1 --M 5 --tau 0.25
  # 2-D g x tau heatmap (the phase diagram):
  python experiments/13_param_sweep.py --task volatility --mode 2d --param g --values 1.3,1.5,1.7,1.9 \\
      --param2 tau --values2 0.2,0.3,0.4 --exog_npz data/processed/sp500_exog.npz --exog_keys ret,dsemi
  # mnist g-sweep (use modest images -- expensive at N=8):
  python experiments/13_param_sweep.py --task mnist --param g --values 1.5,1.75,2.0,2.25 \\
      --B 2 --M 5 --n_train 1000 --n_test 500
Outputs: data/processed/sweep_<task>_<param>[_x_<param2>].json,
         experiments/13_param_sweep_xai.txt,
         data/processed/figures/fig15_sweep_<task>_<param>.png
"""
from __future__ import annotations
import argparse, importlib.util, json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import forecast_lib as F
from reservoir_runner import lag_window
S = F.S; qcfg = F.qcfg; dcfg = F.dcfg; B = F.B
ALPHAS = qcfg.RIDGE_ALPHAS
FLOAT_PARAMS = {"g", "tau"}


def minmax_angles(series, train_mask):
    lo, hi = np.nanmin(series[train_mask]), np.nanmax(series[train_mask])
    return np.clip((series - lo)/((hi-lo) or 1.0), 0, 1) * np.pi

def cv_alpha(pool, y, fit_idx, norm, alphas):
    nm, ns = norm; n = len(fit_idx)
    bnds = np.linspace(int(n*0.45), n, 5).astype(int)
    folds = [(bnds[i], bnds[i+1]) for i in range(4) if bnds[i+1] > bnds[i]]
    best = (alphas[len(alphas)//2], np.inf)
    for al in alphas:
        qs = [F.qlike_pts(np.exp(y[fit_idx[fe:ve]]*ns+nm),
                          np.exp(F.ridge_pred(pool, y, fit_idx[:fe], fit_idx[fe:ve], al)*ns+nm)).mean()
              for fe, ve in folds]
        if np.mean(qs) < best[1]: best = (al, float(np.mean(qs)))
    return best[0], best[1]


# ---------------- volatility evaluation ----------------
def vol_context(exog_npz, channels):
    task = S.load_task(); nm, ns = task["norm"]; y = task["y"]; T = len(y)
    LRV = y*ns + nm; wash = qcfg.WASHOUT
    valid = (np.arange(T) >= wash) & np.isfinite(y)
    tr_idx = np.where(task["train"] & valid)[0]; te_idx = np.where(task["test"] & valid)[0]
    trm = task["train"] & valid
    exA = []
    if channels:
        if not exog_npz or not Path(exog_npz).exists():
            sys.exit(f"--exog_keys {','.join(channels)} given but --exog_npz is missing or not found "
                     f"({exog_npz!r}).\n  Add: --exog_npz data/processed/sp500_exog.npz")
        ez = np.load(exog_npz, allow_pickle=True)
        for k in channels:
            if k not in ez.files:
                sys.exit(f"channel '{k}' not in {exog_npz} (have: {list(ez.files)}). "
                         "Run data/07_make_exog.py first.")
            exA.append(minmax_angles(np.nan_to_num(ez[k].astype(float)[:T],
                       nan=np.nanmedian(ez[k].astype(float)[:T])), trm))
    rv_te = np.exp(LRV[te_idx])
    har_q = float(F.qlike_pts(rv_te, np.exp(F.har_pred(LRV, tr_idx, te_idx))).mean())
    return dict(task=task, nm=nm, ns=ns, y=y, LRV=LRV, tr_idx=tr_idx, te_idx=te_idx,
                rv_te=rv_te, har_q=har_q, exA=exA, angles=task["angles"])

def eval_vol(ctx, cfg, channels, drive_len):
    L = cfg["L_rv"] + len(ctx["exA"])*cfg["L_ex"]   # actual loaded channels (self-consistent)
    res = S.build(L, cfg["M"], cfg["tau"], cfg["g"])
    esp = S.esp_maxdiff(res, L, drive_len=drive_len)
    rvW = lag_window(ctx["angles"], cfg["L_rv"])
    exWs = [lag_window(a, cfg["L_ex"]) for a in ctx["exA"]]
    Fm = res.run(np.concatenate([rvW] + exWs, axis=1) if exWs else rvW, "zero", False, correlators=True)
    n = res.n; Z = Fm[:, :n]; iu, ju = np.triu_indices(n, 1)
    pool = np.concatenate([Z, Z[:, iu]*Z[:, ju]], axis=1)
    y, nm, ns = ctx["y"], ctx["nm"], ctx["ns"]; tr, te = ctx["tr_idx"], ctx["te_idx"]
    al_t, val_q = cv_alpha(pool, y, tr, (nm, ns), ALPHAS)   # val = 4-fold expanding-window CV QLIKE (stable)
    test_q = float(F.qlike_pts(ctx["rv_te"], np.exp(F.ridge_pred(pool, y, tr, te, al_t)*ns+nm)).mean())
    return {"metric_test": test_q, "metric_val": val_q, "har": ctx["har_q"], "N": n, "L": L,
            "esp": float(esp), "esp_valid": bool(esp < S.ESP_OK)}


# ---------------- mnist evaluation ----------------
def mnist_context(n_train, n_test):
    spec = importlib.util.spec_from_file_location("enc02", ROOT / "encoding" / "02_mnist_richer.py")
    enc02 = importlib.util.module_from_spec(spec); spec.loader.exec_module(enc02)
    miss = [f for f in enc02.FILES.values() if not (enc02.RAW / f).exists()]
    if miss: sys.exit(f"missing cached IDX in {enc02.RAW}; run data/03_fetch_mnist.py first.")
    tr_img = enc02._read_idx(enc02.RAW / enc02.FILES["train_images"])
    tr_lbl = enc02._read_idx(enc02.RAW / enc02.FILES["train_labels"]).astype(int)
    te_img = enc02._read_idx(enc02.RAW / enc02.FILES["test_images"])
    te_lbl = enc02._read_idx(enc02.RAW / enc02.FILES["test_labels"]).astype(int)
    rng = np.random.default_rng(qcfg.SEED)
    tri = rng.choice(len(tr_img), min(n_train, len(tr_img)), replace=False)
    tei = rng.choice(len(te_img), min(n_test, len(te_img)), replace=False)
    return dict(enc02=enc02, raw_tr=tr_img[tri], ytr=tr_lbl[tri], raw_te=te_img[tei], yte=te_lbl[tei])

def _fit_pred(Xtr, ytr, Xte, alpha):
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd < 1e-12] = 1.0
    Xtr = (Xtr-mu)/sd; Xte = (Xte-mu)/sd; W = np.linalg.solve(Xtr.T@Xtr + alpha*np.eye(Xtr.shape[1]), Xtr.T@np.eye(10)[ytr])
    return np.argmax(Xte@W, axis=1)

def eval_mnist(ctx, cfg, drive_len, alpha=10.0):
    Bq, M = cfg["B"], cfg["M"]; enc02 = ctx["enc02"]
    res = S.build(Bq, M, cfg["tau"], cfg["g"]); n = res.n; iu, ju = np.triu_indices(n, 1)
    esp = S.esp_maxdiff(res, Bq, drive_len=drive_len)
    def both(raw):
        Xa = enc02.block_encode(raw, Bq); cl, qu = [], []
        for img in Xa:
            fs = res.run(img, "zero", False, correlators=True); Z = fs[:, :n]
            cl.append(np.concatenate([Z, Z[:, iu]*Z[:, ju]], axis=1).reshape(-1)); qu.append(fs.reshape(-1))
        return np.asarray(cl, np.float32), np.asarray(qu, np.float32)
    cl_tr, qu_tr = both(ctx["raw_tr"]); cl_te, qu_te = both(ctx["raw_te"])
    ytr, yte = ctx["ytr"], ctx["yte"]
    nv = max(50, len(ytr)//5); fi = np.arange(len(ytr)-nv); vi = np.arange(len(ytr)-nv, len(ytr))
    # validation lift
    vq = (_fit_pred(qu_tr[fi], ytr[fi], qu_tr[vi], alpha) == ytr[vi]).mean()
    vc = (_fit_pred(cl_tr[fi], ytr[fi], cl_tr[vi], alpha) == ytr[vi]).mean()
    # test lift + McNemar
    yp_c = _fit_pred(cl_tr, ytr, cl_te, alpha); yp_q = _fit_pred(qu_tr, ytr, qu_te, alpha)
    ch_c = (yp_c == yte); ch_q = (yp_q == yte)
    n01 = int(np.sum(~ch_c & ch_q)); n10 = int(np.sum(ch_c & ~ch_q))
    stat = (abs(n01-n10)-1)**2 / max(n01+n10, 1); p = math.erfc(math.sqrt(stat/2)) if (n01+n10) > 0 else 1.0
    return {"metric_test": float(ch_q.mean()-ch_c.mean()), "metric_val": float(vq-vc),
            "acc_quantum": float(ch_q.mean()), "acc_classical": float(ch_c.mean()),
            "mcnemar_p": float(p), "N": n, "L": Bq, "esp": float(esp), "esp_valid": bool(esp < S.ESP_OK)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["volatility", "mnist"], required=True)
    ap.add_argument("--mode", choices=["1d", "2d"], default="1d")
    ap.add_argument("--param", required=True)
    ap.add_argument("--values", required=True)
    ap.add_argument("--param2", default="tau")
    ap.add_argument("--values2", default="0.2,0.3,0.4")
    ap.add_argument("--g", type=float, default=1.5); ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--L_rv", type=int, default=3); ap.add_argument("--L_ex", type=int, default=1)
    ap.add_argument("--M", type=int, default=5); ap.add_argument("--B", type=int, default=2)
    ap.add_argument("--exog_npz", default=""); ap.add_argument("--exog_keys", default="")
    ap.add_argument("--n_train", type=int, default=1000); ap.add_argument("--n_test", type=int, default=500)
    ap.add_argument("--drive_len", type=int, default=400)
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--esp_only", action="store_true",
                    help="map ESP only (fast; skips the QLIKE/lift eval and task/image load)")
    a = ap.parse_args()

    def cast(p, v): return float(v) if p in FLOAT_PARAMS else int(v)
    vals = [cast(a.param, x) for x in a.values.split(",") if x.strip()]
    vals2 = [cast(a.param2, x) for x in a.values2.split(",") if x.strip()] if a.mode == "2d" else [None]
    base = {"g": a.g, "tau": a.tau, "L_rv": a.L_rv, "L_ex": a.L_ex, "M": a.M, "B": a.B}
    channels = [k.strip() for k in a.exog_keys.split(",") if k.strip()]
    lower_better = (a.task == "volatility")

    def eval_esp_only(cfg):
        L = (cfg["L_rv"] + len(channels)*cfg["L_ex"]) if a.task == "volatility" else cfg["B"]
        res = S.build(L, cfg["M"], cfg["tau"], cfg["g"])
        esp = float(S.esp_maxdiff(res, L, drive_len=a.drive_len))
        return {"metric_test": float("nan"), "metric_val": float("nan"), "har": float("nan"),
                "esp": esp, "esp_valid": bool(esp < S.ESP_OK), "N": res.n, "L": L}

    if a.esp_only:
        evf = eval_esp_only; mname = "ESP max-diff"
    elif a.task == "volatility":
        ctx = vol_context(a.exog_npz, channels)
        evf = lambda cfg: eval_vol(ctx, cfg, channels, a.drive_len)
        mname = "QLIKE (multivar QRC)"
    else:
        ctx = mnist_context(a.n_train, a.n_test)
        evf = lambda cfg: eval_mnist(ctx, cfg, a.drive_len)
        mname = "quantum lift (acc gap)"

    rows = []
    for v1 in vals:
        for v2 in vals2:
            cfg = dict(base); cfg[a.param] = v1
            if a.mode == "2d": cfg[a.param2] = v2
            t0 = time.time(); r = evf(cfg)
            r[a.param] = v1
            if a.mode == "2d": r[a.param2] = v2
            r["seconds"] = round(time.time()-t0, 1); rows.append(r)
            tag = f"{a.param}={v1}" + (f", {a.param2}={v2}" if a.mode == "2d" else "")
            print(f"  [{tag}] test={r['metric_test']:+.4f} val={r['metric_val']:+.4f} "
                  f"esp={r['esp']:.3f}{'' if r['esp_valid'] else ' (ESP INVALID)'} N={r['N']} {r['seconds']}s",
                  flush=True)

    tag2 = f"_x_{a.param2}" if a.mode == "2d" else ""
    rj = dcfg.PROCESSED_DIR / f"sweep_{a.task}_{a.param}{tag2}.json"
    if a.append and rj.exists():
        prev = json.loads(rj.read_text())
        if prev.get("param") == a.param and prev.get("mode") == a.mode and prev.get("base") == base:
            keyf = (lambda r: (r[a.param], r.get(a.param2))) if a.mode == "2d" else (lambda r: r[a.param])
            merged = {keyf(r): r for r in prev["rows"]}
            for r in rows: merged[keyf(r)] = r
            rows = [merged[k] for k in sorted(merged, key=lambda t: (t if isinstance(t, tuple) else (t,)))]
            print(f"  [append] merged -> {len(rows)} points")
        else:
            print("  [append] WARNING: existing sweep differs -- overwriting.")
    out = {"task": a.task, "mode": a.mode, "param": a.param, "param2": (a.param2 if a.mode == "2d" else None),
           "base": base, "channels": channels, "exog_npz": a.exog_npz, "lower_better": lower_better,
           "rows": rows}
    rj.write_text(json.dumps(out, indent=2))

    # operating point: esp_only -> lowest ESP; else best validation metric among ESP-valid
    feas = [r for r in rows if r["esp_valid"]]
    if a.esp_only:
        pick = min(rows, key=lambda r: r["esp"]) if rows else None
    else:
        pick = (min if lower_better else max)(feas, key=lambda r: r["metric_val"]) if feas else None

    fig_ok = False
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        figd = dcfg.PROCESSED_DIR / "figures"; figd.mkdir(parents=True, exist_ok=True)
        if a.mode == "1d":
            xs = [r[a.param] for r in rows]; esp = [r["esp"] for r in rows]
            if a.esp_only:
                fig, ax = plt.subplots(figsize=(7.5, 4.6))
                ax.plot(xs, esp, "s-", color="#4575b4", lw=2, label="ESP max-diff")
                ax.axhline(S.ESP_OK, ls="--", color="#d73027", label=f"ESP ok ({S.ESP_OK})")
                ax.axhline(S.ESP_CLEAN, ls=":", color="#1a9850", label=f"ESP clean ({S.ESP_CLEAN})")
                ax.fill_between(xs, S.ESP_OK, max(esp+[S.ESP_OK])*1.05, color="red", alpha=0.06)
                if pick: ax.axvline(pick[a.param], color="k", ls="-", alpha=0.4)
                ax.set_xlabel(a.param); ax.set_ylabel("ESP max-diff (lower=better)")
                ax.set_title(f"{a.task}: ESP vs {a.param}  (red zone = invalid; valid below {S.ESP_OK})")
                ax.legend(fontsize=8)
            else:
                mt = [r["metric_test"] for r in rows]
                fig, axL = plt.subplots(figsize=(7.5, 4.6)); axE = axL.twinx()
                axL.plot(xs, mt, "o-", color="#1a9850", lw=2, label=f"test {mname}")
                if a.task == "volatility":
                    axL.axhline(rows[0]["har"], ls="--", color="#d73027", label="HAR")
                    axL.axhline(B.li_target(rows[0]["har"]), ls=":", color="#888", label="Li target")
                axE.plot(xs, esp, "s--", color="#4575b4", alpha=0.7, label="ESP max-diff")
                axE.axhline(S.ESP_OK, ls=":", color="#4575b4", alpha=0.5)
                for r in rows:
                    if not r["esp_valid"]:
                        axL.axvspan(r[a.param]-0.02, r[a.param]+0.02, color="red", alpha=0.06)
                if pick:
                    axL.axvline(pick[a.param], color="k", ls="-", alpha=0.4)
                    axL.annotate(f"val-best\n{a.param}={pick[a.param]}", (pick[a.param], min(mt)),
                                 fontsize=8, ha="center")
                axL.set_xlabel(a.param); axL.set_ylabel(mname); axE.set_ylabel("ESP max-diff (lower=better)")
                axL.set_title(f"{a.task}: {mname} vs {a.param}  (ESP overlaid; red band = ESP invalid)")
                h1, l1 = axL.get_legend_handles_labels(); h2, l2 = axE.get_legend_handles_labels()
                axL.legend(h1+h2, l1+l2, fontsize=8, loc="best")
            fig.tight_layout(); fig.savefig(figd / f"fig15_sweep_{a.task}_{a.param}.png", dpi=130)
        else:
            u1 = sorted(set(r[a.param] for r in rows)); u2 = sorted(set(r[a.param2] for r in rows))
            Z = np.full((len(u2), len(u1)), np.nan)
            for r in rows:
                if r["esp_valid"]: Z[u2.index(r[a.param2]), u1.index(r[a.param])] = r["metric_test"]
            fig, ax = plt.subplots(figsize=(7.5, 5))
            cmap = "viridis_r" if lower_better else "viridis"
            im = ax.imshow(Z, origin="lower", aspect="auto", cmap=cmap,
                           extent=[min(u1), max(u1), min(u2), max(u2)])
            ax.set_xticks(u1); ax.set_yticks(u2); ax.set_xlabel(a.param); ax.set_ylabel(a.param2)
            ax.set_title(f"{a.task}: {mname} over {a.param} x {a.param2}\n(white = ESP invalid; "
                         f"{'dark' if lower_better else 'bright'}=better)")
            fig.colorbar(im, ax=ax, label=mname)
            if pick: ax.plot(pick[a.param], pick[a.param2], "r*", ms=16, label="val-best"); ax.legend(fontsize=8)
            fig.tight_layout(); fig.savefig(figd / f"fig15_sweep_{a.task}_{a.param}{tag2}.png", dpi=130)
        plt.close(fig); fig_ok = True
    except Exception as e:
        print(f"   [figure skipped: {e}]")

    # table + verdict
    if a.mode == "1d":
        hdr = f"  {a.param:>6} {'test':>9} {'val':>9} {'ESP':>7} {'valid':>6} {'N':>3} {'sec':>6}\n  " + "-"*48 + "\n"
        body = "".join(f"  {r[a.param]:>6} {r['metric_test']:>+9.4f} {r['metric_val']:>+9.4f} "
                       f"{r['esp']:>7.3f} {'yes' if r['esp_valid'] else 'NO':>6} {r['N']:>3} {r['seconds']:>6}\n"
                       for r in rows)
    else:
        hdr = f"  {a.param:>6} {a.param2:>6} {'test':>9} {'ESP':>7} {'valid':>6} {'N':>3}\n  " + "-"*44 + "\n"
        body = "".join(f"  {r[a.param]:>6} {r[a.param2]:>6} {r['metric_test']:>+9.4f} "
                       f"{r['esp']:>7.3f} {'yes' if r['esp_valid'] else 'NO':>6} {r['N']:>3}\n" for r in rows)
    tbl = hdr + body
    espv = np.array([r["esp"] for r in rows]); xv1 = np.array([r[a.param] for r in rows], float)
    esp_trend = ""
    if a.mode == "1d" and len(rows) > 1:
        sl = float(np.polyfit(xv1, espv, 1)[0])
        esp_trend = f" ESP {'worsens' if sl > 0 else 'improves'} as {a.param} rises (slope {sl:+.3f})."
    nval = sum(r["esp_valid"] for r in rows)
    if a.esp_only:
        best = min(rows, key=lambda r: r["esp"])
        bp = f"{a.param}={best[a.param]}" + (f", {a.param2}={best[a.param2]}" if a.mode == "2d" else "")
        verdict = (f"ESP map: {nval}/{len(rows)} valid (<{S.ESP_OK}); lowest ESP {best['esp']:.3f} at {bp} "
                   f"(N={best['N']}, input ratio {best['L']/best['N']:.2f}).{esp_trend}")
        if nval == 0:
            verdict += (" To reach validity: LOWER g and/or FEWER memory qubits (lower M / lower N) "
                        "-- in this engine more memory and higher g both worsen ESP.")
    elif pick:
        pk = f"{a.param}={pick[a.param]}" + (f", {a.param2}={pick[a.param2]}" if a.mode == "2d" else "")
        verdict = (f"Validation-selected operating point: {pk} "
                   f"(test {mname} {pick['metric_test']:+.4f}, ESP {pick['esp']:.3f} valid).")
    else:
        best = min(rows, key=lambda r: r["esp"])
        verdict = (f"NO ESP-valid point. Lowest ESP {best['esp']:.3f} at {a.param}={best[a.param]} "
                   f"(N={best['N']}, input ratio {best['L']/best['N']:.2f}; threshold {S.ESP_OK}).{esp_trend} "
                   "Fix: LOWER g and/or FEWER memory qubits (lower M / lower N). In this engine "
                   "more memory and higher g both worsen ESP; volatility is flat in memory so low M is cheap.")

    headline = f"{a.task} sweep of {a.param}" + (f" x {a.param2}" if a.mode == "2d" else "") + f": {verdict}"
    S.write_xai(
        script_file=str(Path(__file__)), title=f"Parameter sweep ({a.task}): {a.param}"
        + (f" x {a.param2}" if a.mode == "2d" else ""),
        headline=headline,
        practical_use="Maps how performance depends on a reservoir control knob, with ESP overlaid so "
                      "the FEASIBLE optimum is visible -- the design/tuning evidence behind the chosen "
                      "operating point.",
        quantum_advantage={"claim": "The operating point is chosen on physics+validation, not the test set.",
                           "evidence": headline,
                           "verdict": verdict},
        purpose=f"Sweep {a.param}" + (f" and {a.param2}" if a.mode == "2d" else "") +
                f" for the {a.task} task; plot the test metric with ESP overlaid; select the operating "
                "point by validation among ESP-valid points.",
        inputs={"task": a.task, "mode": a.mode, "swept": a.param + (f" x {a.param2}" if a.mode == "2d" else ""),
                "fixed base": str(base), "channels": ",".join(channels) or "(none)",
                "metric": mname + (" (lower better)" if lower_better else " (higher better)")},
        method=["At each parameter value: build the reservoir, measure ESP (zero vs max-mixed drive), "
                "evaluate the task metric on a validation split and on the frozen test.",
                "Select the operating point by VALIDATION among ESP-valid points (never by test).",
                "1-D: metric-vs-param with ESP on a second axis and ESP-invalid region shaded. "
                "2-D: heatmap with ESP-invalid cells masked."],
        outputs={str(rj): "per-point metrics + ESP", str(figd / f'fig15_sweep_{a.task}_{a.param}{tag2}.png'):
                 "the sweep figure", "13_param_sweep_xai.txt": "this file"},
        results_table=tbl,
        interpretation=[headline,
            "ESP overlay is essential: a parameter value with a great test metric but invalid ESP is "
            "not a usable operating point (no reproducible fading memory).",
            "Selecting by validation avoids tuning the hyperparameter to the test set (no p-hacking).",
            "g is task-specific: volatility favors ~1.5, MNIST at high N favors ~2.0 -- expect different "
            "optima per task."],
        glossary=["ESP max-diff = max state divergence between zero and max-mixed initialisation after "
                  f"washout (<{S.ESP_CLEAN} clean, <{S.ESP_OK} ok); metric_val selects, metric_test reports."],
        caveats=["Density-matrix cost grows with N; MNIST sweeps use modest image counts. Single "
                 "subsample/split. 2-D grids are O(n*m) runs -- use --append to build up."])
    print(f"\n[sweep] {verdict}")
    print(f"[sweep] saved {rj.name} + 13_param_sweep_xai.txt" + (" + fig15" if fig_ok else " (FIG NOT SAVED)"))


if __name__ == "__main__":
    main()
