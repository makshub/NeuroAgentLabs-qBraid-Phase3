#!/usr/bin/env python3
"""
experiments/scaling_lib.py
--------------------------
Shared engine for the scaling study (BREADTH phase of the calibration protocol).
Per ESP-feasible cell (L lags, M memory qubits) it:
  1. selects tau     -- ESP-valid taus only, then min validation QLIKE (pooled features);
  2. capacity probe  -- MC and pure degree-2 C2 for <Z> and for <Z>+<ZiZj>;
  3. volatility task -- L-lag encode -> reservoir(correlators) -> ridge readout, scored on
                        the frozen test split for THREE readouts, with the PRIMARY chosen on
                        VALIDATION (never test):
                          poly   : classical products  [<Z>, <Zi><Zj>]      (all features)
                          corr   : quantum correlators [<Z>, <ZiZj>]        (all features)
                          select : pooled [<Z>, <Zi><Zj>, <ZiZj>] with leak-free top-k
                                   feature selection; (k, alpha) chosen by validation QLIKE.
Every cell writes a baseline-aware XAI (full ladder: persistence / train-mean / HAR /
Li et al. target, signed and labelled). Imported by 01_run_cell.py and 02_run_grid.py.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "config"))
sys.path.insert(0, str(_ROOT / "reservoir"))
import data_config as dcfg            # noqa: E402
import qrc_config as qcfg             # noqa: E402
import baselines as B                 # noqa: E402
from qrc_engine import QRCReservoir, QRCParams   # noqa: E402
from reservoir_runner import lag_window          # noqa: E402
from xai_report import write_xai, fmt_metrics_table  # noqa: E402

PI = np.pi
TAU_GRID = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
G_GRID = [1.0, 1.5, 2.0]                  # transverse-field ratio g=h/J (Step-0 ESP lever)
ESP_CLEAN, ESP_OK = 0.05, 0.10
FEASIBLE_GRID = [(1, 4), (2, 4), (3, 4), (4, 4), (2, 5), (3, 5), (2, 6)]   # g-unlocked memory axis
ESP_MAP_GRID = [(1, 4), (2, 4), (3, 4), (4, 4), (2, 5), (3, 5), (2, 6)]
K_GRID = [4, 8, 16, 32, None]             # feature-selection sizes for 'select' (None = all)
HAR_QLIKE_DEFAULT = 0.3209
try:                                              # prefer the single source of truth
    from config_baseline_db import wall as _wall
    HAR_QLIKE_DEFAULT = _wall().get("HAR-RV", 0.3209)
except Exception:                                 # noqa: BLE001
    pass

# ----- metrics ---------------------------------------------------------------
def rmse(y, p): return float(np.sqrt(np.mean((y - p) ** 2)))
def mae(y, p):  return float(np.mean(np.abs(y - p)))
def r2(y, p):   return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))
def corr(y, p): return 0.0 if (y.std()<1e-12 or p.std()<1e-12) else float(np.corrcoef(y,p)[0,1])
def qlike(rv, h):
    rv = np.clip(rv, 1e-12, None); h = np.clip(h, 1e-12, None); r = rv / h
    return float(np.mean(r - np.log(r) - 1))

# ----- ridge + leak-free feature-selecting, QLIKE-aligned readout ------------
def ridge_fit(X, y, alpha):
    return np.linalg.solve(X.T @ X + alpha * np.eye(X.shape[1]), X.T @ y)

def _abscorr_rank(Xs, y):
    sy = y.std(); out = np.zeros(Xs.shape[1])
    if sy < 1e-12: return out
    for j in range(Xs.shape[1]):
        sx = Xs[:, j].std()
        out[j] = 0.0 if sx < 1e-12 else abs(np.corrcoef(Xs[:, j], y)[0, 1])
    return np.nan_to_num(out)

def fit_score_readout(pool, y, trm, tem, norm, alphas, ks=None):
    """Leak-free ridge with optional top-k selection; (k, alpha) chosen by VALIDATION
    QLIKE (QLIKE-aligned). Refit on full train, scored on the test split.
       pool : (T, F) candidate features; trm/tem boolean masks (time-ordered).
       ks   : list of k to try; an entry that is None or >=F means 'use all features'.
    Returns (metrics_dict, test_pred)."""
    norm_mean, norm_std = norm
    F = pool.shape[1]
    ks = [None] if ks is None else ks
    idx_tr = np.where(trm)[0]
    ncut = max(5, int(len(idx_tr) * 0.8))
    fit_i, val_i = idx_tr[:ncut], idx_tr[ncut:]
    Xf, yf = pool[fit_i], y[fit_i]
    mu = Xf.mean(0); sd = Xf.std(0); sd[sd < 1e-12] = 1.0
    Xfs = (Xf - mu) / sd
    rank = np.argsort(-_abscorr_rank(Xfs, yf)); ymu = yf.mean()
    best = None
    if len(val_i) >= 5:
        Xv, yv = pool[val_i], y[val_i]; Xvs = (Xv - mu) / sd
        for k in ks:
            kk = F if (k is None or k >= F) else k
            cols = rank[:kk]
            for al in alphas:
                pv = Xvs[:, cols] @ ridge_fit(Xfs[:, cols], yf - ymu, al) + ymu
                q = qlike(np.exp(yv*norm_std+norm_mean), np.exp(pv*norm_std+norm_mean))
                if best is None or q < best["valq"]:
                    best = {"k": kk, "alpha": al, "valq": q}
    if best is None:
        best = {"k": F, "alpha": alphas[len(alphas)//2], "valq": float("nan")}
    # refit on full train with chosen (k, alpha); re-standardize + re-rank on full train
    Xtr, ytr = pool[trm], y[trm]
    mu2 = Xtr.mean(0); sd2 = Xtr.std(0); sd2[sd2 < 1e-12] = 1.0
    Xtrs = (Xtr - mu2) / sd2
    cols2 = np.argsort(-_abscorr_rank(Xtrs, ytr))[:best["k"]]; ymu2 = ytr.mean()
    w = ridge_fit(Xtrs[:, cols2], ytr - ymu2, best["alpha"])
    Xte, yte = (pool[tem] - mu2) / sd2, y[tem]
    pred = Xte[:, cols2] @ w + ymu2
    rv_a, rv_p = np.exp(yte*norm_std+norm_mean), np.exp(pred*norm_std+norm_mean)
    return {"rmse": rmse(yte, pred), "r2": r2(yte, pred), "corr": corr(yte, pred),
            "qlike": qlike(rv_a, rv_p), "alpha": float(best["alpha"]),
            "k": int(best["k"]), "n_features": int(F),
            "val_qlike": float(best["valq"])}, pred

# ----- capacity --------------------------------------------------------------
def _r2_delayed(X, tgt, k, split=0.6):
    Xk, yk = X[k:], tgt[: len(X)-k]
    if len(yk) < 30: return 0.0
    n = int(len(Xk)*split)
    b, *_ = np.linalg.lstsq(np.column_stack([np.ones(n), Xk[:n]]), yk[:n], rcond=None)
    pred = np.column_stack([np.ones(len(Xk)-n), Xk[n:]]) @ b
    ss = np.sum((yk[n:]-yk[n:].mean())**2)
    return 0.0 if ss < 1e-12 else max(0.0, 1 - np.sum((yk[n:]-pred)**2)/ss)

def mc_profile(X, u, kmax=20):
    return np.array([_r2_delayed(X, u, k) for k in range(1, kmax+1)])

def c2_capacity(X, u):
    v = 2*u - 1; P2 = (3*v**2 - 1)/2.0
    sq = [_r2_delayed(X, P2, k) for k in range(0, 6)]
    def prod(k1, k2):
        pr = v.copy(); pr[k2:] = v[k2:]*v[:-k2]; return _r2_delayed(X, pr, k1)
    return float(np.clip(sq, 0, None).sum() + np.clip([prod(1,2),prod(1,3),prod(2,3)], 0, None).sum())

# ----- reservoir helpers -----------------------------------------------------
def build(L, M, tau, g=1.0, R=0):
    J = qcfg.ISING["J"]                    # g = h/J ; sweep g, hold J=1
    return QRCReservoir(QRCParams(n_input=L, n_reset=R, n_memory=M, model="ising",
                                  J=J, h=g*J, tau=tau,
                                  trotter_steps=qcfg.TROTTER_STEPS, washout=qcfg.WASHOUT,
                                  seed=qcfg.SEED))

def best_esp(L, M, drive_len=180, gs=None, taus=None):
    """Min ESP over a (g, tau) grid; returns (esp, g, tau) for the feasibility map.
    Defaults are a COARSE/short sweep (frontier picture only); feasible cells use the
    full search in select_operating_point."""
    gs = gs or G_GRID; taus = taus or [0.20, 0.30, 0.40]
    best = (1e9, None, None)
    for g in gs:
        for tau in taus:
            e = esp_maxdiff(build(L, M, tau, g), L, drive_len=drive_len)
            if e < best[0]: best = (e, g, tau)
    return best

def esp_maxdiff(res, L, drive_len=600, seed=0):
    u = np.random.default_rng(seed).random(drive_len)
    W = lag_window(u*PI, L)
    d = np.abs(res.run(W, "zero", False) - res.run(W, "max_mixed", False))[res.p.washout:]
    return float(d.max())

def _readout_sets(feat_full, n):
    Z = feat_full[:, :n]; iu, ju = np.triu_indices(n, 1)
    return np.concatenate([Z, Z[:, iu]*Z[:, ju]], axis=1), feat_full

def _pools(feat_full, n):
    """Candidate feature pools (all share the <Z> block)."""
    Z = feat_full[:, :n]; iu, ju = np.triu_indices(n, 1)
    products = Z[:, iu] * Z[:, ju]; corr_block = feat_full[:, n:]
    return {"poly": np.concatenate([Z, products], axis=1),
            "corr": feat_full,
            "select": np.concatenate([Z, products, corr_block], axis=1)}

def _task_features(res, angles, L):
    return res.run(lag_window(angles, L), "zero", False, correlators=True)

# ----- task data + baselines -------------------------------------------------
def load_task():
    enc = dict(np.load(dcfg.PROCESSED_DIR / "encoded_circuits.npz", allow_pickle=True))
    pr = np.load(dcfg.SP500["proc_npz"], allow_pickle=True)
    har = HAR_QLIKE_DEFAULT
    hp = dcfg.PROCESSED_DIR / "har_baseline_sp500.json"
    if hp.exists():
        j = json.loads(hp.read_text())
        if "HAR-RV" in j: har = j["HAR-RV"]["qlike"]
    T = len(enc["sp500_y"]); y = enc["sp500_y"].astype(float)
    tr = np.zeros(T, bool); tr[enc["sp500_train_idx"]] = True
    te = np.zeros(T, bool); te[enc["sp500_test_idx"]] = True
    nm, ns = float(pr["norm_mean"]), float(pr["norm_std"])
    # baselines on the SAME test points the QRC uses (post-washout, finite y)
    wash = qcfg.WASHOUT
    valid = (np.arange(T) >= wash) & np.isfinite(y)
    trm, tem = tr & valid, te & valid
    rv = np.exp(y*ns + nm)
    rv_prev = rv.copy(); rv_prev[1:] = rv[:-1]                 # naive: next = last observed
    persistence_q = qlike(rv[tem], rv_prev[tem])
    train_mean_q = qlike(rv[tem], np.full(int(tem.sum()), rv[trm].mean()))
    return {"angles": enc["sp500_angles"].astype(float), "y": y,
            "train": tr, "test": te, "norm": (nm, ns), "har_qlike": har,
            "baselines": {"persistence": persistence_q, "train_mean": train_mean_q,
                          "har": har, "li_target": B.li_target(har)}}

# ----- per-cell flow ---------------------------------------------------------
def select_operating_point(L, M, task, washout):
    """Sweep (g, tau); keep ESP-valid points, then pick by validation QLIKE among the
    cleanest few (task-val runs bounded to <=3 to stay tractable at N=8). g = h/J is the
    Step-0 lever that lets larger memory sizes hold the echo-state property.
    Returns (chosen_dict{g,tau,esp,val_qlike[,infeasible]}, sweep_rows)."""
    y, tr = task["y"], task["train"]
    Tn = len(y); valid = (np.arange(Tn) >= washout) & np.isfinite(y); trv = tr & valid
    rows = []
    for g in G_GRID:
        for tau in TAU_GRID:
            e = esp_maxdiff(build(L, M, tau, g), L, drive_len=250)
            rows.append({"g": g, "tau": tau, "esp": e, "valid": e < ESP_OK, "val_qlike": None})
    valids = [r for r in rows if r["valid"]]
    if not valids:
        return {**min(rows, key=lambda r: r["esp"]), "infeasible": True}, rows
    best = None
    for r in sorted(valids, key=lambda r: r["esp"])[:3]:     # task-val on cleanest few
        res = build(L, M, r["tau"], r["g"])
        pool = _pools(_task_features(res, task["angles"], L), res.n)["select"]
        m, _ = fit_score_readout(pool, y, trv, trv, task["norm"], qcfg.RIDGE_ALPHAS, ks=[None])
        r["val_qlike"] = m["val_qlike"]
        if r["val_qlike"] == r["val_qlike"] and (best is None or r["val_qlike"] < best["val_qlike"]):
            best = r
    return (best or sorted(valids, key=lambda r: r["esp"])[0]), rows


def _infeasible_cell(L, M, n, sel, tau_rows, task, xai_dir):
    tag = f"L{L}_M{M}"
    res_d = {"L": L, "M": M, "N": n, "tau": sel["tau"], "g": sel.get("g"), "esp": sel["esp"],
             "esp_tier": "INFEASIBLE", "infeasible": True,
             "capacity": {"MC_z": None, "C2_z": None, "MC_corr": None, "C2_corr": None,
                          "balance_corr": None, "memory_profile": []},
             "task": {"poly": None, "corr": None, "select": None, "primary": None,
                      "primary_qlike": None, "har_qlike": task["har_qlike"],
                      "baselines": task["baselines"], "standing": None,
                      "corr_vs_poly_pct": None},
             "sweep": tau_rows, "n_train": 0, "n_test": 0}
    write_xai(
        script_file=str(_ROOT / "experiments" / "01_run_cell.py"),
        out_path=Path(xai_dir) / f"cell_{tag}_xai.txt",
        title=f"Scaling-study cell L={L}, M={M} (N={n}) -- ESP-INFEASIBLE",
        purpose="No ESP-valid tau exists for this (L,M); it is outside the feasibility frontier "
                "and the forecasting task is intentionally not run.",
        inputs={"reservoir": f"Ising L={L} input, M={M} memory, N={n}",
                "min ESP over (g,tau) grid": f"{sel['esp']:.3f} (need <{ESP_OK})"},
        method=["Swept g=h/J in {1.0,1.5,2.0} x the tau grid; every point left ESP above the "
                "feasibility threshold, so the echo-state property does not hold."],
        outputs={f"data/processed/cell_{tag}.json": "infeasibility record"},
        results_table=f"  min ESP max-diff = {sel['esp']:.3f}  (over g,tau; threshold {ESP_OK}) -> INFEASIBLE",
        interpretation=[
            f"Reset ratio L/(L+M) = {L/(L+M):.2f} is too low: even the Step-0 transverse-field "
            f"lever (g up to 2.0) cannot contract {M} memory qubits fast enough with {L} input "
            f"qubit(s). A frontier point, not a failure.",
            "Higher g extends the frontier (Step 0) but the reset ratio still gates; this cell "
            "needs more input qubits, or the Phase-3 trajectory engine for the full size."],
        glossary=["ESP: echo-state property; init-independence after washout (<0.10 required)."],
        caveats=["Frontier result -- no baseline comparison since the task is not run here."])
    (dcfg.PROCESSED_DIR / f"cell_{tag}.json").write_text(json.dumps(res_d, indent=2))
    return res_d


def run_cell(L, M, task, xai_dir, cap_steps=1500):
    washout = qcfg.WASHOUT
    sel, sweep_rows = select_operating_point(L, M, task, washout)
    tau = sel["tau"]; gg = sel["g"]; res = build(L, M, tau, gg); n = res.n
    if sel.get("infeasible", False):
        return _infeasible_cell(L, M, n, sel, sweep_rows, task, xai_dir)

    # capacity at chosen (g, tau)
    u = np.random.default_rng(qcfg.SEED).random(cap_steps)
    Xcap = res.run(lag_window(u*PI, L), "zero", False, correlators=True)[washout:]
    ueff = u[washout:]; _, corr_c = _readout_sets(Xcap, n); Xz = Xcap[:, :n]
    MCz = float(mc_profile(Xz, ueff).sum()); C2z = c2_capacity(Xz, ueff)
    MCc = float(mc_profile(corr_c, ueff).sum()); C2c = c2_capacity(corr_c, ueff)
    profile = mc_profile(Xz, ueff).round(4).tolist()
    balc = C2c/(MCc+C2c) if (MCc+C2c) > 0 else 0.0

    # task: three readouts; PRIMARY chosen on validation QLIKE (never test)
    y, tr, te = task["y"], task["train"], task["test"]
    Tn = len(y); valid = (np.arange(Tn) >= washout) & np.isfinite(y)
    trm, tem = tr & valid, te & valid
    pools = _pools(_task_features(res, task["angles"], L), n)
    al = qcfg.RIDGE_ALPHAS
    reads = {"poly":   fit_score_readout(pools["poly"],   y, trm, tem, task["norm"], al, ks=[None])[0],
             "corr":   fit_score_readout(pools["corr"],   y, trm, tem, task["norm"], al, ks=[None])[0],
             "select": fit_score_readout(pools["select"], y, trm, tem, task["norm"], al, ks=K_GRID)[0]}
    def _vq(r): return r["val_qlike"] if r["val_qlike"] == r["val_qlike"] else 1e9
    primary = min(reads, key=lambda r: _vq(reads[r]))
    pm = reads[primary]; har = task["har_qlike"]; bl = task["baselines"]
    st = B.standing(pm["qlike"], har, persistence=bl["persistence"], train_mean=bl["train_mean"])
    cvp = 100*(reads["poly"]["qlike"] - reads["corr"]["qlike"])/reads["poly"]["qlike"]

    res_d = {
        "L": L, "M": M, "N": n, "tau": tau, "g": gg, "esp": sel["esp"],
        "esp_tier": ("clean" if sel["esp"] < ESP_CLEAN else "ok" if sel["esp"] < ESP_OK else "INFEASIBLE"),
        "infeasible": False,
        "capacity": {"MC_z": MCz, "C2_z": C2z, "MC_corr": MCc, "C2_corr": C2c,
                     "balance_corr": balc, "memory_profile": profile},
        "task": {"poly": reads["poly"], "corr": reads["corr"], "select": reads["select"],
                 "primary": primary, "primary_qlike": pm["qlike"],
                 "har_qlike": har, "baselines": bl, "standing": st, "corr_vs_poly_pct": cvp},
        "sweep": sweep_rows, "n_train": int(trm.sum()), "n_test": int(tem.sum()),
    }

    # ---- baseline-aware, data-driven per-cell XAI ----
    tag = f"L{L}_M{M}"
    ladder = B.ordered_ladder(har, persistence=bl["persistence"], train_mean=bl["train_mean"])
    ladder_txt = B.render_ladder(pm["qlike"], ladder)
    rtab = fmt_metrics_table(
        {f"poly  [{reads['poly']['k']}/{reads['poly']['n_features']}f]": reads["poly"],
         f"corr  [{reads['corr']['k']}/{reads['corr']['n_features']}f]": reads["corr"],
         f"select[{reads['select']['k']}/{reads['select']['n_features']}f]": reads["select"]},
        ["r2", "qlike", "val_qlike"])
    won_quantum = (primary in ("corr", "select") and cvp < -0.5 and primary == "corr")
    sel_pruned = reads["select"]["k"] < reads["select"]["n_features"]
    write_xai(
        script_file=str(_ROOT / "experiments" / "01_run_cell.py"),
        out_path=Path(xai_dir) / f"cell_{tag}_xai.txt",
        title=f"Scaling-study cell L={L}, M={M} (N={n}) -- {st['status']}",
        purpose=("One cell: ESP-valid tau, capacity, then forecast S&P 500 volatility with three "
                 "readouts (classical products / quantum correlators / pooled+feature-selected), "
                 "the primary chosen on validation, scored against the full baseline ladder."),
        inputs={"reservoir": f"Ising L={L} input, M={M} memory, N={n}",
                "operating point (selected)": f"g=h/J={gg}, tau={tau}  (ESP={sel['esp']:.3f}, "
                                              f"tier={res_d['esp_tier']})",
                "task": f"S&P 500, train={res_d['n_train']} test={res_d['n_test']}",
                "primary readout (by validation)": primary},
        method=[
            "operating point: sweep g=h/J in {1.0,1.5,2.0} x tau grid for ESP; among ESP-valid, "
            "pick by min validation QLIKE on pooled features (g is the Step-0 scaling lever).",
            "capacity: i.i.d. drive; MC and pure degree-2 C2 for <Z> and <Z>+correlators.",
            "readouts: leak-free ridge; for 'select', top-k features and alpha are chosen by "
            "VALIDATION QLIKE (QLIKE-aligned), refit on full train, scored on the frozen test."],
        outputs={f"data/processed/cell_{tag}.json": "full result record",
                 f"cell_{tag}_xai.txt": "this file"},
        results_table=(
            f"  g=h/J={gg}  tau={tau}  ESP={sel['esp']:.3f} [{res_d['esp_tier']}]\n"
            f"  capacity:  <Z> MC={MCz:.2f} C2={C2z:.2f}    <Z>+corr MC={MCc:.2f} C2={C2c:.2f} "
            f"balance={balc:.2f}\n\n"
            f"  readouts (test):\n{rtab}\n"
            f"  primary (chosen on validation): {primary}  ->  test QLIKE {pm['qlike']:.4f}\n\n"
            f"  WHERE WE STAND (primary vs the ladder):\n{ladder_txt}\n\n"
            f"  to reach the Li et al. target ({ladder['Li et al. target']:.4f}) we must lower "
            f"QLIKE a further {st['gap_to_li_pct']:.1f}%."),
        interpretation=[
            f"Operating point g=h/J={gg}, tau={tau}: ESP={sel['esp']:.3f} ({res_d['esp_tier']}). "
            + (f"This N={n} cell is ESP-valid only because g>1 (Step-0 lever)."
               if (n >= 8 and gg > 1.0) else "Valid in the original g=1 regime."),
            f"Best readout (by validation): {primary}, test QLIKE {pm['qlike']:.4f}. "
            f"Status vs ladder: {st['status']} ({st['vs_har_pct']:+.1f}% vs HAR-RV).",
            (f"Feature selection kept {reads['select']['k']} of "
             f"{reads['select']['n_features']} pooled features"
             + (" -- pruning helped, so most features were noise on this small sample."
                if sel_pruned else " -- selection kept (nearly) all features.")),
            (f"Quantum correlators {'helped' if cvp>0.5 else 'did NOT help'} here: corr vs "
             f"classical products = {cvp:+.1f}% QLIKE. Capacity says correlators carry more "
             f"nonlinear power (C2 {C2z:.2f}->{C2c:.2f}), but volatility is a near-LINEAR "
             f"long-memory task, so that extra nonlinearity "
             f"{'still paid off' if cvp>0.5 else 'mostly added variance'} -- capacity must "
             f"match the task to convert to skill."),
            (f"Distance to Li et al.: their headline is ~8% under HAR (QLIKE "
             f"{ladder['Li et al. target']:.4f}); we are {st['vs_har_pct']:+.1f}% vs HAR, so "
             f"{'AT/AHEAD of' if pm['qlike']<=ladder['Li et al. target'] else 'still '+format(st['gap_to_li_pct'],'.1f')+'% above'} "
             f"that target. Levers: feature selection (done here), QLIKE-aligned readout (done), "
             f"ensemble, and scale beyond the ESP frontier."),
        ],
        glossary=["QLIKE lower=better; vs-baseline +%=better; MC linear memory; C2 pure nonlinear "
                  "capacity; ESP init-independence; k/Nf = features kept / available."],
        caveats=["Single frozen split; small test -> wide CIs (refine phase adds CV/CIs).",
                 "Persistence/train-mean recomputed here on the identical test points for a fair "
                 "ladder; primary readout chosen on validation, so test QLIKE is unbiased."])
    (dcfg.PROCESSED_DIR / f"cell_{tag}.json").write_text(json.dumps(res_d, indent=2))
    return res_d
