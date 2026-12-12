#!/usr/bin/env python3
"""
experiments/weekly_qrc_daily_v4.py -- S3: the daily-stream QRC at WEEKLY cadence (first quantum weekly number).

Runs the LOCKED monthly daily-stream reservoir (d=2 Q=6 g=1.5 tau=0.3 L=22) at weekly cadence on the v4
weekly track, scored with the IDENTICAL readout + residual-boost + noise-null that produced 0.176 monthly
(qrc_bestprep_05_daily.score_daily_columns). The weekly QRC must beat the weekly wall: HAR-weekly 0.4540
(benchmark) and ESN-weekly 0.4553 (the classical-reservoir advantage bar). Weekly QLIKE has its OWN scale
(NOT comparable to monthly 0.176 / Li 0.2198).

REUSE (no hand-rolling): load_daily (v4 daily_ret -> flat + week_end), weekly_split_v4.canonical_split
(the shared 2570/927 weeks), BASE.standardize / RR.forward_select / CD.build_feats, daily_member's exact
encode+engine, and D5.score_daily_columns. The only weekly-specific code is weekly_state() -- a mirror of
BASE.build_split_target with the canonical split injected (v4 carries every column it needs).

MODES:
  --quick N   smoke: build/score the last N train + first N test weeks only -> a real (reduced-window)
              QLIKE in seconds, to verify the wiring beats persistence before any long run.
  (default)   SCOUT: single seed, all scored weeks (~2.8h sequential) -> the weekly QRC number.
  --seeds 8   CONFIRM: the 42-49 block, parallel OVER SEEDS (each seed independent; BLAS pinned), mean
              +/- 95% CI (~2.8h on 8 cores). Run only if the scout clears the bars. Checkpointed/resumable.

RUN:
  python experiments/weekly_qrc_daily_v4.py --quick 40
  python experiments/weekly_qrc_daily_v4.py
  python experiments/weekly_qrc_daily_v4.py --seeds 8 --workers 8
  python experiments/weekly_qrc_daily_v4.py --seeds 8 --workers 8 --resume

CHANGELOG
  1.1.4  (2026-07-07) checkpoint tag + wall model label now include coupling/trotter for non-default
         variants, so ring/chain/trotter1 ablations no longer overwrite the locked all-to-all result.
  1.1.3  (2026-06-26) Add --coupling {all,ring,nn,chain} + --trotter, threaded through build_features,
         the parallel worker payload, and both call-sites, so the daily-stream reservoir can be
         forecast-tested with the SPARSE, hardware-viable topologies the Rigetti frontier sweep
         identifies. Defaults (all, trotter=2) reproduce the locked result bit-for-bit. The engine
         already supports these via qudit_engine.coupling_pairs; this only exposes them.
  1.1.2  PERF: parallelise the per-week feature build across processes (--workers, default 8). Each
         week is independent and deterministic per-(seed,window) -- VERIFIED bit-for-bit (max|diff|=0
         across call order / fresh engine) -- so parallel == sequential exactly. Fixes the scout taking
         ~9h (it was BLAS-pinned AND single-core); now it uses all cores. Seeds run sequentially, each
         period-parallel, checkpointed per seed.
  1.1.1  initial S3 weekly daily-stream runner: weekly_state mirror + canonical split; reuse daily_member
         encode/engine + score_daily_columns; --quick smoke / scout / 8-seed confirm (checkpointed/
         resumable); upsert QRC_weekly into weekly_wall_v4.csv + log_run_summary.
"""
import os
# pin BLAS to 1 thread BEFORE numpy import: tiny (64x64) reservoir matrices gain nothing from BLAS
# threads, and 8 parallel seeds each spawning BLAS threads would oversubscribe the 8 cores.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "config"))

import qrc_config as qcfg                              # noqa: E402
import robust_readout as RR                            # noqa: E402  (forward_select)
import qr2_rolling as Q2                               # noqa: E402  (encode_angles)
import qrc_bestprep_01_matrix as BASE                  # noqa: E402  (load_prep/standardize/CD.build_feats)
import qrc_bestprep_05_daily as D5                     # noqa: E402  (load_daily/score_daily_columns)
from weekly_split_v4 import canonical_split, upsert_wall_row  # noqa: E402
import config_baseline_db as CB                        # noqa: E402  (checkpoints + central log)
try:
    from xai_report import write_xai
except Exception:                                      # noqa: BLE001
    write_xai = None

__version__ = "1.1.3"
N_INPUT = qcfg.N_INPUT
J = qcfg.ISING["J"]
ALPHAS = qcfg.RIDGE_ALPHAS
SEED_BLOCK = [42, 43, 44, 45, 46, 47, 48, 49]
CITE = "this work (weekly daily-stream QRC, S3)"


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}] {'  ' * indent}{msg}", flush=True)


def _fmt(s):
    return f"{s:.0f}s" if s < 90 else (f"{s/60:.1f}m" if s < 5400 else f"{s/3600:.1f}h")


def read_weekly_bars(csv_path):
    """HAR-weekly / ESN-weekly / persistence from the weekly wall (single source); fall back to known."""
    bars = {"HAR": 0.4540, "ESN": 0.4553, "persistence": 1.3699}
    try:
        with open(csv_path, newline="") as f:
            for r in csv.DictReader(f):
                if r["model"] == "HAR_weekly":   bars["HAR"] = float(r["qlike"])
                elif r["model"] == "ESN_weekly": bars["ESN"] = float(r["qlike"])
                elif r["model"] == "persistence": bars["persistence"] = float(r["qlike"])
    except Exception:                                  # noqa: BLE001
        pass
    return bars


def weekly_state(d, tr_w, te_w, washout):
    """Mirror of BASE.build_split_target with the CANONICAL weekly split injected. Same log(rv_per_day)
    target, same build_feats baseline matrix, same rv_var/n_days -- v4 carries every column."""
    T = len(d["dates"]); ar = np.arange(T)
    valid = (ar >= washout) & np.isfinite(d["log_rv_var"]) & np.isfinite(d["rv_per_day"])
    trm = np.zeros(T, bool); trm[np.asarray(tr_w, int)] = True; trm &= valid
    tem = np.zeros(T, bool); tem[np.asarray(te_w, int)] = True; tem &= valid
    y_raw = np.log(d["rv_per_day"])
    nm = float(np.nanmean(y_raw[trm])); ns = float(np.nanstd(y_raw[trm]) or 1.0)
    y_fit = (y_raw - nm) / ns
    feats, names = BASE.CD.build_feats(d["log_rv_var"], d["rvq"], d["rva"], d["ret"], d["absret"])
    return {"trm": trm, "tem": tem, "valid": valid, "y_fit": y_fit, "fit_norm": (nm, ns),
            "rv_true": np.asarray(d["rv_var"], float), "mult": np.asarray(d["n_days"], float),
            "scored": np.where(trm | tem)[0], "feats": feats, "names": names}


def build_features(flat_std, week_end, T, weeks, d, n_memory, g, tau, K, seed, L, progress=None,
                   coupling="all", trotter=2):
    """(T,F) week-end daily-stream features for the given `weeks`. Mirrors daily_member's encode+engine
    EXACTLY (same QuditParams, Q2.encode_angles, 1/pi scale, init=zero, correlator readout)."""
    from qudit_engine import QuditReservoir, QuditParams
    p = QuditParams(n_input=N_INPUT, n_memory=n_memory, d=d, J=J, h=g, tau=tau, trotter_steps=trotter,
                    washout=qcfg.WASHOUT, K=K, seed=int(seed), coupling=coupling,
                    coupling_disorder=False, coupling_seed=None)
    eng = QuditReservoir(p); scale = 1.0 / np.pi

    def window(t):
        me = int(week_end[t])
        a = Q2.encode_angles(flat_std[me - L:me]).reshape(L, 1)
        return np.repeat(a, N_INPUT, axis=1) * scale

    wl = [int(t) for t in weeks if week_end[t] >= L]
    F = eng.run(window(wl[0]), init="zero", apply_washout=False, correlators=True)[-1].shape[0]
    Fd = np.zeros((T, F)); t0 = time.time()
    for i, t in enumerate(wl):
        Fd[t] = eng.run(window(t), init="zero", apply_washout=False, correlators=True)[-1]
        if progress is not None and (i % max(1, len(wl) // 20) == 0 or i == len(wl) - 1):
            progress(i + 1, len(wl), time.time() - t0)
    return Fd, np.array(wl)


def _chunk_job(payload):
    """Worker: build features for a CHUNK of weeks (own engine, same seed). Deterministic per-week
    (verified bit-for-bit), so which worker builds which week does not affect the result. BLAS pinned
    to 1 thread by the env at the top, so N workers use N cores cleanly."""
    from qudit_engine import QuditReservoir, QuditParams
    pr = QuditParams(n_input=N_INPUT, n_memory=payload["n_memory"], d=payload["d"], J=J, h=payload["g"],
                     tau=payload["tau"], trotter_steps=payload.get("trotter", 2), washout=qcfg.WASHOUT,
                     K=payload["K"], seed=int(payload["seed"]), coupling=payload.get("coupling", "all"),
                     coupling_disorder=False, coupling_seed=None)
    eng = QuditReservoir(pr); scale = 1.0 / np.pi; L = payload["L"]; out = []
    for t, sl in payload["items"]:
        a = Q2.encode_angles(np.asarray(sl)).reshape(L, 1)
        w = np.repeat(a, N_INPUT, axis=1) * scale
        out.append((t, eng.run(w, init="zero", apply_washout=False, correlators=True)[-1]))
    return out


def build_features_parallel(flat_std, week_end, T, weeks, d, n_memory, g, tau, K, seed, L, workers, progress=None,
                            coupling="all", trotter=2):
    """Same (T,F) features as build_features, but the per-week builds are spread across `workers`
    processes. Each week is independent (init=zero) and deterministic per-(seed,window), so this is
    bit-for-bit identical to the sequential build -- just faster on multi-core."""
    wl = [int(t) for t in weeks if week_end[t] >= L]
    if workers <= 1 or len(wl) < 2 * workers:
        return build_features(flat_std, week_end, T, wl, d, n_memory, g, tau, K, seed, L, progress,
                              coupling=coupling, trotter=trotter)
    chunk_sz = max(16, len(wl) // (workers * 6))                      # ~6 chunks/worker for smooth ETA
    chunks = [wl[i:i + chunk_sz] for i in range(0, len(wl), chunk_sz)]
    payloads = [{"seed": seed, "d": d, "n_memory": n_memory, "g": g, "tau": tau, "K": K, "L": L,
                 "coupling": coupling, "trotter": trotter,
                 "items": [(t, flat_std[int(week_end[t]) - L:int(week_end[t])]) for t in ch]}
                for ch in chunks]
    Fd = None; done = 0; t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_chunk_job, pl): len(pl["items"]) for pl in payloads}
        for fut in as_completed(futs):
            res = fut.result()
            if Fd is None:
                Fd = np.zeros((T, res[0][1].shape[0]))
            for t, feat in res:
                Fd[t] = feat
            done += futs[fut]
            if progress is not None:
                progress(done, len(wl), time.time() - t0)
    return Fd, np.array(wl)


def prepare_state(a):
    """Cheap, deterministic state build shared by scout and each parallel worker (rebuilt per worker to
    avoid pickling big arrays). Returns everything score_daily_columns needs except Fd."""
    prep, msg = BASE.load_prep(a.npz, None)
    if prep is None:
        raise RuntimeError(msg)
    tr_w, te_w = canonical_split(a.npz, a.train_frac, washout=a.washout, target=a.target)
    st = weekly_state(prep, tr_w, te_w, a.washout)
    Z = BASE.standardize(st["feats"], st["trm"])
    sel, _ = RR.forward_select(Z, st["y_fit"], np.where(st["trm"])[0], ALPHAS, max_feats=8)
    flat, week_end, T, dmsg = D5.load_daily(a.npz)
    if flat is None:
        raise RuntimeError(dmsg)
    split_week = int(te_w[0]); train_cut = int(week_end[min(split_week, T - 1)])
    mu = float(flat[:train_cut].mean()); sd = float(flat[:train_cut].std()) or 1.0
    flat_std = (flat - mu) / sd
    return {"st": st, "Z": Z, "sel": sel, "flat_std": flat_std, "week_end": week_end, "T": T,
            "tr_w": tr_w, "te_w": te_w}


def score_one_seed(a, seed, state, weeks, progress=None):
    """Build Fd for `weeks` at this seed and score with the IDENTICAL monthly readout+boost+null."""
    Q = a.Q; n_memory = Q - N_INPUT
    Fd, months = build_features(state["flat_std"], state["week_end"], state["T"], weeks,
                                a.d, n_memory, a.g, a.tau, a.K, seed, a.L, progress=progress,
                                coupling=a.coupling, trotter=a.trotter)
    sc = D5.score_daily_columns(state["Z"], state["sel"], state["st"], ALPHAS, Fd, months, seed)
    return sc


def main():
    ap = argparse.ArgumentParser(description="Weekly daily-stream QRC (S3) on the v4 track.")
    ap.add_argument("--npz", default="data/processed/sp500_clean_v4.npz")
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--Q", type=int, default=6)
    ap.add_argument("--g", type=float, default=1.5)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--L", type=int, default=22)
    ap.add_argument("--K", type=int, default=4000)
    ap.add_argument("--train-frac", dest="train_frac", type=float, default=0.735)
    ap.add_argument("--washout", type=int, default=50)
    ap.add_argument("--target", default="rv_var")
    ap.add_argument("--seeds", type=int, default=1, help="1 = scout (single seed 42); 8 = confirm block 42-49")
    ap.add_argument("--workers", type=int, default=8, help="parallel processes for the per-week build")
    ap.add_argument("--coupling", default="all", choices=["all", "ring", "nn", "chain"],
                    help="reservoir interaction graph (all=locked; ring/nn = hardware-viable sparse variant)")
    ap.add_argument("--trotter", type=int, default=2, help="Trotter order (2=locked; 1=shallower for hardware)")
    ap.add_argument("--quick", type=int, default=0, help="smoke: last N train + first N test weeks only")
    ap.add_argument("--resume", action="store_true", help="skip seeds already checkpointed")
    ap.add_argument("--wall-csv", dest="wall_csv", default=str(HERE / "weekly_wall_v4.csv"))
    a = ap.parse_args()

    run_id = CB.new_run_id(); started = CB._utcnow(); t_start = time.time()
    mode = f"QUICK({a.quick})" if a.quick else ("SCOUT" if a.seeds == 1 else f"CONFIRM({a.seeds}seed)")
    log("=" * 90)
    log(f"WEEKLY DAILY-STREAM QRC (S3)  v{__version__}   mode={mode}   run={run_id}")
    log("=" * 90)
    log(f"cell d={a.d} Q={a.Q} (D={a.d**a.Q}) g={a.g} tau={a.tau} L={a.L} K={a.K}  (locked monthly winner)", 1)
    bars = read_weekly_bars(a.wall_csv)
    log(f"weekly bars to beat: HAR {bars['HAR']:.4f} (benchmark)  ESN {bars['ESN']:.4f} (advantage bar)  "
        f"persistence {bars['persistence']:.4f}", 1)
    log("XAI> runs the daily-stream reservoir at WEEKLY cadence, scored with the SAME readout+boost that "
        "gave 0.176 monthly -> the first quantum WEEKLY number. Weekly QLIKE has its own scale; the test "
        "is colDSB < HAR/ESN-weekly. Lower is better.", 1)

    state = prepare_state(a)
    n_scored = int(state["st"]["scored"].size)
    log(f"loaded {a.npz}; canonical split train={state['tr_w'].size}/test={state['te_w'].size}; "
        f"baseline features selected sel={list(np.asarray(state['sel']).tolist())}", 1)

    # ---- QUICK smoke: reduced window, fast wiring check ----
    if a.quick:
        tr = [int(t) for t in state["tr_w"] if state["week_end"][t] >= a.L][-a.quick:]
        te = [int(t) for t in state["te_w"] if state["week_end"][t] >= a.L][:a.quick]
        weeks = np.array(sorted(tr + te))
        log(f"QUICK: scoring {len(tr)} train + {len(te)} test weeks (reduced window; verifies wiring)...", 1)
        def prog(i, n, el):
            eta = "estimating..." if i < 3 else _fmt(el / i * (n - i))
            log(f"  [{i}/{n}] features built  elapsed {_fmt(el)}  eta {eta}", 2)
        sc = score_one_seed(a, 42, state, weeks, progress=prog)
        log("-" * 90)
        log(f"QUICK colDSB={sc['colDSB']:.4f}  colDS={sc['colDS']:.4f}  col1={sc['col1']:.4f}  "
            f"noiseNull={sc['colN']:.4f}  ({sc['n_train']}tr/{sc['n_test']}te)", 1)
        ok = sc["colDSB"] < bars["persistence"]
        log(f"WIRING CHECK: colDSB {'<' if ok else '>='} persistence {bars['persistence']:.4f} -> "
            f"{'OK, readout+boost wired correctly' if ok else 'SUSPECT -- investigate before the scout'}", 1)
        log("XAI> this is a REDUCED-window number (not the headline); it only confirms the pipeline runs "
            "and beats the sanity bar. Run the full scout next.", 1)
        log("=" * 90); log(f"DONE in {_fmt(time.time()-t_start)} (quick smoke)")
        return 0

    # ---- SCOUT (1 seed) or CONFIRM (seed block) ----
    seeds = SEED_BLOCK[:a.seeds] if a.seeds > 1 else [42]
    _variant = "" if (a.coupling == "all" and a.trotter == 2) else f"_{a.coupling}_t{a.trotter}"
    ckpt_tag = f"weekly_s3_d{a.d}Q{a.Q}L{a.L}_K{a.K}{_variant}"   # variant gets its own checkpoint; all/t2 keeps the locked name
    done = {}
    if a.resume:
        saved = CB.load_checkpoints(ckpt_tag)
        for s in seeds:
            if f"seed{s}" in saved:
                done[s] = saved[f"seed{s}"]
        if done:
            log(f"RESUME: {len(done)} seed(s) already done {sorted(done)}; running the rest.", 1)
    todo = [s for s in seeds if s not in done]
    log(f"scoring {n_scored} weeks x {len(todo)} seed(s) {todo}  (checkpoint tag {ckpt_tag})", 1)

    results = dict(done)
    for s_seed in todo:
        label = "SCOUT" if a.seeds == 1 else f"seed {s_seed}"
        log(f"{label}: building {n_scored} weekly features across {a.workers} worker(s) "
            f"(each week independent, deterministic, BLAS-pinned)...", 1)

        def prog(dn, n, el, _s=s_seed):
            thresh = max(64, n // 50)
            eta = "estimating..." if dn < thresh else _fmt(el / dn * (n - dn))
            log(f"  seed {_s}: [{dn}/{n}] features  elapsed {_fmt(el)}  eta {eta}", 2)

        Fd, months = build_features_parallel(state["flat_std"], state["week_end"], state["T"],
                                             state["st"]["scored"], a.d, a.Q - N_INPUT, a.g, a.tau,
                                             a.K, s_seed, a.L, workers=a.workers, progress=prog,
                                             coupling=a.coupling, trotter=a.trotter)
        sc = D5.score_daily_columns(state["Z"], state["sel"], state["st"], ALPHAS, Fd, months, s_seed)
        results[s_seed] = sc
        CB.save_checkpoint(ckpt_tag, f"seed{s_seed}", {k: sc[k] for k in
                           ("colDSB", "colDS", "col1", "colN", "boost_real", "n_train", "n_test", "F")})
        log(f"  seed {s_seed} colDSB={sc['colDSB']:.4f}  ({sc['n_train']}tr/{sc['n_test']}te)  "
            f"elapsed {_fmt(time.time()-t_start)}", 1)

    # ---- aggregate + verdict ----
    vals = np.array([results[s]["colDSB"] for s in seeds if s in results], float)
    n = vals.size
    mean = float(vals.mean()); std = float(vals.std(ddof=1)) if n > 1 else 0.0
    tcrit = {1: 0.0, 2: 12.71, 3: 4.303, 4: 3.182, 8: 2.365}.get(n, 2.365)
    ci = tcrit * std / np.sqrt(n) if n > 1 else 0.0
    any_sc = results[seeds[0]] if seeds[0] in results else next(iter(results.values()))
    vs = lambda b: f"{(mean-b)/b*100:+.1f}%"
    log("-" * 90)
    log(f"WEEKLY QRC (S3): colDSB {mean:.4f}" + (f" +/- {ci:.4f} (95% CI, n={n})" if n > 1 else f" (single seed)"), 1)
    log(f"  vs HAR-weekly {bars['HAR']:.4f}: {vs(bars['HAR'])}   vs ESN-weekly {bars['ESN']:.4f}: {vs(bars['ESN'])}   "
        f"vs persistence {bars['persistence']:.4f}: {vs(bars['persistence'])}", 1)
    beats_har = mean < bars["HAR"]; beats_esn = mean < bars["ESN"]
    verdict = ("BEATS BOTH HAR and ESN -- quantum advantage on weekly" if beats_har and beats_esn
               else ("beats HAR but not ESN" if beats_har else
                     ("beats ESN but not HAR" if beats_esn else "does NOT beat the bars yet")))
    log(f"  -> VERDICT: weekly QRC {verdict}"
        + ("" if a.seeds > 1 else "   (SCOUT single seed -- run --seeds 8 to confirm with a CI)"), 1)
    log("XAI> on weekly the classical reservoir (ESN) does NOT beat HAR, so beating BOTH here is a cleaner "
        "advantage than monthly. A negative scout is informative, not a dead end -- it sizes the next lever "
        "(S4 rich readout, which the 2570-week sample now makes fittable).", 1)

    # ---- log: upsert the weekly wall + central run summary ----
    run_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    _model = "QRC_weekly" if (a.coupling == "all" and a.trotter == 2) else f"QRC_weekly_{a.coupling}_t{a.trotter}"
    row = {"run_utc": run_utc, "track": "weekly_v4", "model": _model, "qlike": f"{mean:.6f}",
           "qlike_ci95": (f"{ci:.6f}" if n > 1 else ""), "n_seeds": str(n),
           "vs_persistence_pct": f"{(mean/bars['persistence']-1)*100:.2f}",
           "beats_persistence": ("yes" if mean < bars["persistence"] else "no"),
           "n_train": int(any_sc["n_train"]), "n_test": int(any_sc["n_test"]), "target": a.target, "citation": CITE}
    try:
        upsert_wall_row(a.wall_csv, row); log(f"upserted {_model} into {a.wall_csv}", 1)
    except Exception as e:                             # noqa: BLE001
        log(f"[wall upsert skipped] {type(e).__name__}: {e}", 1)
    CB.log_run_summary(run_id=run_id, start_time=started, end_time=CB._utcnow(),
                       duration_s=round(time.time() - t_start, 1), script=Path(__file__).stem,
                       device_id="local", d=a.d, Q=a.Q, g=a.g, tau=a.tau, L=a.L, K=a.K,
                       n_submitted=n_scored, n_returned=n, metric_name="colDSB_weekly",
                       metric_value=round(mean, 4), vs_har_pct=round((mean - bars["HAR"]) / bars["HAR"] * 100, 1),
                       status="ran", verdict=("BEATS_BOTH" if beats_har and beats_esn else "PARTIAL"),
                       notes=(f"weekly S3 {mode}: colDSB={mean:.4f}+/-{ci:.4f} n={n}; vs HAR {vs(bars['HAR'])}, "
                              f"ESN {vs(bars['ESN'])}, pers {vs(bars['persistence'])}; {any_sc['n_train']}tr/"
                              f"{any_sc['n_test']}te; d={a.d} Q={a.Q} L={a.L}"))

    if write_xai is not None:
        try:
            write_xai(__file__, "Weekly daily-stream QRC (S3, v4 track)",
                      "First quantum WEEKLY volatility forecast: daily-stream reservoir at weekly cadence.",
                      inputs=f"{a.npz} via load_daily (flat daily + week_end); canonical {state['tr_w'].size}/"
                             f"{state['te_w'].size}; cell d={a.d} Q={a.Q} g={a.g} tau={a.tau} L={a.L} K={a.K}; "
                             f"seeds {seeds}.",
                      method="weekly_state mirrors build_split_target (log(rv_per_day) target, build_feats "
                             "baseline) with the canonical split; daily_member encode/engine; "
                             "score_daily_columns readout+residual-boost+noise-null (identical to monthly).",
                      outputs="QRC_weekly row in weekly_wall_v4.csv + central logs_summary.csv.",
                      results_table=f"  QRC_weekly  colDSB {mean:.4f}" + (f" +/- {ci:.4f} (n={n})" if n > 1 else ""),
                      interpretation=f"Weekly QRC {mean:.4f} vs HAR {bars['HAR']:.4f} ({vs(bars['HAR'])}) / "
                                     f"ESN {bars['ESN']:.4f} ({vs(bars['ESN'])}). {verdict}. Weekly QLIKE has "
                                     "its own scale (not vs monthly/Li).",
                      caveats="colDSB is the boosted daily-stream column (noise-null guarded). Weekly bars come "
                              "from weekly_wall_v4.csv. Single-seed scout has no CI; 8-seed confirms.")
            log("wrote weekly_qrc_daily_v4_xai.txt", 1)
        except Exception as e:                         # noqa: BLE001
            log(f"[xai skipped] {type(e).__name__}: {e}", 1)
    log("=" * 90)
    log(f"DONE in {_fmt(time.time()-t_start)}  (mode {mode}; logged -> {CB.LOGS_SUMMARY_CSV.name})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
