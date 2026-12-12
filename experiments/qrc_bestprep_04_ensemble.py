#!/usr/bin/env python3
"""
experiments/qrc_bestprep_04_ensemble.py
=======================================
Step 4 = the SPATIAL-MULTIPLEXING ENSEMBLE -- Li et al.'s QR2 mechanism, the one feature-expansion
lever we have not tried. Build R independent reservoir members, each with its OWN random couplings
(engine coupling_disorder, seeded per member via SeedSequence.spawn), drive the SAME input through
all of them in parallel, and concatenate their measurements. Because the members are uncoupled and
differently wired, their feature sets are DECORRELATED -- genuinely new nonlinear views of the input,
not the correlated copies that made richer-observable / bigger-D attempts hug the floor.

Built on BASE (qrc_bestprep_01_matrix) and reusing step-3's residual boost + noise-null guard, on the
best prep (clean RV + trading-day-normalized target, classical floor 0.2373).

COLUMNS per (d, R) cell:
  Col1   classical-alone        the floor (must reproduce ~0.2373 -- harness check)
  ColE   ensemble-alone         R members concatenated -> linear readout
  ColEB  ensemble residual-BOOST ensemble trained on the classical model's residual (headline)
  ColN   noise-null             same-width random pool, boosted identically (overfit control)
  Verdict GENUINE only if ColEB < floor AND ColEB < ColN - margin AND ColE < persistence 0.375.

GRID (locked from the timing probe, all minutes-range at D=64): d in {2,4}, R in {3,5,8}, single-scale.
Multi-scale (--multiscale) doubles features/cost; run it on the winner. --8seed runs seeds 42-49 on
ColEB at one (d,R) cell. Per-run artifacts (result.json + results.csv) are written to a run_dir, and a
JSONL ledger makes the sweep resumable (--resume / --force).

RUN
  python experiments/qrc_bestprep_04_ensemble.py                       # d in {2,4}, R in {3,5,8}, scout
  python experiments/qrc_bestprep_04_ensemble.py --d 2 --R 5           # one cell
  python experiments/qrc_bestprep_04_ensemble.py --d 4 --R 8 --multiscale
  python experiments/qrc_bestprep_04_ensemble.py --d 2 --R 5 --8seed   # CI on the chosen cell
  python experiments/qrc_bestprep_04_ensemble.py --resume              # skip finished (d,R,seed) units

CHANGELOG
  1.1.1  initial: spatial-multiplexing ensemble (random per-member couplings) -> residual boost +
         noise-null on the best prep; d in {2,4} x R in {3,5,8}; reuses BASE + step-3 machinery;
         per-run result.json/results.csv + JSONL ledger (--resume/--force); experiments_log.csv rows.
"""
from __future__ import annotations

__version__ = "1.1.1"

import argparse
import csv as _csv
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "config"))
sys.path.insert(0, str(_HERE.parent / "reservoir"))
import qrc_config as qcfg                       # noqa: E402
import robust_readout as RR                     # noqa: E402
import rolling_probe as RPb                     # noqa: E402
import qrc_bestprep_01_matrix as BASE           # noqa: E402
import qrc_bestprep_03_boosted as B3            # noqa: E402  (boosted_rolling_var, RES_ALPHAS, NOISE_MARGIN)

HAR, ESN, FLOOR, LI = BASE.HAR_WALL, BASE.ESN_WALL, BASE.FLOOR, BASE.LI_TARGET
CELL = {"d64": {2: (3, 3), 4: (2, 1)}, "big": {2: (4, 3), 4: (3, 1)}}
R_GRID = (3, 5, 8)
RUNS_DIR = Path(__file__).resolve().parents[1] / "runs"


def _ts(): return time.strftime("%H:%M:%S")
def log(m="", i=0): print(f"[{_ts()}] {'  '*i}{m}", flush=True)
def xai(m, i=1): log(f"XAI> {m}", i)
def _vs(q, w): return round(100.0 * (q - w) / w, 1)


def member_seeds(master, R):
    """Independent per-member coupling seeds from the master seed (SeedSequence.spawn -- no offsets)."""
    return [int(s.generate_state(1)[0] % (2 ** 31)) for s in np.random.SeedSequence(master).spawn(R)]


def ensemble_features(ang, d, n_memory, g, tau, K, seed, scored, R, multiscale, observables):
    """R members, each with its own random couplings; concatenate their feature blocks."""
    blocks = []
    for cs in member_seeds(seed, R):
        blocks.append(BASE.reservoir_pool(ang, d, n_memory, g, tau, K, seed, scored, multiscale,
                                          observables, coupling_disorder=True, coupling_seed=cs))
    return np.hstack(blocks)


def ledger_done(ledger_path, key):
    if not ledger_path.exists():
        return False
    for line in ledger_path.read_text().splitlines():
        try:
            if json.loads(line).get("key") == key:
                return True
        except Exception:                                  # noqa: BLE001
            pass
    return False


def ledger_append(ledger_path, rec):
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


def write_run_dir(run_dir, payload, columns):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "result.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with open(run_dir / "results.csv", "w", newline="", encoding="utf-8") as fh:
        w = _csv.writer(fh); w.writerow(["column", "qlike", "vs_floor_pct", "vs_har_pct"])
        for name, q in columns:
            if q == q:  # not nan
                w.writerow([name, round(q, 4), round(100 * (q - FLOOR) / FLOOR, 1), _vs(q, HAR)])


def run_cell(d, R, inj_n, mem, Z, names, sel, st, alphas, g, tau, K, seed, multiscale, observables,
             cell_tag, logsink):
    """One (d, R) ensemble cell: Col1 / ColE / ColEB / ColN + verdict, logged + artifacts."""
    inj = list(sel[:inj_n]); n_in = len(inj); Q = n_in + mem; D = d ** Q
    scheme = "ens-qr2" if multiscale else "ens-qr1"
    obs = ",".join(observables)
    y_fit, fit_norm = st["y_fit"], st["fit_norm"]; rv_true, mult = st["rv_true"], st["mult"]
    valid, trm, tem, scored = st["valid"], st["trm"], st["tem"], st["scored"]
    log(f"d={d} R={R}: Q={Q} D={D} (inject={n_in}+mem={mem}) g={g} tau={tau}"
        f"{',%.3g' % (tau/2) if multiscale else ''} K={K} seed={seed} obs=[{obs}]", 1)

    def emit(col, q, secs, note):
        r = {"date": date.today().isoformat(), "phase": "bestprep04_ensemble", "engine": "qudit-ens",
             "d": d, "Q": Q, "g": g, "tau": tau, "K": K, "scheme": scheme, "seed": seed,
             "n_forecasts": int(tem.sum()), "window_or_full": "rolling", "val_qlike": "",
             "test_qlike": round(float(q), 4), "ci": "", "vs_har_pct": _vs(q, HAR),
             "vs_esn_pct": _vs(q, ESN), "corr": "", "k_selected": f"R={R}",
             "wall_time": (f"{secs:.0f}s" if secs else ""), "run_dir": cell_tag, "status": "done",
             "notes": f"{col}; D={D}; R={R}; obs=[{obs}]; {note}"}
        BASE.log_csv(**r)
        if logsink is not None:
            logsink.append(r)

    # Col1 floor
    q1, ac = BASE.readout(Z[:, sel], y_fit, valid, trm, tem, alphas, fit_norm, rv_true, mult)
    log(f"  Col1 classical-alone          = {q1:.4f}   (floor; expect ~{FLOOR})", 1)
    emit("Col1 classical-alone", q1, 0, "floor")

    # ensemble features
    ang = BASE.Q2.encode_angles(Z[:, inj])
    t0 = time.time(); Fe = ensemble_features(ang, d, mem, g, tau, K, seed, scored, R, multiscale, observables)
    s = time.time() - t0
    qE, _ = BASE.readout(Fe, y_fit, valid, trm, tem, alphas, fit_norm, rv_true, mult)
    log(f"  ColE ensemble-alone (R={R})    = {qE:.4f}   (F={Fe.shape[1]}, {s:.0f}s)", 1)
    emit("ColE ensemble-alone", qE, s, f"F={Fe.shape[1]}")

    # ColEB residual boost on ensemble features (alpha_r over the strong grid)
    init = np.where(trm)[0]
    Xc = Z[init][:, sel]; yt = y_fit[init]
    mc = Xc.mean(0); sc = Xc.std(0); sc[sc < 1e-12] = 1.0; ymu = yt.mean()
    wc = RR.ridge_fit((Xc - mc) / sc, yt - ymu, ac); resid0 = yt - (((Xc - mc) / sc) @ wc + ymu)
    aE = RPb.select_alpha(Fe[init], resid0, np.arange(len(init)), B3.RES_ALPHAS)
    qEB = B3.boosted_rolling_var(Z[:, sel], Fe, y_fit, valid, tem, ac, aE, fit_norm, rv_true, mult)
    # ColN noise-null (same total width)
    rngN = np.random.default_rng(777 + seed)
    noise = rngN.standard_normal(Fe.shape)
    aN = RPb.select_alpha(noise[init], resid0, np.arange(len(init)), B3.RES_ALPHAS)
    qN = B3.boosted_rolling_var(Z[:, sel], noise, y_fit, valid, tem, ac, aN, fit_norm, rv_true, mult)
    boost_real = qEB < qN - B3.NOISE_MARGIN
    log(f"  ColEB ensemble residual-BOOST  = {qEB:.4f}   (noise-null {qN:.4f}; "
        f"{'REAL: beats null' if boost_real else 'NOT real: within noise of null'})", 1)
    emit("ColEB ensemble-boost", qEB, 0, f"noise_null={qN:.4f}; real={boost_real}")
    emit("ColN noise-null", qN, 0, "same-width random pool boosted")

    best = min(q1, qE, qEB); res_real = qE < RR.PERSISTENCE_BAR
    genuine = (qEB < q1 - 1e-3) and boost_real and res_real
    tag = ("BEATS Li 0.2198" if best < LI else "beats floor" if best < q1 - 1e-3 else "ties floor")
    verdict = ("GENUINE -- ensemble beats the floor with signal (and its noise-null)" if genuine
               else "SPOOFED -- below floor but within noise of null / ensemble-alone weak"
               if qEB < q1 - 1e-3 else "NO_UTILITY -- still ties the classical floor")
    log(f"  -> d={d} R={R} BEST={best:.4f} ({tag}); ensemble-alone={qE:.4f} "
        f"({'real' if res_real else '>persistence'})", 1)
    log(f"  -> VERDICT: {verdict}", 1)

    payload = {"d": d, "R": R, "Q": Q, "D": D, "g": g, "tau": tau, "K": K, "seed": seed,
               "multiscale": multiscale, "observables": list(observables), "F": int(Fe.shape[1]),
               "col1": q1, "colE": qE, "colEB": qEB, "colN": qN, "boost_real": bool(boost_real),
               "best": best, "verdict": verdict, "floor": FLOOR, "har": HAR, "esn": ESN, "li": LI}
    write_run_dir(RUNS_DIR / cell_tag, payload,
                  [("Col1 floor", q1), ("ColE ensemble", qE), ("ColEB boost", qEB), ("ColN null", qN)])
    return payload


def main():
    ap = argparse.ArgumentParser(description="Spatial-multiplexing ensemble (Li QR2) on the best prep.")
    ap.add_argument("--clean-npz", dest="clean_npz", default="data/processed/sp500_clean_v2.npz")
    ap.add_argument("--daily-csv", dest="daily_csv", default=None)
    ap.add_argument("--d", type=int, choices=[2, 4], default=None)
    ap.add_argument("--R", type=int, default=None, help="ensemble size; default sweeps {3,5,8}")
    ap.add_argument("--cell", choices=["d64", "big"], default="d64")
    ap.add_argument("--observables", default="Sz")
    ap.add_argument("--g", type=float, default=1.5); ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--K", type=int, default=600); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--multiscale", action="store_true")
    ap.add_argument("--8seed", dest="eightseed", action="store_true")
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    observables = tuple(x.strip() for x in a.observables.split(",") if x.strip())
    multiscale = a.multiscale

    log("=" * 92); log(f"QRC SPATIAL-MULTIPLEXING ENSEMBLE (Li QR2)  v{__version__}  "
                        f"cell={a.cell} obs={observables} {'multiscale' if multiscale else 'single-scale'}")
    log("=" * 92)
    xai("R reservoirs with independent random couplings, same input, features concatenated -> "
        "DECORRELATED feature space (Nakajima 2019). Residual-boost + noise-null. Target: ColEB < "
        "0.2373 (beat floor) and < its noise-null (real signal), then 8-seed. This is Li's QR2 lever.", 0)

    d, msg = BASE.load_prep(a.clean_npz, a.daily_csv); log(f"  {msg}", 1)
    if d is None: return 1
    alphas = qcfg.RIDGE_ALPHAS
    st = BASE.build_split_target(d, alphas)
    log(f"  split from {st['split_src']}: train={int(st['trm'].sum())} test={int(st['tem'].sum())}", 1)
    Z = BASE.standardize(st["feats"], st["trm"]); names = st["names"]
    sel, _ = RR.forward_select(Z, st["y_fit"], np.where(st["trm"])[0], alphas, max_feats=8)
    log(f"  rich forward-selected: {[names[i] for i in sel]}", 1)
    log("-" * 92)

    ds = [a.d] if a.d else [2, 4]
    Rs = [a.R] if a.R else list(R_GRID)
    cfg = CELL[a.cell]
    ledger = RUNS_DIR / "bestprep04_ledger.jsonl"
    allrows, results = [], []

    for dd in ds:
        inj_n, mem = cfg[dd]
        for R in Rs:
            if a.eightseed:
                seeds = list(range(42, 50)); q5s = []
                log(f"8-SEED CI on ColEB: d={dd} R={R} cell={a.cell} seeds 42-49", 0)
                for sd in seeds:
                    key = f"d{dd}_R{R}_{a.cell}_{'ms' if multiscale else 'ss'}_seed{sd}"
                    if a.resume and not a.force and ledger_done(ledger, key):
                        log(f"  [resume] skip {key}", 1); continue
                    tag = f"bestprep04_{key}"
                    p = run_cell(dd, R, inj_n, mem, Z, names, sel, st, alphas, a.g, a.tau, a.K, sd,
                                 multiscale, observables, tag, allrows)
                    q5s.append(p["colEB"]); ledger_append(ledger, {"key": key, "colEB": p["colEB"]})
                    log(f"    seed {sd}: ColEB={p['colEB']:.4f}", 1)
                if q5s:
                    q5s = np.array(q5s); m = q5s.mean()
                    ci = 1.96 * q5s.std(ddof=1) / np.sqrt(len(q5s)) if len(q5s) > 1 else 0.0
                    log(f"  -> d={dd} R={R} ColEB = {m:.4f} +/- {ci:.4f} (95% CI, n={len(q5s)})  "
                        f"vs floor {FLOOR}, Li {LI}", 1)
                    results.append({"d": dd, "R": R, "D": dd ** (inj_n + mem), "best": m,
                                    "colEB": m, "verdict": f"8-seed mean {m:.4f}"})
            else:
                key = f"d{dd}_R{R}_{a.cell}_{'ms' if multiscale else 'ss'}_seed{a.seed}"
                if a.resume and not a.force and ledger_done(ledger, key):
                    log(f"[resume] skip {key}", 0); continue
                tag = f"bestprep04_{key}"
                p = run_cell(dd, R, inj_n, mem, Z, names, sel, st, alphas, a.g, a.tau, a.K, a.seed,
                             multiscale, observables, tag, allrows)
                ledger_append(ledger, {"key": key, "colEB": p["colEB"], "best": p["best"]})
                results.append(p)
            log("-" * 92)

    if results:
        log("ENSEMBLE SUMMARY (best ColEB per cell):", 0)
        for r in sorted(results, key=lambda x: x.get("colEB", x["best"])):
            log(f"  d={r['d']} R={r['R']} D={r['D']}: ColEB={r.get('colEB', r['best']):.4f}  "
                f"({_vs(r.get('colEB', r['best']), HAR)}% vs HAR)", 1)
        best_all = min(r.get("colEB", r["best"]) for r in results)
        log("=" * 92)
        log(f"OVERALL BEST ColEB = {best_all:.4f}   vs floor {FLOOR}, ESN {ESN}, Li {LI}  (target 0.18)", 0)
        if best_all < FLOOR - 1e-3:
            log("  -> An ensemble cell beat the floor. 8-seed it (--8seed --d D --R R) before claiming.", 1)
        else:
            log("  -> Ensemble ties the floor so far. Try --multiscale / larger R, then the daily-stream "
                "lever (decorrelated features need a temporal stream to multiplex).", 1)
        log("=" * 92)

    xai_lines = [f"qrc_bestprep_04_ensemble v{__version__} -- run {date.today().isoformat()} {_ts()}",
                 "WHAT: spatial-multiplexing ensemble (Li QR2). R reservoirs, independent random couplings,",
                 "  same input, features concatenated -> decorrelated feature space. Residual-boost + noise-null.",
                 f"GRID: d={ds} R={Rs} cell={a.cell} obs={observables} multiscale={multiscale} seed={a.seed}",
                 f"SPLIT: {st['split_src']} train={int(st['trm'].sum())} test={int(st['tem'].sum())}", "RESULTS:"]
    for r in results:
        xai_lines.append(f"  d={r['d']} R={r['R']}: ColEB={r.get('colEB', r['best']):.4f} "
                         f"-> {r.get('verdict','')}")
    xai_lines += [f"WALLS: floor={FLOOR} HAR={HAR} ESN={ESN} Li={LI} target=0.18",
                  "READ: ColEB below 0.2373 AND below its noise-null = the ensemble found decorrelated signal",
                  "  the single reservoir could not (Li's QR2 lever working). 8-seed before any claim.",
                  f"ARTIFACTS: per-run result.json/results.csv under runs/bestprep04_*; ledger {ledger.name}.",
                  f"LOGGED: {len(allrows)} rows -> experiments_log.csv (phase=bestprep04_ensemble)"]
    BASE.write_xai(__file__, xai_lines)
    log(f"  experiments_log.csv: appended {len(allrows)} rows; artifacts under {RUNS_DIR}", 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
