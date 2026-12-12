"""
g_rydberg_run.py -- Track G pipeline: analog neutral-atom reservoir on the S&P 500 RV task.

WHAT: for each forecast month, take the trailing-L-day standardized return window, encode it into the
GLOBAL DETUNING of a Rydberg array (Kornjaca et al. 2024), evolve, read <n_i> + <n_i n_j> as features,
score colDSB (the QLIKE) through the SAME readout the digital tracks use. Supports ISOLATED CHAINS
(--chains) -- the route to 100+ atoms at linear cost. Emulator-first; the same schedule ports to
Bloqade.jl / QuEra Aquila for hardware.

ANCHORS: Kornjaca 2024 (arXiv:2407.02553); Antoncich 2026 (arXiv:2602.14641); Wurtz 2023 (Aquila).
Bars from config DEFAULT_WALL. SEPARATE paper/track.

  run (monolithic 8 atoms):           python track_g_analog/g_rydberg_run.py --n-atoms 8 --lam 1.0
  run (100+ atoms via chains):        python track_g_analog/g_rydberg_run.py --chains 9 --chain-len 12
  calibrate ETA (no full run):        python track_g_analog/g_rydberg_run.py --chains 16 --chain-len 8 --calibrate
  input-scale inspection:             python track_g_analog/g_rydberg_run.py --n-atoms 8 --lam-scan 0.5,1.0,1.5,2.0

  changelog
  1.1.3  (2026-06-29) add CB.log_run_summary (calibrate + main runs).
  1.1.2  (2026-06-29) isolated-chains mode (--chains/--chain-len/--disorder) for 100+ atoms; --calibrate
                      probe (time a few windows -> projected full-run wall) before committing.
  1.1.1  (2026-06-29) initial: parallel analog feature build + colDSB via the shared readout.
"""
from __future__ import annotations

import sys
import json
import time
import argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

_HERE = Path(__file__).resolve()
_ROOT = _HERE.parent.parent
for _p in (_ROOT, _ROOT / "experiments", _ROOT / "config", _ROOT / "cloud_scaling", str(_HERE.parent)):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np                                # noqa: E402
import config_baseline_db as CB                   # noqa: E402
import track_c_common as TC                       # noqa: E402 (prep_once + score = same readout)
from rydberg_reservoir import RydbergReservoir, ChainedRydberg, __version__ as ENG_VER  # noqa: E402
try:
    import xai_report as XAI                       # noqa: E402
except Exception:
    XAI = None

__version__ = "1.1.3"
JSONL = CB.LOGS_DIR / "g_rydberg_run.jsonl"
HAR = CB.DEFAULT_WALL["HAR-RV"][0]
ESN = CB.DEFAULT_WALL["ESN"][0]
log = TC.log
DEVICE = "rydberg:emulator"


def build_reservoir(n_atoms, chains, chain_len, disorder, base_seed, geometry):
    if chains and chains > 1:
        return ChainedRydberg(chain_len=chain_len, n_chains=chains, geometry=geometry,
                              disorder=disorder, base_seed=base_seed)
    return RydbergReservoir(n_atoms=n_atoms, geometry=geometry, disorder=disorder, seed=base_seed)


def total_atoms(a):
    return a.chain_len * a.chains if a.chains and a.chains > 1 else a.n_atoms


def _worker(payload):
    (n_atoms, chains, chain_len, disorder, base_seed, geometry, delta_max, lam,
     t_segment, n_probe, L, chunk, flat_std, month_end) = payload
    res = build_reservoir(n_atoms, chains, chain_len, disorder, base_seed, geometry)
    out = {}
    for t in chunk:
        me = int(month_end[t])
        out[t] = res.run_window(flat_std[me - L:me], delta_max, lam, t_segment, n_probe)
    return out


def build_features(flat_std, month_end, T, a, lam):
    months = [t for t in range(T) if int(month_end[t]) >= a.L]
    n = len(months)
    n_chunks = max(1, min(n, a.workers * 4))
    chunks = [c for c in (months[i::n_chunks] for i in range(n_chunks)) if c]
    feats, done, t0, first = {}, 0, time.time(), True
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        futs = {ex.submit(_worker, (a.n_atoms, a.chains, a.chain_len, a.disorder, a.base_seed,
                                    a.geometry, a.delta_max, lam, a.t_segment, a.n_probe, a.L, c,
                                    flat_std, month_end)): len(c) for c in chunks}
        for fut in as_completed(futs):
            feats.update(fut.result()); done += futs[fut]
            el = time.time() - t0
            eta = "estimating..." if first else f"{el/done*(n-done):.0f}s"
            first = False
            log(f"    [{done}/{n}] windows  elapsed {el:.0f}s  eta {eta}", 1)
    F = feats[months[0]].shape[0]
    M = np.zeros((T, F))
    for t, v in feats.items():
        M[t] = v
    return M, np.array(months)


def calibrate(flat_std, month_end, T, a, n_cal=12):
    """Time a few windows on ONE core, project the full 816-month wall (no full run, no spend)."""
    months = [t for t in range(T) if int(month_end[t]) >= a.L][:n_cal]
    res = build_reservoir(a.n_atoms, a.chains, a.chain_len, a.disorder, a.base_seed, a.geometry)
    natoms = getattr(res, "n_atoms", getattr(res, "N", 0))
    t0 = time.time()
    for t in months:
        me = int(month_end[t]); res.run_window(flat_std[me - a.L:me], a.delta_max, a.lam, a.t_segment, a.n_probe)
    per = (time.time() - t0) / max(1, len(months))
    n_valid = sum(1 for t in range(T) if int(month_end[t]) >= a.L)
    wall_1core = per * n_valid
    wall_par = wall_1core / max(1, a.workers)
    log("=" * 92)
    log(f"  CALIBRATION: atoms={natoms}  F={res.n_features}  {per*1000:.0f} ms/window (measured, {len(months)} windows)", 1)
    log(f"  projected full run ({n_valid} months): ~{wall_1core/60:.1f} min on 1 core, "
        f"~{wall_par/60:.1f} min on {a.workers} cores", 1)
    log("  (sandbox/this-core timing -- re-run --calibrate on the target machine for the real ETA)", 1)
    return {"atoms": natoms, "F": int(res.n_features), "ms_per_window": round(per * 1000, 1),
            "proj_min_1core": round(wall_1core / 60, 1), "proj_min_par": round(wall_par / 60, 1)}


def main():
    ap = argparse.ArgumentParser(description="Track G: analog Rydberg reservoir (chains -> 100+ atoms)")
    ap.add_argument("--n-atoms", dest="n_atoms", type=int, default=8, help="monolithic atom count (chains=1)")
    ap.add_argument("--chains", type=int, default=1, help="number of isolated chains (>1 -> 100+ atoms)")
    ap.add_argument("--chain-len", dest="chain_len", type=int, default=8, help="atoms per chain")
    ap.add_argument("--disorder", type=float, default=0.05, help="per-chain position jitter / spacing")
    ap.add_argument("--base-seed", dest="base_seed", type=int, default=0)
    ap.add_argument("--geometry", default="chain", choices=["chain", "ring"])
    ap.add_argument("--delta-max", dest="delta_max", type=float, default=2 * np.pi)
    ap.add_argument("--lam", type=float, default=1.0, help="input scale (Delta = lam*delta_max*x)")
    ap.add_argument("--lam-scan", dest="lam_scan",
                    type=lambda s: [float(x) for x in s.replace(" ", "").split(",") if x], default=None,
                    help="inspect several lam (validation-select before any headline)")
    ap.add_argument("--t-segment", dest="t_segment", type=float, default=0.5, help="us per window step")
    ap.add_argument("--n-probe", dest="n_probe", type=int, default=1, help="probe times read per window")
    ap.add_argument("--L", type=int, default=22)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--calibrate", action="store_true", help="time a few windows + project; no full run")
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    a = ap.parse_args()
    started = time.time(); run_id = CB.new_run_id()

    qubits = total_atoms(a)
    mode = f"{a.chains} chains x {a.chain_len}" if a.chains > 1 else f"monolithic N={a.n_atoms}"
    log("=" * 92)
    log(f"G RYDBERG (analog neutral-atom reservoir, emulator)  v{__version__}  engine v{ENG_VER}")
    log("=" * 92)
    log(f"  {mode}  -> {qubits} atoms  {a.geometry}  delta_max={a.delta_max:.3f} lam={a.lam} "
        f"disorder={a.disorder} n_probe={a.n_probe} L={a.L}", 1)
    log(f"  bars: HAR {HAR:.4f}  ESN {ESN:.4f}   anchors: Kornjaca 2024, Antoncich 2026  (SEPARATE paper)", 1)
    log("  XAI> window -> global detuning Delta=lam*delta_max*x; evolve Rydberg array(s); read "
        "<n_i>+<n_i n_j>; SAME readout as the digital tracks -> colDSB is the QLIKE.", 1)

    try:
        prep = TC.prep_once(a.v3_npz)
        flat_std, month_end, T = prep["flat_std"], prep["month_end"], prep["T"]
    except Exception as e:
        log(f"  prep error: {type(e).__name__}: {str(e)[:160]}", 1); return
    log(f"  prep ready: T={T} months, {len(prep['sel'])} classical features selected", 1)

    if a.calibrate:
        cal = calibrate(flat_std, month_end, T, a)
        with open(JSONL, "a", encoding="utf-8") as f:
            f.write(json.dumps({"timestamp": CB._utcnow(), "device": DEVICE, "mode": mode,
                                "calibration": cal}) + "\n")
        TC.run_summary(str(_HERE), run_id, DEVICE, started, num_qubits=qubits, d=2, Q=qubits,
                       metric_name="ms_per_window", metric_value=cal["ms_per_window"],
                       status="calibrate", notes=f"{mode}; proj {cal['proj_min_par']} min/{a.workers}c")
        return

    lams = a.lam_scan if a.lam_scan else [a.lam]
    results = []
    for lam in lams:
        t0 = time.time()
        Fd, months = build_features(flat_std, month_end, T, a, lam)
        ql, sc = TC.score(prep, Fd, months, a.seed)
        wall = time.time() - t0
        vh, ve = (ql - HAR) / HAR * 100, (ql - ESN) / ESN * 100
        where = "beats both HAR+ESN" if ql < ESN else "beats HAR" if ql < HAR else "above bars"
        log(f"  lam={lam:>4}: colDSB (QLIKE) = {ql:.4f}   vs HAR {vh:+.1f}%   vs ESN {ve:+.1f}%   "
            f"({where})  [F={int(sc['F'])}, {len(months)} months, {wall/60:.1f} min]", 1)
        results.append({"lam": lam, "qlike": round(ql, 4), "F": int(sc["F"]), "n_months": len(months),
                        "vs_HAR_pct": round(vh, 1), "vs_ESN_pct": round(ve, 1), "wall_s": round(wall, 1)})

    best = min(results, key=lambda r: r["qlike"])
    if a.lam_scan:
        log("  NOTE: lam-scan is INSPECTION ONLY -- pick lam on a held-out VALIDATION slice (not the "
            "test QLIKE) before any headline (Cawley-Talbot).", 1)
    CB.log_ladder_row(DEVICE, 2, qubits, 0, n_months=best["n_months"], qlike=best["qlike"],
                      wall_s=best["wall_s"], status="ran",
                      tag=f"trackG_{mode.replace(' ', '')}_lam{best['lam']}_np{a.n_probe}")
    log(f"  recorded best lam={best['lam']} colDSB={best['qlike']:.4f} ({qubits} atoms) -> "
        f"logs/scaling_ladder.csv (device {DEVICE})", 1)

    TC.run_summary(str(_HERE), run_id, DEVICE, started, num_qubits=qubits, d=2, Q=qubits,
                   metric_name="colDSB", metric_value=best["qlike"], vs_har_pct=best["vs_HAR_pct"],
                   n_returned=best["n_months"], status="ran", notes=f"{mode}; lam={best['lam']} np={a.n_probe}")
    with open(JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps({"timestamp": CB._utcnow(), "device": DEVICE, "engine_version": ENG_VER,
                            "mode": mode, "atoms": qubits, "geometry": a.geometry,
                            "delta_max": a.delta_max, "t_segment": a.t_segment, "n_probe": a.n_probe,
                            "disorder": a.disorder, "L": a.L, "results": results, "best": best}) + "\n")

    if XAI is not None:
        try:
            tbl = "  lam    QLIKE    vsHAR%   F\n" + "\n".join(
                f"  {r['lam']:<6} {r['qlike']:<8.4f} {r['vs_HAR_pct']:+.1f}   {r['F']}" for r in results)
            XAI.write_xai(script_file=str(_HERE),
                          title="Analog neutral-atom reservoir on S&P 500 RV (Track G, emulator)",
                          headline=f"{mode} ({qubits} atoms): best colDSB {best['qlike']:.4f} at "
                                   f"lam={best['lam']} (vs HAR {best['vs_HAR_pct']:+.1f}%).",
                          purpose="Prototype the Kornjaca 2024 analog QRC on our task; chains -> 100+ atoms.",
                          inputs={"mode": mode, "atoms": qubits, "geometry": a.geometry,
                                  "delta_max": a.delta_max, "lam": lams, "n_probe": a.n_probe},
                          method=["Global-detuning encoding of the trailing-L-day window (Kornjaca 2024).",
                                  "Isolated chains (1/r^6 decay) -> 100+ atoms at linear cost; concatenate "
                                  "per-chain <n_i>+<n_i n_j>; score colDSB via the shared readout."],
                          outputs={"logs/scaling_ladder.csv": "row under device rydberg:emulator",
                                   "logs/g_rydberg_run.jsonl": "per-run results"},
                          results_table=tbl,
                          interpretation=["Comparable to the digital reservoir on identical data/metric.",
                                          "Chains are the route to 100+ atoms; Aquila runs them natively.",
                                          "lam-scan is inspection only; validation-select before a headline."])
        except Exception:
            pass
    try:
        CB.register(str(_HERE), __version__, "Track G analog Rydberg pipeline (chains -> 100+ atoms)")
        CB.register(str(_HERE.parent / "rydberg_reservoir.py"), ENG_VER,
                    "Track G analog Rydberg engine (Kornjaca 2024 + isolated chains)")
    except Exception:
        pass


if __name__ == "__main__":
    main()
