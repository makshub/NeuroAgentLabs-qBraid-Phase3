#!/usr/bin/env python3
"""
cloud_runs/hw_feature_agreement.py
==================================
NOISE STUDY (zero credits): hardware-vs-exact feature agreement for the forecast-pilot runs.

Phase 3 names "noise studies" as a required deliverable. This script turns the hardware data we
ALREADY paid for (the pilot JSONL ledgers: stage 0 N=8, stage 1 N=16 -- 14 real RV windows, 30
module-jobs) into an empirical noise characterisation, with no new QPU jobs:

  1. For every OK unit in the ledgers, rebuild the IDENTICAL circuit locally (same task angles via
     scaling_lib.load_task, same tau/g/trotter/L/coupling/d recorded per unit, reset_free=True) and
     compute the EXACT features via Aer density-matrix simulation -- the noiseless limit.
  2. Compare hardware features to exact features per unit: Pearson agreement, regression slope, and a
     SURVIVAL fraction s from fitting  f_hw ~ s * f_exact + (1-s) * f_mix  (f_mix = maximally-mixed
     feature values). s is the empirically measured signal survival; 1-s is an effective global
     depolarisation -- measured, not assumed.
  3. Decompose: resample 100-shot multinomial counts from the exact distribution (shot-noise-only
     synthetic hardware) and compute the same agreement. The gap between shot-only agreement and
     real-hardware agreement is the DEVICE noise contribution, separated from finite-shot noise.
  4. Split all metrics by feature type: single-qudit <Sz^k> (diag) vs pairwise <Sz_i Sz_j> --
     pairwise correlators traverse more CZ gates and are expected to degrade more; now measured.

OUTPUTS ------------------------------------------------------------------------------------------
  logs/rigetti_pilot/feature_agreement.csv        one row per (stage, N, window, module, seed)
  logs/rigetti_pilot/feature_agreement_summary.txt  plain-language xai summary
  cloud_runs/hw_feature_agreement_<run>.png       2-panel figure (scatter hw vs exact; survival bars)
  logs_summary                                    one row per stage-ledger + one aggregate row,
                                                  feature_agreement column populated (mean Pearson)

Paper hooks: Section 5.3/5.4 noise paragraph; the Antoncich et al. (arXiv:2602.14641) comparison
(hardware-induced regularisation) becomes quantitative once stage-2 QLIKE lands next to these numbers.

version: 1.1.1
CHANGELOG
  1.1.1  (2026-07-21) initial: ledger-driven exact recomputation (Aer density matrix, reset_free
         faithful), per-unit agreement/slope/survival, shot-noise-only baseline via multinomial
         resampling (n_resample=20), diag-vs-pair split, CSV + figure + logs_summary + xai.

COMMANDS (local only -- no QPU, no credits)
  python cloud_runs/hw_feature_agreement.py
  python cloud_runs/hw_feature_agreement.py --stages 0 1 --shots-resample 20
"""
from __future__ import annotations

import os
import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in ("config", "reservoir", "experiments"):
    sys.path.insert(0, str(ROOT / p))
import config_baseline_db as CB          # noqa: E402
import qrc_circuit as C                  # noqa: E402
import scaling_lib as SL                 # noqa: E402

import warnings as _warnings
_warnings.filterwarnings("ignore")

__version__ = "1.1.1"
DEVICE = "rigetti:rigetti:qpu:cepheus-1-108q"


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


def pilot_dir():
    try:
        d = CB.LOGS_SUMMARY_CSV.parent / "rigetti_pilot"
    except Exception:
        d = ROOT / "logs" / "rigetti_pilot"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_ok_units(stage, N):
    f = pilot_dir() / f"pilot_stage{stage}_N{N}.jsonl"
    units = {}
    if not f.exists():
        return units
    for line in f.read_text().splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            units[(r["window_t"], r["module"], r["seed"])] = r   # last record wins
        except Exception:
            continue
    return {k: v for k, v in units.items() if v.get("status") == "OK" and v.get("features")}


def exact_features_reset_free(d, n_input, n_memory, J, h, tau, trotter, angles, FV, coupling):
    """EXACT features of the reset-free circuit via Aer density-matrix (mirrors
    qrc_circuit.exact_features_via_density but with reset_free=True + coupling, matching the
    hardware-submitted circuit exactly)."""
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    qc = C.build_perforecast_circuit(d, n_input, n_memory, J, h, tau, trotter, angles,
                                     coupling=coupling, measure=False, reset_free=True)
    qc.save_density_matrix()
    sim = AerSimulator(method="density_matrix")
    res = sim.run(transpile(qc, sim)).result()
    rho = np.asarray(res.data()["density_matrix"])
    pops = np.real(np.diag(rho))
    return pops @ FV.T, pops


def shot_only_features(pops, FV, shots, n_resample, rng):
    """Synthetic 'hardware' with ONLY finite-shot noise: multinomial resamples of the exact
    populations. Returns (n_resample, F) feature matrix."""
    out = np.empty((n_resample, FV.shape[0]))
    p = np.clip(pops, 0, None)
    p = p / p.sum()
    for i in range(n_resample):
        cnt = rng.multinomial(shots, p)
        out[i] = (cnt / shots) @ FV.T
    return out


def agree(f_hw, f_ex, f_mix):
    """(pearson, slope, survival s) of f_hw against f_ex with mixed-state anchor f_mix."""
    a, b = f_hw - f_mix, f_ex - f_mix
    denom = float(b @ b)
    s = float(a @ b) / denom if denom > 1e-15 else 0.0
    sa, sb = a.std(), b.std()
    r = float(np.corrcoef(a, b)[0, 1]) if (sa > 1e-12 and sb > 1e-12) else 0.0
    return r, s


def main():
    ap = argparse.ArgumentParser(description="Hardware-vs-exact feature agreement (local, 0 credits).")
    ap.add_argument("--stages", type=int, nargs="+", default=[0, 1],
                     help="pilot stages to analyse (reads pilot_stage{S}_N*.jsonl)")
    ap.add_argument("--shots-resample", type=int, default=20,
                     help="multinomial resamples for the shot-noise-only baseline")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    run_id = CB.new_run_id()
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    J = float(CB.ISING["J"])

    log("=" * 96)
    log(f"HW-vs-EXACT FEATURE AGREEMENT v{__version__}  run={run_id}  (local Aer, 0 credits)")
    log("=" * 96)

    task = SL.load_task()
    angles_all = np.asarray(task["angles"], dtype=float)

    # discover ledgers for requested stages
    ledgers = []
    for f in sorted(pilot_dir().glob("pilot_stage*_N*.jsonl")):
        try:
            stem = f.stem                          # pilot_stage{S}_N{N}
            S = int(stem.split("stage")[1].split("_")[0])
            N = int(stem.split("_N")[1])
        except Exception:
            continue
        if S in a.stages:
            ledgers.append((S, N, f))
    if not ledgers:
        log(f"no ledgers found in {pilot_dir()} for stages {a.stages} -- run the pilot first.")
        return
    log(f"  ledgers: {[(S, N) for S, N, _ in ledgers]}", 1)

    FV_cache, ndiag_cache, exact_cache = {}, {}, {}
    rows = []
    per_stage = {}

    for S, N, f in ledgers:
        units = load_ok_units(S, N)
        log(f"  stage {S} N={N}: {len(units)} OK units", 1)
        rs = per_stage.setdefault((S, N), {"r_hw": [], "r_shot": [], "s_hw": [],
                                           "s_diag": [], "s_pair": []})
        for (t, m, sd), rec in sorted(units.items()):
            d, mq = int(rec["d"]), int(rec["module_Q"])
            L = int(rec["L"])
            tau, g, trot = float(rec["tau"]), float(rec["g"]), int(rec["trotter"])
            coupling = rec.get("coupling", "nn")
            shots = int(rec.get("shots", 100))
            if (d, mq) not in FV_cache:
                FV, ndiag, _ = C.build_feature_value_matrix(d, mq)
                FV_cache[(d, mq)], ndiag_cache[(d, mq)] = FV, ndiag
            FV, ndiag = FV_cache[(d, mq)], ndiag_cache[(d, mq)]
            f_mix = FV.mean(axis=1)                     # maximally-mixed feature values

            ck = (t, d, mq, L, round(tau, 6), round(g, 6), trot, coupling)
            if ck not in exact_cache:
                win = angles_all[t - L + 1: t + 1]
                f_ex, pops = exact_features_reset_free(d, CB.N_INPUT, mq - CB.N_INPUT, J, g * J,
                                                       tau, trot, win, FV, coupling)
                f_sh = shot_only_features(pops, FV, shots, a.shots_resample, rng)
                exact_cache[ck] = (f_ex, f_sh)
            f_ex, f_sh = exact_cache[ck]

            f_hw = np.asarray(rec["features"], dtype=float)
            r_hw, s_hw = agree(f_hw, f_ex, f_mix)
            r_shot = float(np.mean([agree(f_sh[i], f_ex, f_mix)[0]
                                    for i in range(f_sh.shape[0])]))
            # survival split by feature type
            _, s_diag = agree(f_hw[:ndiag], f_ex[:ndiag], f_mix[:ndiag])
            _, s_pair = agree(f_hw[ndiag:], f_ex[ndiag:], f_mix[ndiag:])

            rows.append(dict(stage=S, N=N, window_t=t, module=m, seed=sd, d=d, module_Q=mq,
                             pearson_hw=round(r_hw, 4), pearson_shot_only=round(r_shot, 4),
                             survival_s=round(s_hw, 4), survival_diag=round(s_diag, 4),
                             survival_pair=round(s_pair, 4), shots=shots))
            rs["r_hw"].append(r_hw)
            rs["r_shot"].append(r_shot)
            rs["s_hw"].append(s_hw)
            rs["s_diag"].append(s_diag)
            rs["s_pair"].append(s_pair)

    # ---------- write CSV
    import csv
    out_csv = pilot_dir() / "feature_agreement.csv"
    tmp = out_csv.with_suffix(".tmp")
    with open(tmp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)
    os.replace(tmp, out_csv)
    log(f"  per-unit CSV -> {out_csv}", 1)

    # ---------- summarise + log
    log("=" * 96)
    all_r_hw = [r["pearson_hw"] for r in rows]
    all_r_sh = [r["pearson_shot_only"] for r in rows]
    all_s = [r["survival_s"] for r in rows]
    all_sd = [r["survival_diag"] for r in rows]
    all_sp = [r["survival_pair"] for r in rows]
    lines = []
    for (S, N), rs in sorted(per_stage.items()):
        m_hw, m_sh = np.mean(rs["r_hw"]), np.mean(rs["r_shot"])
        m_s, m_d, m_p = np.mean(rs["s_hw"]), np.mean(rs["s_diag"]), np.mean(rs["s_pair"])
        line = (f"stage {S} N={N}: agreement hw={m_hw:.3f} vs shot-only={m_sh:.3f} "
                f"(device gap {m_sh - m_hw:+.3f}) | survival s={m_s:.3f} "
                f"(diag {m_d:.3f}, pair {m_p:.3f}) -> effective depolarisation ~{1 - m_s:.1%}")
        lines.append(line)
        log("  " + line, 0)
        CB.log_run_summary(
            run_id=f"{run_id}_s{S}N{N}", start_time=CB._utcnow(), end_time=CB._utcnow(),
            duration_s=0.0, script=Path(__file__).stem, device_id=DEVICE, provider="rigetti_qcs",
            backend="Aer-vs-QPU", num_qubits=N, Q=N, n_submitted=0, n_returned=len(rs["r_hw"]),
            n_failed=0, metric_name="feature_agreement_pearson", metric_value=round(float(m_hw), 4),
            feature_agreement=round(float(m_hw), 4),
            verdict=("SIGNAL-SURVIVES" if m_s > 0.3 else "HEAVY-NOISE"),
            status="noise_study", proj_usd=0.0, actual_usd=0.0,
            notes=(f"hw-vs-exact stage{S} N{N}: pearson_hw={m_hw:.3f} shot_only={m_sh:.3f} "
                   f"survival={m_s:.3f} diag={m_d:.3f} pair={m_p:.3f} units={len(rs['r_hw'])}"))
    g_hw, g_sh, g_s = float(np.mean(all_r_hw)), float(np.mean(all_r_sh)), float(np.mean(all_s))
    log(f"  OVERALL ({len(rows)} units): agreement hw={g_hw:.3f}, shot-only bound={g_sh:.3f}; "
        f"survival s={g_s:.3f} (diag {np.mean(all_sd):.3f} vs pair {np.mean(all_sp):.3f}); "
        f"effective depolarisation ~{1-g_s:.1%}", 0)
    CB.log_run_summary(
        run_id=run_id, start_time=CB._utcnow(), end_time=CB._utcnow(),
        duration_s=round(time.time() - t0, 1), script=Path(__file__).stem, device_id=DEVICE,
        provider="rigetti_qcs", backend="Aer-vs-QPU", num_qubits="", Q="",
        n_submitted=0, n_returned=len(rows), n_failed=0,
        metric_name="feature_agreement_pearson", metric_value=round(g_hw, 4),
        feature_agreement=round(g_hw, 4),
        verdict=("SIGNAL-SURVIVES" if g_s > 0.3 else "HEAVY-NOISE"), status="noise_study",
        proj_usd=0.0, actual_usd=0.0,
        notes=(f"aggregate over stages {a.stages}: units={len(rows)} pearson_hw={g_hw:.3f} "
               f"shot_only={g_sh:.3f} survival={g_s:.3f} diag={np.mean(all_sd):.3f} "
               f"pair={np.mean(all_sp):.3f}"))

    # ---------- figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        # panel 1: one representative scatter (first unit) + identity
        rrep = rows[0]
        krep = next(iter(sorted(load_ok_units(rrep["stage"], rrep["N"]).items())))
        rec = krep[1]
        dq = (rec["d"], rec["module_Q"])
        FV, ndiag = FV_cache[dq], ndiag_cache[dq]
        ck = (rec["window_t"], rec["d"], rec["module_Q"], rec["L"], round(float(rec["tau"]), 6),
              round(float(rec["g"]), 6), int(rec["trotter"]), rec.get("coupling", "nn"))
        f_ex, _ = exact_cache[ck]
        f_hw = np.asarray(rec["features"], dtype=float)
        ax[0].scatter(f_ex[:ndiag], f_hw[:ndiag], s=28, label="single-qudit <Sz>", color="#2b6cb0")
        ax[0].scatter(f_ex[ndiag:], f_hw[ndiag:], s=28, label="pairwise <SzSz>", color="#c05621")
        lim = [min(f_ex.min(), f_hw.min()) - 0.05, max(f_ex.max(), f_hw.max()) + 0.05]
        ax[0].plot(lim, lim, "k--", lw=1, label="perfect agreement")
        ax[0].set_xlabel("exact feature (Aer, noiseless)")
        ax[0].set_ylabel("hardware feature (Cepheus)")
        ax[0].set_title(f"A. Hardware vs exact features (window t={rec['window_t']})", fontsize=10, loc="left")
        ax[0].legend(fontsize=8, frameon=False)
        # panel 2: survival bars per stage + shot-only agreement line context
        labels = [f"S{S} N{N}" for (S, N) in sorted(per_stage)]
        sv = [np.mean(per_stage[k]["s_hw"]) for k in sorted(per_stage)]
        svd = [np.mean(per_stage[k]["s_diag"]) for k in sorted(per_stage)]
        svp = [np.mean(per_stage[k]["s_pair"]) for k in sorted(per_stage)]
        x = np.arange(len(labels))
        ax[1].bar(x - 0.22, svd, 0.2, label="diag <Sz>", color="#2b6cb0")
        ax[1].bar(x, sv, 0.2, label="all features", color="#4a5568")
        ax[1].bar(x + 0.22, svp, 0.2, label="pair <SzSz>", color="#c05621")
        ax[1].set_xticks(x, labels)
        ax[1].set_ylim(0, 1.05)
        ax[1].axhline(1.0, color="k", ls="--", lw=0.8)
        ax[1].set_ylabel("signal survival s (1 = noiseless)")
        ax[1].set_title("B. Measured signal survival by feature type", fontsize=10, loc="left")
        ax[1].legend(fontsize=8, frameon=False)
        fig.suptitle("Empirical noise study: Cepheus hardware features vs exact simulation "
                     f"({len(rows)} module-jobs, real RV windows)", fontsize=11)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        outpng = HERE / f"hw_feature_agreement_{run_id}.png"
        fig.savefig(outpng, dpi=160, bbox_inches="tight")
        log(f"  figure -> {outpng.name}", 1)
    except Exception as e:
        log(f"  figure skipped ({type(e).__name__}: {str(e)[:100]})", 1)

    # ---------- xai
    xai = (f"HW-vs-EXACT FEATURE AGREEMENT run {run_id}\n"
           f"WHAT: for {len(rows)} paid-for hardware module-jobs (stages {a.stages}), the identical "
           f"circuits were recomputed exactly on local Aer and compared feature-by-feature.\n"
           f"NUMBERS: mean Pearson agreement hw-vs-exact = {g_hw:.3f}; shot-noise-only bound at the "
           f"same 100 shots = {g_sh:.3f} (the gap {g_sh - g_hw:+.3f} is DEVICE noise, separated from "
           f"finite shots). Mean signal survival s = {g_s:.3f} -> effective depolarisation "
           f"~{1 - g_s:.1%}. Survival by type: single-qudit {np.mean(all_sd):.3f} vs pairwise "
           f"{np.mean(all_sp):.3f} (pairwise traverses more CZ gates).\n"
           + "\n".join(lines) + "\n"
           f"INTERPRET: s>0 means real reservoir signal survives on hardware; the ridge readout is "
           f"refit on hardware features (in-situ retraining, Ahmed et al.), which absorbs a uniform "
           f"shrinkage s. If stage-2 QLIKE holds up despite s<1, that is the Antoncich et al. "
           f"hardware-regularisation effect, measured in a financial task. Zero credits spent.\n")
    p = pilot_dir() / "feature_agreement_summary.txt"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(xai)
    os.replace(tmp, p)
    try:
        import xai_report
        xai_report.write_xai(str(pilot_dir() / "feature_agreement"), xai)
    except Exception:
        pass
    try:
        CB.register(__file__, __version__)
    except Exception:
        pass
    log("=" * 96)
    log(f"DONE in {time.time()-t0:.1f}s. 0 credits spent.", 0)


if __name__ == "__main__":
    main()
