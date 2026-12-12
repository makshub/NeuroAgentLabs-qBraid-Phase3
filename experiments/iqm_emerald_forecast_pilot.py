#!/usr/bin/env python3
"""
experiments/iqm_emerald_forecast_pilot.py
==========================================
REAL-DATA forecast pilot: does Q=34/Q=50 IQM Emerald hardware carry usable forecasting signal,
on ACTUAL S&P 500 weekly data (not the random-angle hardware-feasibility circuits run so far)?

WHY THIS SCRIPT EXISTS (read before running) ----------------------------------------------------
Every prior Emerald submission (single Q=53, 3x34, 3x50) used random dummy input angles -- a
hardware/correlator-structure check, never tied to any real trading week. This script is the
first one that encodes REAL market data into the circuit.

WHY IT'S A 10-WEEK PILOT, NOT THE FULL 2570/927 SPLIT --------------------------------------------
The classical baseline (colDSB 0.3053 etc.) runs at Q=6 -- a different, incompatible feature
space from Q=34/Q=50 hardware features (595 / 1275 features respectively; Q=6's count differs
again). Real hardware features for Q=34/Q=50 CANNOT be substituted into the existing Q=6-trained
model. Properly training+testing Ridge on Q=34/Q=50 features would need real hardware features
for every training week too -- hundreds/thousands of real submissions, not 10. The honest,
buildable version at the approved ~$1,240 budget: a SELF-CONTAINED small pilot -- Ridge fit AND
evaluated only on the 10 real weeks themselves (leave-one-out), compared against HAR/persistence
recomputed on those SAME 10 weeks. This is a feasibility check, NOT a statistically powered
forecast result -- n=10 does not support strong claims either way, and this script's own output
says so explicitly rather than dressing up a small number.

WHAT IT REUSES (no hand-rolling, no guessed internals) -------------------------------------------
  - weekly_qrc_daily_v4.prepare_state / read_weekly_bars  (via import -- identical real data,
    canonical split, baseline features Z, HAR/ESN/persistence bars as every other weekly script)
  - weekly_baselines_v4._Xrows / _ols_fit                 (via import -- re-derives the HAR-weekly
    OLS beta as that script does, then evaluates it on just the 10 pilot weeks for a fair
    apples-to-apples HAR number on the identical sample)
  - qr2_rolling.Q2.encode_angles                          (the REAL per-week data encoding --
    identical call to weekly_qrc_daily_v4.window(t), see the ANGLE ASSUMPTION note below)
  - qrc_circuit.build_perforecast_circuit                 (the SAME hardware circuit builder used
    by every Rigetti/Emerald probe and submission script this session)
  - the exact submission safety architecture from iqm_emerald_modular_submit.py: dry-run default,
    --submit --confirm required, live qubit-count check, is_terminal() substring-match fix,
    mandatory blocking wait -- nothing new invented here, same proven pattern.

ANGLE ASSUMPTION (flagged, not hidden): weekly_qrc_daily_v4.window(t) produces
Q2.encode_angles(window) reshaped to (L,1) and repeated across N_INPUT columns before scaling by
1/pi, because QuditReservoir.run() expects that (L, N_INPUT) shape. This script instead passes
Q2.encode_angles(window) directly as a 1D length-L sequence to build_perforecast_circuit -- the
same shape convention every hardware script this session has used successfully. The presumption
is that the N_INPUT-repeat is QuditReservoir's own input-shape requirement, not distinct
information per input qubit. If pilot features look degenerate, check this first.

version: 1.2.0
CHANGELOG
  1.2.0  (2026-07-13) Add --extend: skips weeks already in the latest saved
         emerald_pilot_Q{size}_result_*.npz, submits only the NEW weeks needed to reach
         --n-weeks total, merges old+new for scoring. Fixes real waste from the 30-week run,
         which re-submitted weeks 0-9 from scratch even though the 10-week pilot already paid
         for them (prefix-check guards against silently reusing weeks if selection logic changes).
  1.1.0  (2026-07-13) Add --n-weeks and --shots flags (default 10 / config shots, unchanged
         behavior) so the same script covers larger pilots (e.g. 30 weeks x Q50 x 500 shots)
         without duplicating the file. Also fixed the intercept-penalization bug in
         loocv_ridge_qlike (see that function's docstring).
  1.0.0  (2026-07-13) initial: 10 real weeks x {Q34, Q50}, real Q2.encode_angles data encoding,
         LOOCV Ridge (baseline Z + real hardware correlator features) vs HAR/persistence
         recomputed on the identical 10 weeks. Dry-run default, safety architecture unchanged
         from iqm_emerald_modular_submit.py.

COMMANDS
  dry run first (safe, $0, shows the 10 selected weeks + cost projection):
    python experiments/iqm_emerald_forecast_pilot.py --module-size 34
    python experiments/iqm_emerald_forecast_pilot.py --module-size 50

  real submission, one size at a time (10 weeks x $62 = $620 per size):
    python experiments/iqm_emerald_forecast_pilot.py --module-size 34 --submit --confirm
    python experiments/iqm_emerald_forecast_pilot.py --module-size 50 --submit --confirm
"""
from __future__ import annotations

import sys
import time
import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent          # experiments/
ROOT = HERE.parent
for p in ("config", "reservoir", "experiments", "cloud_runs"):
    sys.path.insert(0, str(ROOT / p))

import config_baseline_db as CB                 # noqa: E402
import qrc_circuit as C                          # noqa: E402  SAME hardware builder, no new circuit code
import qr2_rolling as Q2                         # noqa: E402  the REAL data encoding
import qrc_config as qcfg                        # noqa: E402
import weekly_qrc_daily_v4 as WK                 # noqa: E402  reuse prepare_state/read_weekly_bars EXACTLY
from weekly_baselines_v4 import _ols_fit         # noqa: E402  re-derive HAR beta, same fit as that script
from robust_readout import qlike                 # noqa: E402  SAME QLIKE loss as every wall

import warnings as _warnings
import logging as _logging
_warnings.filterwarnings("ignore")
for _n in ("qbraid", "qiskit", "qiskit_qasm3_import", "botocore", "boto3", "urllib3", "braket"):
    _logging.getLogger(_n).setLevel(_logging.ERROR)

__version__ = "1.2.0"

N_PILOT    = 10
D          = 2
G          = CB.G_DEFAULT
TAU        = 0.30
TROTTER    = 1                 # frontier-sweep winner
COUPLING   = "ring"            # frontier-sweep winner
L          = 5                 # frontier-sweep winner
J          = CB.ISING["J"]
N_INPUT    = qcfg.N_INPUT
ED         = CB.IQM_EMERALD_DISCOVERY
DEVICE     = ED["device_id"]
IQM_BASIS  = ["rz", "rx", "ry", "cz"]


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


def is_terminal(status):
    """Same fix as iqm_emerald_poll.py v1.1.1 / submit v1.2.1 / modular_submit v1.0.0."""
    s = str(status).upper()
    return any(term in s for term in ("COMPLETED", "DONE", "FAILED", "CANCELLED", "ERROR"))


def correlator_features(counts, Q):
    """Same standard shot-based correlator set as iqm_emerald_modular_submit.py."""
    total_shots = sum(counts.values())
    z_sum = np.zeros(Q)
    zz_sum = np.zeros((Q, Q))
    for bitstring, n in counts.items():
        bits = np.array([1.0 if b == "0" else -1.0 for b in bitstring])
        if bits.shape[0] != Q:
            continue
        z_sum += bits * n
        zz_sum += np.outer(bits, bits) * n
    z_mean = z_sum / total_shots
    zz_mean = zz_sum / total_shots
    pairwise = [zz_mean[i, j] for i in range(Q) for j in range(i + 1, Q)]
    return np.concatenate([z_mean, np.array(pairwise)])


def real_week_angles(flat_std, week_end, t):
    """The REAL per-week data encoding -- see ANGLE ASSUMPTION in the module docstring."""
    window = flat_std[int(week_end[t]) - L: int(week_end[t])]
    return Q2.encode_angles(window) * (1.0 / np.pi)   # 1D, length L


def build_real_circuit(Q_module, angles):
    return C.build_perforecast_circuit(D, N_INPUT, Q_module - N_INPUT, J, G, TAU, TROTTER,
                                       angles, coupling=COUPLING, measure=True)


def submit_and_wait(qc, shots, poll_interval, timeout, label):
    from qbraid.runtime import QbraidProvider
    device = QbraidProvider().get_device(DEVICE)
    job = device.run(qc, shots=shots)
    job_id = getattr(job, "id", None)
    log(f"  {label}: job submitted: {job_id}", 1)
    t0 = time.time(); last_status = None
    while True:
        status = job.status()
        if str(status).upper() != str(last_status).upper():
            log(f"  {label}: status: {status}  (elapsed {time.time()-t0:.0f}s)", 1)
            last_status = status
        if is_terminal(status):
            break
        if time.time() - t0 > timeout:
            log(f"  {label}: TIMEOUT, still '{status}'. Retrieve later: "
                f"python cloud_runs/iqm_emerald_poll.py --job-id {job_id}", 1)
            return None, job_id
        time.sleep(poll_interval)
    return job.result(), job_id


def loocv_ridge_qlike(X, y, alpha=1.0):
    """Leave-one-out Ridge, honest small-N evaluation -- no held-out set large enough for a
    normal train/test split at n=10. FIX: intercept is not penalized (P zeroes its diagonal
    entry) -- penalizing it would push predictions toward 0 as alpha grows, diverging QLIKE."""
    n = X.shape[0]
    preds = np.zeros(n)
    for i in range(n):
        mask = np.ones(n, bool); mask[i] = False
        Xtr, ytr = X[mask], y[mask]
        Xte = X[i:i+1]
        Xtr1 = np.column_stack([np.ones(mask.sum()), Xtr])
        P = np.eye(Xtr1.shape[1]); P[0, 0] = 0.0
        beta = np.linalg.solve(Xtr1.T @ Xtr1 + alpha * P, Xtr1.T @ ytr)
        Xte1 = np.column_stack([np.ones(1), Xte])
        preds[i] = float(np.clip((Xte1 @ beta).item(), 1e-12, None))
    return qlike(y, preds), preds


class _A:
    """Minimal namespace matching what WK.prepare_state / weekly_baselines_v4 expect."""
    npz = "data/processed/sp500_clean_v4.npz"
    train_frac = 0.735
    washout = 50
    target = "rv_var"
    wall_csv = str(HERE / "weekly_wall_v4.csv")


def main():
    ap = argparse.ArgumentParser(description="Real-data Emerald forecast pilot (10 weeks, safe dry-run default)")
    ap.add_argument("--module-size", type=int, required=True, choices=[34, 50])
    ap.add_argument("--n-weeks", type=int, default=N_PILOT, help=f"number of test weeks to pilot (default {N_PILOT})")
    ap.add_argument("--shots", type=int, default=None, help="shots per task (default: config's IQM_EMERALD_DISCOVERY shots)")
    ap.add_argument("--extend", action="store_true",
                    help="skip weeks already in the latest saved emerald_pilot_Q{size}_result_*.npz, "
                         "submit only the NEW weeks needed to reach --n-weeks total, then merge for scoring")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--poll-interval", type=int, default=20)
    ap.add_argument("--timeout", type=int, default=7200)
    a = ap.parse_args()
    Qm = a.module_size

    run_id = CB.new_run_id()
    log("=" * 92)
    log(f"IQM EMERALD FORECAST PILOT  v{__version__}   run={run_id}   Q={Qm}   device={CB.device_tag(DEVICE)}")
    log("=" * 92)

    args = _A()
    state = WK.prepare_state(args)
    bars = WK.read_weekly_bars(args.wall_csv)
    flat_std, week_end = state["flat_std"], state["week_end"]
    te_w = state["te_w"]

    pilot_weeks = [int(t) for t in te_w if week_end[t] >= L][:a.n_weeks]
    if len(pilot_weeks) < a.n_weeks:
        log(f"WARNING: only {len(pilot_weeks)} test weeks have full L-day history (wanted {a.n_weeks}).")

    prior_weeks, prior_F = [], None
    if a.extend:
        import glob
        matches = sorted(glob.glob(str(HERE / f"emerald_pilot_Q{Qm}_result_*.npz")))
        if matches:
            d = np.load(matches[-1], allow_pickle=True)
            prior_weeks = [int(w) for w in d["weeks"]]
            prior_F = d["F_real"]
            if prior_weeks != pilot_weeks[:len(prior_weeks)]:
                log(f"WARNING: --extend found prior weeks {prior_weeks} that are NOT a prefix of the "
                    f"current target list {pilot_weeks[:len(prior_weeks)]} -- selection logic may have "
                    f"changed. Not extending; submitting all {len(pilot_weeks)} weeks fresh instead.", 1)
                prior_weeks, prior_F = [], None
            else:
                log(f"--extend: found {len(prior_weeks)} already-collected weeks in {matches[-1]} "
                    f"-- reusing them, only submitting the {len(pilot_weeks)-len(prior_weeks)} new weeks.", 1)
        else:
            log(f"--extend requested but no prior emerald_pilot_Q{Qm}_result_*.npz found -- submitting fresh.", 1)

    new_weeks = pilot_weeks[len(prior_weeks):]
    log(f"pilot weeks: {len(prior_weeks)} already collected, {len(new_weeks)} to submit now "
        f"(target total {len(pilot_weeks)})", 1)

    # live qubit-count check (same fix as every submission script this session)
    live_cap = None
    try:
        from qbraid.runtime import QbraidProvider
        live_device = QbraidProvider().get_device(DEVICE)
        live_cap = getattr(live_device, "num_qubits", None) or getattr(getattr(live_device, "profile", None), "num_qubits", None)
    except Exception as e:
        log(f"  WARNING: could not verify live qubit count ({type(e).__name__}: {e})", 1)
    if live_cap is not None and Qm > live_cap:
        log(f"ABORTING: Q={Qm} exceeds the LIVE device qubit count ({live_cap}).")
        return

    shots = a.shots if a.shots is not None else ED["shots"]
    cost = CB.device_cost(DEVICE, shots=shots, tasks=1) * len(new_weeks)
    log(f"PROJECTION: {len(new_weeks)} NEW weeks x 1 task x {shots} shots  ->  total ${cost:.2f}"
        + (f"  (+ {len(prior_weeks)} already paid for previously)" if prior_weeks else ""), 1)
    log(f"  WALL-TIME (rough, ~1-6 min/job incl. queue): ~{len(new_weeks)*1}-{len(new_weeks)*6} min "
        f"sequential for the {len(new_weeks)} new weeks (fully blocking, one at a time)", 1)

    if len(new_weeks) == 0:
        log("Nothing new to submit -- target already fully collected. Re-run without --n-weeks change, "
            "or raise --n-weeks to extend further.")
        return

    if not (a.submit and a.confirm):
        log("=" * 92)
        log("DRY RUN ONLY -- no network call made, nothing submitted, $0 spent.")
        log("  To actually submit: add both --submit --confirm")
        return

    log("=" * 92)
    log(f"SUBMITTING {len(new_weeks)} REAL PAID JOBS (Q={Qm}), total projected ${cost:.2f}.")

    F_new = []
    for i, t in enumerate(new_weeks):
        angles = real_week_angles(flat_std, week_end, t)
        qc = build_real_circuit(Qm, angles)
        from qiskit import transpile
        tqc = transpile(qc, basis_gates=IQM_BASIS + ["reset"], optimization_level=1)
        result, job_id = submit_and_wait(tqc, shots, a.poll_interval, a.timeout, f"week {t} ({i+1}/{len(new_weeks)})")
        if result is None:
            log(f"  week {t}: TIMED OUT -- stopping here, {len(F_new)}/{len(new_weeks)} new weeks completed.")
            break
        feats = correlator_features(result.data.get_counts(), Qm)
        F_new.append(feats)
        out_path = HERE / f"emerald_pilot_Q{Qm}_week{t}_{job_id.split('-')[-1]}.txt"
        out_path.write_text(str(result))
        log(f"  week {t}: COMPLETE, {len(feats)} features, raw result -> {out_path}", 1)

    if len(F_new) == 0 and not prior_weeks:
        log("Not enough completed weeks to fit anything -- stopping.")
        return

    done_new_weeks = new_weeks[:len(F_new)]
    done_weeks = prior_weeks + done_new_weeks
    F_real = np.vstack([prior_F, np.array(F_new)]) if (prior_F is not None and F_new) else \
             (prior_F if prior_F is not None else np.array(F_new))
    n_done = len(done_weeks)
    if n_done < 2:
        log("Not enough total completed weeks to fit anything -- stopping.")
        return
    y_true = state["st"]["rv_true"][done_weeks]

    # baseline Z-features for these same weeks (same forward-selected columns every weekly model uses)
    Z_pilot = state["Z"][done_weeks][:, state["sel"]]
    X_pilot = np.column_stack([Z_pilot, F_real])

    qrc_qlike, qrc_preds = loocv_ridge_qlike(X_pilot, y_true, alpha=float(qcfg.RIDGE_ALPHAS[len(qcfg.RIDGE_ALPHAS)//2]))

    # HAR recomputed on the SAME weeks, for a fair apples-to-apples number (not the full-sample 0.4540)
    rv = state["st"]["rv_true"]; rvq = None
    z = np.load(args.npz, allow_pickle=True)
    rv_full = np.asarray(z["rv_var"], float); rvq_full = np.asarray(z["rvq"], float); rva_full = np.asarray(z["rva"], float)
    tr_w = state["tr_w"]
    Xtr_har = np.column_stack([np.ones(tr_w.size), rv_full[tr_w-1], rvq_full[tr_w-1], rva_full[tr_w-1]])
    beta_har = _ols_fit(Xtr_har, rv_full[tr_w])
    Xpilot_har = np.column_stack([np.ones(n_done), rv_full[np.array(done_weeks)-1],
                                  rvq_full[np.array(done_weeks)-1], rva_full[np.array(done_weeks)-1]])
    har_preds = np.clip(Xpilot_har @ beta_har, 1e-12, None)
    har_qlike_pilot = qlike(y_true, har_preds)
    pers_preds = rv_full[np.array(done_weeks) - 1]
    pers_qlike_pilot = qlike(y_true, pers_preds)

    log("=" * 92)
    log(f"PILOT RESULT (n={n_done} real weeks, Q={Qm}, LOOCV -- NOT statistically powered, feasibility only):")
    log(f"  QRC (real hardware, LOOCV)  QLIKE = {qrc_qlike:.4f}", 1)
    log(f"  HAR-weekly (same {n_done} weeks) QLIKE = {har_qlike_pilot:.4f}", 1)
    log(f"  persistence (same {n_done} weeks) QLIKE = {pers_qlike_pilot:.4f}", 1)
    log(f"  (full-sample bars for reference: HAR {bars['HAR']:.4f}, ESN {bars['ESN']:.4f}, "
        f"persistence {bars['persistence']:.4f} -- NOT the same weeks, not directly comparable to the above)", 1)

    out_path = HERE / f"emerald_pilot_Q{Qm}_result_{run_id}.npz"
    np.savez(out_path, weeks=np.array(done_weeks), F_real=F_real, y_true=y_true,
             qrc_preds=qrc_preds, har_preds=har_preds, pers_preds=pers_preds,
             qrc_qlike=qrc_qlike, har_qlike=har_qlike_pilot, pers_qlike=pers_qlike_pilot)
    log(f"saved full pilot result -> {out_path}")
    CB.log_job(__file__, run_id, DEVICE, f"forecast_pilot_Q{Qm}", "done")


if __name__ == "__main__":
    main()
