#!/usr/bin/env python3
"""
experiments/iqm_emerald_shots_diagnostic.py
==========================================
Sharper, cheaper question than another multi-week pilot: is the pairwise <Z_i Z_j> signal
genuinely absent, or just buried under 200-shot noise? Re-runs the SAME real week already used
in the 10-week pilot (weeks[0] from the saved emerald_pilot_Q*_result_*.npz files, so this is a
direct before/after on identical data), at 2000 shots instead of 200. Shot-noise floor drops from
1/sqrt(200)=0.071 to 1/sqrt(2000)=0.022 -- four times more room for real structure to show above
the floor, if it's there.

WHY THIS INSTEAD OF MORE PILOT WEEKS: the re-analysis just showed the 10-week LOOCV regression is
statistically underpowered -- every feature-set variant collapsed to the identical QLIKE at
maximum regularization, meaning it can't currently distinguish signal from no-signal at all. More
weeks at 200 shots each would repeat that same underpowered test, just bigger. This asks a
narrower, answerable physics question instead: does more shots at ONE week reveal real pairwise
structure, using the exact diagnostic (magnitude vs shot-noise floor) that had genuine
statistical power last time (hundreds of correlator values, not 10 regression samples).

REUSES (no new circuit logic, no new encoding): real_week_angles / build_real_circuit /
correlator_features / is_terminal / the exact submission safety architecture from
iqm_emerald_forecast_pilot.py -- only the shot count and week-selection (reuse week 0, don't
pick new weeks) differ.

version: 1.0.0
CHANGELOG
  1.0.0  (2026-07-13) initial: 2000-shot single-week correlator diagnostic for Q34 and Q50,
         direct before/after comparison against the already-saved 200-shot features for the
         identical week, plus a comparison figure.

COMMANDS
  dry run first (safe, $0):
    python experiments/iqm_emerald_shots_diagnostic.py --module-size 34
    python experiments/iqm_emerald_shots_diagnostic.py --module-size 50

  real submission (~$350 each, ~$700 total):
    python experiments/iqm_emerald_shots_diagnostic.py --module-size 34 --submit --confirm
    python experiments/iqm_emerald_shots_diagnostic.py --module-size 50 --submit --confirm
"""
from __future__ import annotations

import sys
import time
import glob
import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in ("config", "reservoir", "experiments", "cloud_runs"):
    sys.path.insert(0, str(ROOT / p))

import config_baseline_db as CB          # noqa: E402
import qrc_circuit as C                  # noqa: E402
import qr2_rolling as Q2                 # noqa: E402
import qrc_config as qcfg                # noqa: E402
import weekly_qrc_daily_v4 as WK         # noqa: E402

import warnings as _warnings
import logging as _logging
_warnings.filterwarnings("ignore")
for _n in ("qbraid", "qiskit", "qiskit_qasm3_import", "botocore", "boto3", "urllib3", "braket"):
    _logging.getLogger(_n).setLevel(_logging.ERROR)

__version__ = "1.0.0"

D          = 2
G          = CB.G_DEFAULT
TAU        = 0.30
TROTTER    = 1
COUPLING   = "ring"
L          = 5
J          = CB.ISING["J"]
N_INPUT    = qcfg.N_INPUT
ED         = CB.IQM_EMERALD_DISCOVERY
DEVICE     = ED["device_id"]
IQM_BASIS  = ["rz", "rx", "ry", "cz"]
SHOTS_NEW  = 2000
SHOTS_OLD  = 200


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


def is_terminal(status):
    s = str(status).upper()
    return any(term in s for term in ("COMPLETED", "DONE", "FAILED", "CANCELLED", "ERROR"))


def correlator_features(counts, Q):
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
    window = flat_std[int(week_end[t]) - L: int(week_end[t])]
    return Q2.encode_angles(window) * (1.0 / np.pi)


def build_real_circuit(Q_module, angles):
    return C.build_perforecast_circuit(D, N_INPUT, Q_module - N_INPUT, J, G, TAU, TROTTER,
                                       angles, coupling=COUPLING, measure=True)


def find_pilot_week(Qsize):
    """Reuse the EXACT same week the 10-week pilot already used (weeks[0]) -- direct before/after,
    not a new random pick."""
    matches = sorted(glob.glob(str(HERE / f"emerald_pilot_Q{Qsize}_result_*.npz")))
    if not matches:
        raise FileNotFoundError(f"no emerald_pilot_Q{Qsize}_result_*.npz found -- run the pilot first")
    d = np.load(matches[-1], allow_pickle=True)
    return int(d["weeks"][0]), d["F_real"][0]


class _A:
    npz = "data/processed/sp500_clean_v4.npz"
    train_frac = 0.735
    washout = 50
    target = "rv_var"
    wall_csv = str(HERE / "weekly_wall_v4.csv")


def diagnostic(feats, Q, shots):
    n_z = Q
    z = feats[:n_z]
    zz = feats[n_z:]
    floor = 1.0 / np.sqrt(shots)
    return {
        "shots": shots, "floor": floor,
        "z_mean_abs": float(np.mean(np.abs(z))), "z_std": float(np.std(z)),
        "zz_mean_abs": float(np.mean(np.abs(zz))), "zz_std": float(np.std(zz)),
    }


def main():
    ap = argparse.ArgumentParser(description="Single-week, high-shot correlator diagnostic")
    ap.add_argument("--module-size", type=int, required=True, choices=[34, 50])
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--poll-interval", type=int, default=20)
    ap.add_argument("--timeout", type=int, default=7200)
    a = ap.parse_args()
    Qm = a.module_size

    run_id = CB.new_run_id()
    log("=" * 92)
    log(f"IQM EMERALD SHOTS DIAGNOSTIC  v{__version__}   run={run_id}   Q={Qm}   device={CB.device_tag(DEVICE)}")
    log("=" * 92)

    week, old_feats = find_pilot_week(Qm)
    log(f"reusing week {week} from the existing {SHOTS_OLD}-shot pilot (same week, direct before/after)", 1)

    old_diag = diagnostic(old_feats, Qm, SHOTS_OLD)
    log(f"  BEFORE ({SHOTS_OLD} shots, floor={old_diag['floor']:.4f}): "
        f"mean|Z|={old_diag['z_mean_abs']:.4f} std(Z)={old_diag['z_std']:.4f}  "
        f"mean|ZZ|={old_diag['zz_mean_abs']:.4f} std(ZZ)={old_diag['zz_std']:.4f}", 1)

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

    cost = CB.device_cost(DEVICE, shots=SHOTS_NEW, tasks=1)
    log(f"PROJECTION: 1 task x {SHOTS_NEW} shots  ->  ${cost:.2f}", 1)

    if not (a.submit and a.confirm):
        log("=" * 92)
        log("DRY RUN ONLY -- no network call made, nothing submitted, $0 spent.")
        log("  To actually submit: add both --submit --confirm")
        return

    args = _A()
    state = WK.prepare_state(args)
    angles = real_week_angles(state["flat_std"], state["week_end"], week)
    qc = build_real_circuit(Qm, angles)
    from qiskit import transpile
    tqc = transpile(qc, basis_gates=IQM_BASIS + ["reset"], optimization_level=1)

    log("=" * 92)
    log(f"SUBMITTING: week {week}, Q={Qm}, {SHOTS_NEW} shots, projected ${cost:.2f}.")
    from qbraid.runtime import QbraidProvider
    device = QbraidProvider().get_device(DEVICE)
    job = device.run(tqc, shots=SHOTS_NEW)
    job_id = getattr(job, "id", None)
    log(f"  job submitted: {job_id}", 1)

    t0 = time.time(); last_status = None
    while True:
        status = job.status()
        if str(status).upper() != str(last_status).upper():
            log(f"  status: {status}  (elapsed {time.time()-t0:.0f}s)", 1)
            last_status = status
        if is_terminal(status):
            break
        if time.time() - t0 > a.timeout:
            log(f"  TIMEOUT, still '{status}'. Retrieve later: "
                f"python cloud_runs/iqm_emerald_poll.py --job-id {job_id}")
            return
        time.sleep(a.poll_interval)

    result = job.result()
    new_feats = correlator_features(result.data.get_counts(), Qm)
    new_diag = diagnostic(new_feats, Qm, SHOTS_NEW)

    out_path = HERE / f"emerald_shots_diag_Q{Qm}_week{week}_{job_id.split('-')[-1]}.txt"
    out_path.write_text(str(result))

    log("=" * 92)
    log(f"BEFORE/AFTER, week {week}, Q={Qm}:")
    log(f"  {SHOTS_OLD:5d} shots (floor {old_diag['floor']:.4f}): "
        f"mean|Z|={old_diag['z_mean_abs']:.4f}  mean|ZZ|={old_diag['zz_mean_abs']:.4f}  "
        f"std(ZZ)={old_diag['zz_std']:.4f}", 1)
    log(f"  {SHOTS_NEW:5d} shots (floor {new_diag['floor']:.4f}): "
        f"mean|Z|={new_diag['z_mean_abs']:.4f}  mean|ZZ|={new_diag['zz_mean_abs']:.4f}  "
        f"std(ZZ)={new_diag['zz_std']:.4f}", 1)
    zz_above_floor = new_diag["zz_std"] > new_diag["floor"] * 1.15   # >15% above floor = real margin
    log(f"  -> pairwise ZZ at 2000 shots is "
        f"{'ABOVE the noise floor with real margin' if zz_above_floor else 'STILL AT/NEAR the noise floor'} "
        f"-> {'real structure present, buried at 200 shots' if zz_above_floor else 'genuinely weak/absent, not a shot-count artifact'}")

    out_npz = HERE / f"emerald_shots_diag_Q{Qm}_{run_id}.npz"
    np.savez(out_npz, week=week, old_feats=old_feats, new_feats=new_feats,
             old_diag=old_diag, new_diag=new_diag)
    log(f"saved -> {out_npz}")
    CB.log_job(__file__, run_id, DEVICE, f"shots_diagnostic_Q{Qm}", "done")


if __name__ == "__main__":
    main()
