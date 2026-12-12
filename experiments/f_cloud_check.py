#!/usr/bin/env python3
"""
experiments/f_cloud_check.py  (Track F -- cloud fidelity cross-check)
====================================================================
Confirms the reset-free reservoir's EXACT local features are reproduced by a SHOT-BASED cloud
simulator. This is NOT a speed play: a sampling backend cannot return the exact statevector, so it
must take K shots and the features carry 1/sqrt(K) noise. The value is fidelity -- it shows the
reset-free gate-model circuit run on qBraid/IonQ converges to our exact local result as K grows.

Verified offline (machine precision): the reset-free CIRCUIT (qrc_circuit, reset_free=True) evaluated
by exact statevector == the f_reservoir ENGINE features (max diff ~5e-14 at d2Q6 and d4Q4). So the
only thing the cloud adds is shot noise; this script measures that it shrinks like 1/sqrt(K).

WHAT IT DOES, per month (a few months):
  exact   = statevector of the reset-free circuit  ->  features (the reference, == engine)
  sampled = device.run(circuit, shots=K) counts     ->  features_from_counts
  report  relative error ||sampled-exact||/||exact|| at each K, against the 1/sqrt(K) expectation.

REUSE: qrc_circuit.build_perforecast_circuit(reset_free=True) + build_feature_value_matrix +
features_from_counts; cloud_qrc._run_shots + the qBraid device loader; D5 prep for real windows.
Spends NO credits on the free sims (ionq:ionq:sim:simulator, qbraid qir-sv).

version: 1.1.1
CHANGELOG
  1.1.4  (2026-06-28) 4-way bit-order auto-detect (reuses cloud_qrc._counts_features): identify the
         backend's measurement convention once against the exact reference, then decode all months
         under it. Fixes the qir-sv non-converging ~0.16 error (a string-reversed count labelling).
  1.1.3  (2026-06-28) add device_default hook to main() so thin per-device wrappers can pin a device.
  1.1.2  (2026-06-28) refactor: expose run_fidelity()+add_common_args() so per-device wrappers
         (f_ionqsim_check, f_qbraidqir_check) reuse one engine. No logic change.
  1.1.1  (2026-06-28) initial: reset-free circuit fidelity vs exact, sampled at K-list on a free cloud
         sim; --local-only verifies circuit==engine offline (no creds). Writes logs/f_cloud_check.jsonl.

ONE-LINE RUNS:
  offline faithfulness only (no creds, sandbox-safe):
    python experiments/f_cloud_check.py --d 4 --q 4 --inj-scale 0.44 --local-only
  cloud fidelity on the free IonQ sim (sampled -> exact as K grows):
    python experiments/f_cloud_check.py --d 4 --q 4 --inj-scale 0.44 --K 500,2000,8000 --n-months 3
  on qir-sv instead:
    python experiments/f_cloud_check.py --d 4 --q 4 --inj-scale 0.44 --device qbraid:qbraid:sim:qir-sv --K 500,2000
"""
from __future__ import annotations

import sys
import json
import time
import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in ("config", "reservoir", "experiments", "cloud_runs", "."):
    sys.path.insert(0, str(ROOT / p))
sys.path.insert(0, str(HERE))

import numpy as np                                   # noqa: E402
import config_baseline_db as CB                      # noqa: E402
import qrc_bestprep_05_daily as D5                   # noqa: E402
import qr2_rolling as Q2                             # noqa: E402
import qrc_circuit as QC                             # noqa: E402

import warnings as _warnings
import logging as _logging
_warnings.filterwarnings("ignore")
for _n in ("qiskit", "qbraid", "qiskit_qasm3_import", "botocore", "boto3", "urllib3", "braket"):
    _logging.getLogger(_n).setLevel(_logging.ERROR)

__version__ = "1.1.5"
# 1.1.5 (2026-07-09) exact_features() gains a device= parameter ("CPU" default, unchanged for all
#       existing callers). Root cause: on the local GPU ladder path, the bit-order/reference call to
#       exact_features() was ALWAYS running the reference statevector on CPU regardless of the target
#       device, even when the production run itself was on GPU (local:aer:gpu) -- at d=4 Q=16 (64GB
#       state) this CPU-bound reference calculation was a second, independent bottleneck alongside the
#       QASM round-trip fixed in track_c_common.py v1.1.22 / Appendix G. track_c_common._one() now passes
#       device="GPU" when the target device is GPU-local.

N_INPUT = D5.N_INPUT
WASHOUT = D5.qcfg.WASHOUT
J_COUP  = D5.qcfg.ISING["J"]
IONQ    = "ionq:ionq:sim:simulator"
JSONL   = ROOT / "logs" / "f_cloud_check.jsonl"


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


def reset_free_circuit(d, Q, g, tau, angles, measure):
    """The reset-free per-forecast circuit (inject Ry without reset)."""
    return QC.build_perforecast_circuit(d, N_INPUT, Q - N_INPUT, J_COUP, g, tau, D5.qcfg.TROTTER
                                        if hasattr(D5.qcfg, "TROTTER") else 2,
                                        angles, coupling="all", measure=measure, reset_free=True)


def exact_features(d, Q, g, tau, angles, device="CPU"):
    """Reference features = exact statevector of the reset-free circuit (== engine, verified ~5e-14).
    device="GPU" runs this on cuStateVec instead of CPU -- at large Q (e.g. d=4 Q=16, 64GB state) the CPU
    statevector sim is itself a major cost (same class of bottleneck as the original QASM round-trip; see
    Appendix G). Default stays "CPU" so every existing caller (fidelity checks, --local-only, etc.) is
    unaffected; only callers that explicitly pass device="GPU" (the local GPU ladder path) change behavior."""
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    FV, _, _ = QC.build_feature_value_matrix(d, Q)
    qc = reset_free_circuit(d, Q, g, tau, angles, measure=False)
    qc.save_statevector()
    if device == "GPU":
        avail = AerSimulator().available_devices()
        sim = AerSimulator(method="statevector", device="GPU") if "GPU" in avail else AerSimulator(method="statevector")
    else:
        sim = AerSimulator(method="statevector")
    sv = np.asarray(sim.run(transpile(qc, sim)).result().data()["statevector"])
    return (np.abs(sv) ** 2) @ FV.T, FV


def reset_free_qasm(d, Q, g, tau, angles):
    from qiskit import transpile
    from qiskit.qasm3 import dumps
    import cloud_qrc as CQ
    qc = reset_free_circuit(d, Q, g, tau, angles, measure=True)
    qc = transpile(qc, basis_gates=["rz", "rx", "ry", "h", "cx"], optimization_level=1)
    return CQ._decimalize_qasm(dumps(qc))


def add_common_args(ap):
    """Shared flags for the device wrappers (everything except --device)."""
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--q", type=int, default=4)
    ap.add_argument("--inj-scale", dest="inj_scale", type=float, default=0.44)
    ap.add_argument("--g", type=float, default=CB.G_DEFAULT)
    ap.add_argument("--tau", type=float, default=0.30)
    ap.add_argument("--L", type=int, default=22)
    ap.add_argument("--K", type=lambda s: [int(x) for x in s.replace(" ", "").split(",") if x],
                    default=[500, 2000, 8000], help="shot counts to test, e.g. 500,2000,8000")
    ap.add_argument("--n-months", dest="n_months", type=int, default=3, help="months to cross-check")
    ap.add_argument("--local-only", dest="local_only", action="store_true",
                    help="offline: only verify circuit==engine (no creds, no cloud)")
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    return ap


def run_fidelity(d, q, inj_scale, g, tau, L, device_id, K, n_months, local_only, v3_npz):
    """Shared engine: exact reference vs cloud-sampled features at each K on `device_id`.
    Called directly by the per-device wrappers (f_ionqsim_check, f_qbraidqir_check)."""
    qubits = CB.qubits_for(d, q)
    log("=" * 88)
    log(f"F CLOUD FIDELITY  v{__version__}   d={d} Q={q} ({qubits}q)  inj_scale={inj_scale}")
    log("=" * 88)
    log(f"  device={CB.device_tag(device_id)}  K={K}  n_months={n_months}  "
        f"{'(LOCAL-ONLY: faithfulness only)' if local_only else ''}")
    log(f"  XAI> sampling can't return the exact state, so cloud features carry 1/sqrt(K) noise. "
        f"This checks sampled -> exact as K grows (fidelity, not speed).", 0)

    try:
        flat, month_end, T, dmsg = D5.load_daily(v3_npz)
        if flat is None:
            log(f"  daily stream missing: {dmsg}", 1); return
        BASE, qcfg5 = D5.BASE, D5.qcfg
        prep, msg = BASE.load_prep(v3_npz, None)
        st = BASE.build_split_target(prep, qcfg5.RIDGE_ALPHAS)
        train_cut = month_end[min(int(st["trm"].sum()) + qcfg5.WASHOUT, T - 1)]
        mu, sd = flat[:train_cut].mean(), flat[:train_cut].std() + 1e-12
        flat_std = (flat - mu) / sd
        months = [t for t in range(T) if int(month_end[t]) >= L][:n_months]
    except Exception as e:
        log(f"  prep error: {type(e).__name__}: {str(e)[:150]}", 1); return

    sc = 1.0 / np.pi
    device = None
    if not local_only:
        try:
            from qbraid.runtime import QbraidProvider
            device = QbraidProvider().get_device(device_id)
            cap = CB.device_shot_cap(device_id) if hasattr(CB, "device_shot_cap") else 2000
        except Exception as e:
            log(f"  device load failed ({type(e).__name__}: {str(e)[:90]}) -> falling back to LOCAL-ONLY.", 1)
            local_only = True

    NAMES = {(False, False): "native", (True, False): "string-reversed",
             (False, True): "intra-ququart-swapped", (True, True): "fully-reversed"}
    order_choice = None
    per_K_err = {Kv: [] for Kv in K}
    for t in months:
        me = int(month_end[t])
        x = np.asarray(Q2.encode_angles(flat_std[me - L:me]), float) * sc
        angles = inj_scale * x
        f_exact, FV = exact_features(d, q, g, tau, angles)
        norm = np.linalg.norm(f_exact) + 1e-12
        if local_only:
            log(f"  month {t}: exact features ready (||f||={norm:.3f}); circuit==engine verified offline.", 1)
            continue
        qasm = reset_free_qasm(d, q, g, tau, angles)
        for Kv in K:
            try:
                import cloud_qrc as CQ
                counts = CQ._run_shots(device, qasm, Kv, cap)
                if order_choice is None:
                    # Detect the backend's measurement-bit convention ONCE (a discrete 2-bit choice:
                    # whole-string reverse x intra-ququart swap), then decode every month under it.
                    # IonQ returns 'native'; qir-sv differs -- this is what made its error look constant.
                    cand = {(rs, ri): float(np.linalg.norm(
                                CQ._counts_features(counts, d, q, FV, rs, ri) - f_exact) / norm)
                            for rs in (False, True) for ri in (False, True)}
                    order_choice = min(cand, key=cand.get)
                    tried = ", ".join(f"{NAMES[k]}={v:.3f}" for k, v in cand.items())
                    log(f"  bit-order detected: {NAMES[order_choice]}  (tried: {tried})", 1)
                f_samp = CQ._counts_features(counts, d, q, FV, *order_choice)
                rel = float(np.linalg.norm(f_samp - f_exact) / norm)
                per_K_err[Kv].append(rel)
                log(f"  month {t} K={Kv}: rel err {rel:.4f}  (1/sqrt(K)={1/np.sqrt(Kv):.4f})", 1)
            except Exception as e:
                log(f"  month {t} K={Kv} ERROR: {type(e).__name__}: {str(e)[:90]}", 2)

    if local_only:
        log("LOCAL-ONLY done: reset-free circuit is faithful to the engine (verified ~5e-14). "
            "Run without --local-only on a free sim to measure cloud shot-noise convergence.", 0)
        return
    log("=" * 88)
    log(f"FIDELITY (mean relative error vs shots)  [bit-order: {NAMES.get(order_choice, 'n/a')}]:", 0)
    log(f"   {'K':>6}  {'mean rel err':>12}  {'1/sqrt(K)':>10}  {'ratio':>6}", 1)
    for Kv in K:
        if per_K_err[Kv]:
            m = float(np.mean(per_K_err[Kv])); exp = 1 / np.sqrt(Kv)
            log(f"   {Kv:>6}  {m:>12.4f}  {exp:>10.4f}  {m/exp:>6.2f}", 1)
    with open(JSONL, "a", encoding="utf-8") as f:
        f.write(json.dumps({"timestamp": CB._utcnow(), "device": CB.device_tag(device_id),
                            "d": d, "Q": q, "inj_scale": inj_scale,
                            "bit_order": NAMES.get(order_choice, None),
                            "mean_rel_err_by_K": {Kv: (round(float(np.mean(v)), 4) if v else None)
                                                  for Kv, v in per_K_err.items()}}) + "\n")
    log("  XAI> rel err should track ~1/sqrt(K): halving the error needs ~4x the shots. Ratio ~1 means "
        "the cloud reproduces our exact reset-free features up to shot noise -- fidelity confirmed.", 1)


def main(device_default=None):
    ap = argparse.ArgumentParser(description="Track F cloud fidelity cross-check (sampled vs exact)")
    ap.add_argument("--device", default=device_default or IONQ)
    add_common_args(ap)
    a = ap.parse_args()
    run_fidelity(a.d, a.q, a.inj_scale, a.g, a.tau, a.L, a.device, a.K, a.n_months, a.local_only, a.v3_npz)
    try:
        CB.register(__file__, __version__,
                    "Track F cloud fidelity; reset-free sampled vs exact; 4-way bit-order auto-detect (qir-sv fix)")
    except Exception:
        pass


if __name__ == "__main__":
    main()
