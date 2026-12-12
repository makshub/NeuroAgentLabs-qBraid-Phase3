#!/usr/bin/env python3
"""
cloud_runs/iqm_emerald_frontier_sweep.py
==========================================
IQM Emerald (54q) FRONTIER SWEEP -- free, local, no-spend. Direct mirror of
local_rigetti_discovery_frontier.py: maps the largest hardware-viable reservoir size Q across
coupling topology (all-to-all / ring / nearest-neighbor) x window length L x Trotter order,
using Emerald's real published 2q error (0.005, captured by iqm_emerald_discovery_probe.py's
D0 run into logs/calibration/iqm.json).

WHY THIS SCRIPT --------------------------------------------------------------------------
iqm_emerald_discovery_probe.py just showed the locked all-to-all/L=22/Trotter=2 cell is dead
on Emerald too (est.fid 4.0e-37 at the SMALLEST tested size, Q=20) -- the same depth wall that
killed the naive config on Rigetti. Halving the error rate (0.005 vs 0.009) does not rescue an
all-to-all circuit whose 2q-gate count grows quadratically with Q; the exponent is still far
too large. This sweep applies the SAME fix that worked on Rigetti: sparsify coupling, shorten
the window, drop Trotter order, and find where the real frontier sits -- this time against a
HARD 54-qubit ceiling rather than a fidelity-only ceiling, since Emerald cannot exceed 54
qubits in a single task regardless of projected survival.

ANCHORING: CB.IQM_EMERALD_DISCOVERY["sweep"] (sizes/L/trotter/coupling/fid_floor), config 1.2.16.
2q error read via CB.device_2q_error -- MEASURED if the D0 probe's calibration file has it,
else the PUBLISHED 0.005 (cited GA announcement). No behaviour change to the D0 probe.

version: 1.1.1
CHANGELOG
  1.1.1  (2026-07-13) initial: adapted from local_rigetti_discovery_frontier.py -- same grid
         sweep pattern (coupling x L x Trotter x size), same frontier-reporting format, capped
         at Emerald's real 54-qubit ceiling (sizes list stops at 54, not projected past it like
         the Rigetti sweep's speculative push to 102 -- there is nothing to find past a hard
         device limit). Reuses qrc_circuit.build_perforecast_circuit unchanged.

ONE-LINE RUN:
  python cloud_runs/iqm_emerald_frontier_sweep.py
FAST (1-step transpile scaled by L, for a quick read):
  python cloud_runs/iqm_emerald_frontier_sweep.py --quick
"""
from __future__ import annotations

import sys
import time
import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in ("config", "reservoir", "experiments"):
    sys.path.insert(0, str(ROOT / p))
import config_baseline_db as CB          # noqa: E402
import qrc_circuit as C                  # noqa: E402  SAME builder as every other probe -- no new circuit code

import warnings as _warnings
import logging as _logging
_warnings.filterwarnings("ignore")
for _n in ("qbraid", "qiskit", "qiskit_qasm3_import", "botocore", "boto3", "urllib3", "braket"):
    _logging.getLogger(_n).setLevel(_logging.ERROR)

__version__ = "1.1.1"

D       = 2
G       = CB.G_DEFAULT
J       = CB.ISING["J"]
N_INPUT = CB.N_INPUT
ED      = CB.IQM_EMERALD_DISCOVERY
DEVICE  = ED["device_id"]
SW      = ED["sweep"]
IQM_BASIS = ["rz", "rx", "ry", "cz"]


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


def _build_window_angles(Q, n_steps):
    rng = np.random.default_rng(0)
    return np.clip(rng.normal(0.5, 0.15, n_steps), 0.0, 1.0)


def transpiled_2q(Q, coupling, Lwin, trotter, quick=False):
    """Build + transpile the reservoir circuit at (Q, coupling, L, Trotter); return 2q-gate count.
    Same basis-only transpile (no coupling_map routing constraint) as every other probe in this
    project -- this measures the RESERVOIR's own logical interaction graph cost, not physical
    routing overhead on Emerald's real square lattice (a separate, still-open caveat noted in
    config_baseline_db.IQM_EMERALD_DISCOVERY)."""
    from qiskit import transpile
    steps = 1 if quick else Lwin
    angles = _build_window_angles(Q, steps)
    qc = C.build_perforecast_circuit(D, N_INPUT, Q - N_INPUT, J, G, 0.30, trotter,
                                     angles, coupling=coupling, measure=True)
    tqc = transpile(qc, basis_gates=IQM_BASIS + ["reset"], optimization_level=1)
    two_q = sum(v for k, v in tqc.count_ops().items() if k in ("cz", "cx", "ecr"))
    if quick:
        two_q = two_q * Lwin
    return int(two_q)


def main():
    ap = argparse.ArgumentParser(description="IQM Emerald frontier sweep (free, local)")
    ap.add_argument("--quick", action="store_true", help="1-step transpile scaled by L (fast)")
    a = ap.parse_args()

    run_id = CB.new_run_id()
    t0 = time.time()
    err, src = CB.device_2q_error(DEVICE)
    floor = SW["fid_floor"]

    log("=" * 92)
    log(f"IQM EMERALD FRONTIER SWEEP  v{__version__}   run={run_id}   device={CB.device_tag(DEVICE)}")
    log("=" * 92)
    log(f"  grid: coupling={SW['coupling']}  L={SW['L']}  trotter={SW['trotter']}  sizes={SW['sizes']}")
    log(f"  2q error = {err}  ({src})   survival floor = {floor}   est.fid = (1-err)^(2q count)")
    log(f"    XAI> same fix that worked on Rigetti: sparsify coupling / shorten L / drop Trotter order "
        f"to beat the depth wall. HARD CAP here is 54 qubits (real device limit) -- sizes list stops "
        f"there; there is no frontier to find past a physical ceiling.")

    rows = []   # (coupling, L, trotter, max_viable_Q, two_q_at_maxQ, fid_at_maxQ)
    for coupling in SW["coupling"]:
        for Lwin in SW["L"]:
            for trotter in SW["trotter"]:
                best = (None, None, None)
                for Q in SW["sizes"]:
                    two_q = transpiled_2q(Q, coupling, Lwin, trotter, quick=a.quick)
                    fid = (1.0 - err) ** two_q
                    if fid >= floor:
                        best = (Q, two_q, fid)
                    else:
                        break   # fidelity only decreases with Q for a fixed (coupling,L,trotter)
                rows.append((coupling, Lwin, trotter, *best))

    log("FRONTIER (largest hardware-viable Q per coupling x L x Trotter, capped at 54 qubits):")
    log("  coupling   L trot | max viable Q  2q@thatQ       fid")
    for coupling, Lwin, trotter, Q, two_q, fid in rows:
        if Q is None:
            log(f"  {coupling:>9s} {Lwin:3d} {trotter:4d} |         none         -         -")
        else:
            log(f"  {coupling:>9s} {Lwin:3d} {trotter:4d} | {Q:12d} {two_q:9d}   {fid:.1e}")

    viable = [r for r in rows if r[3] is not None]
    log("=" * 92)
    if viable:
        best_row = max(viable, key=lambda r: r[3])
        coupling, Lwin, trotter, Q, two_q, fid = best_row
        log(f"  largest viable reservoir: Q={Q} at coupling={coupling}, L={Lwin}, Trotter={trotter} "
            f"(2q={two_q}, fid~{fid:.1e})")
        if Q >= 54:
            log(f"    XAI> hit the HARD 54-qubit ceiling before the noise floor -- a single Q=54 reservoir "
                f"may cover the whole chip in one task, no modular packing needed on this device.")
        else:
            log(f"    XAI> this is a feasibility map, not a forecast. Forecast-test this config next "
                f"(same as the Rigetti nn/L5/T1 retest) to confirm it still beats HAR before any real spend.")
    else:
        log("  NO viable configuration found across the whole grid -- every combination fails the floor.")
    log(f"DONE in {time.time()-t0:.1f}s  (local, free; logged -> logs_summary.csv)")
    CB.log_job(__file__, run_id, DEVICE, "frontier_sweep", "done")


if __name__ == "__main__":
    main()
