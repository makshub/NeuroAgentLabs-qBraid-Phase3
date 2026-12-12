#!/usr/bin/env python3
"""
cloud_runs/local_rigetti_discovery_frontier.py
==============================================
Rigetti Cepheus DISCOVERY -- the hardware-viable-FRONTIER sweep. LOCAL, FREE, no creds, no cloud:
it only builds and transpiles circuits, so it can run anywhere. It maps the envelope of reservoirs
whose projected circuit fidelity clears a usable floor, across the three levers that cut depth:
interaction topology (all-to-all vs ring vs nearest-neighbour), window length L, and Trotter order.

WHY (paper-facing -- keep for the manuscript) --------------------------------------------------
The companion D0+D1 probe (rigetti_discovery_d0_probe.py) established that the locked all-to-all,
L=22 reservoir is a SIMULATION-REGIME architecture for gate hardware: its two-qubit-gate count grows
as Q(Q-1)/2 x L x Trotter and reaches ~16,700 by twenty qubits, so at a realistic 2q error the
circuit does not survive (the decoherence-limited regime in which Yasuda et al. (2023), arXiv:
2310.06706, found their 120-qubit forecast collapsed). This sweep turns that wall into a MAP: for
each (coupling, L, Trotter, Q) it reports the transpiled 2q count and a survival estimate, and finds
the largest Q per lever-setting that clears the fidelity floor -- the hardware-viable frontier. A
sparser interaction graph is the primary lever: ring/NN coupling has O(Q) edges, not O(Q^2), cutting
the 2q count by ~Q-fold. The reservoir Hamiltonian for these topologies is wired IDENTICALLY in the
engine (qudit_engine.coupling_pairs) and the circuit (qrc_circuit v1.1.2), so any viable frontier
point can then be FORECAST-tested for real (engine --coupling) -- this sweep answers "is it
hardware-feasible?", and the forecast re-test answers "does the sparse variant still beat HAR?".

ANCHORING (single source of truth = config_baseline_db) ----------------------------------------
  sweep grid (sizes/L/trotter/coupling/fid_floor) : CB.RIGETTI_DISCOVERY["sweep"]
  device + 2q error (MEASURED if D0 ran, else flagged assumption) : CB.device_2q_error(DEVICE)
  reservoir params (reset-based daily-stream)     : CB.N_INPUT, CB.G_DEFAULT, CB.ISING
  logging (run summary + device tag)              : CB.new_run_id / log_run_summary / device_tag
This sweep is honest about its inputs: it prints whether the 2q error is "measured" (from D0) or
"assumed", and labels every fidelity a projection accordingly.

version: 1.1.1
CHANGELOG
  1.1.1  (2026-06-26) initial: transpile-only frontier map over coupling x L x Trotter x Q, reading
         the MEASURED 2q error from config when D0 has run; reports the largest viable Q per setting.

ONE-LINE RUN (local, free; run D0 first so the 2q error is real, not assumed):
  python cloud_runs/local_rigetti_discovery_frontier.py
QUICK (transpile 1 step and scale by L -- fast):
  python cloud_runs/local_rigetti_discovery_frontier.py --quick
OVERRIDE the floor:
  python cloud_runs/local_rigetti_discovery_frontier.py --floor 0.02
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
import config_baseline_db as CB          # noqa: E402  single source of truth
import qrc_circuit as C                  # noqa: E402  build_perforecast_circuit (coupling-aware, v1.1.2+)

import warnings as _warnings
import logging as _logging
_warnings.filterwarnings("ignore")
for _n in ("qiskit", "qiskit_qasm3_import"):
    _logging.getLogger(_n).setLevel(_logging.ERROR)

__version__ = "1.1.1"

D          = 2
G          = CB.G_DEFAULT
TAU        = 0.30
J          = CB.ISING["J"]
N_INPUT    = CB.N_INPUT
RD         = CB.RIGETTI_DISCOVERY
DEVICE     = RD["device_id"]
SW         = RD["sweep"]
RIGETTI_BASIS = ["rz", "rx", "cz"]


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


def transpiled_2q(Q, coupling, Lwin, trotter, quick=False):
    """Transpiled two-qubit-gate count for one (Q, coupling, L, Trotter) circuit on the Rigetti basis.
    quick: transpile ONE step and scale by L (2q count is ~linear in L)."""
    from qiskit import transpile
    steps = 1 if quick else Lwin
    angles = np.clip(np.random.default_rng(0).normal(0.5, 0.15, steps), 0.0, 1.0)
    qc = C.build_perforecast_circuit(D, N_INPUT, Q - N_INPUT, J, G, TAU, trotter,
                                     angles, coupling=coupling, measure=True)
    t = transpile(qc, basis_gates=RIGETTI_BASIS + ["reset"], optimization_level=1)
    two_q = sum(v for k, v in t.count_ops().items() if k in ("cz", "cx", "ecr"))
    return two_q * Lwin if quick else two_q


def main():
    ap = argparse.ArgumentParser(description="Rigetti hardware-viable-frontier sweep (local, free)")
    ap.add_argument("--quick", action="store_true", help="transpile 1 step and scale by L (fast)")
    ap.add_argument("--floor", type=float, default=None, help="override the survival floor")
    a = ap.parse_args()

    run_id = CB.new_run_id()
    t0 = time.time()
    err, src = CB.device_2q_error(DEVICE)
    floor = a.floor if a.floor is not None else SW["fid_floor"]

    log("=" * 92)
    log(f"RIGETTI FRONTIER SWEEP  v{__version__}   run={run_id}   device={CB.device_tag(DEVICE)}")
    log("=" * 92)
    log(f"  grid: coupling={SW['coupling']}  L={SW['L']}  trotter={SW['trotter']}  sizes={SW['sizes']}")
    log(f"  2q error = {err}  ({src})   survival floor = {floor:g}   est.fid = (1-err)^(2q count)")
    if src == "assumed":
        log(f"  NOTE: 2q error is the flagged DEFAULT -- run rigetti_discovery_d0_probe.py with creds "
            f"first to capture the device's REAL value, then re-run for a true-number frontier.", 1)
    log(f"  XAI> finds the largest reservoir Q whose projected circuit survives, per (coupling,L,Trotter). "
        f"A ring/NN graph has O(Q) edges vs O(Q^2) for all-to-all -> the main lever to beat the depth wall.", 1)

    # frontier[(coupling,L,trotter)] = largest Q with est.fid >= floor (and the 2q count there)
    frontier = {}
    rows = []
    for coupling in SW["coupling"]:
        for Lwin in SW["L"]:
            for trotter in SW["trotter"]:
                best_Q, best_2q, best_fid = None, None, None
                for Q in SW["sizes"]:
                    two_q = transpiled_2q(Q, coupling, Lwin, trotter, quick=a.quick)
                    fid = (1.0 - err) ** two_q
                    rows.append((coupling, Lwin, trotter, Q, two_q, fid))
                    if fid >= floor:
                        best_Q, best_2q, best_fid = Q, two_q, fid
                frontier[(coupling, Lwin, trotter)] = (best_Q, best_2q, best_fid)

    # report: the viable frontier (largest viable Q per setting)
    log("FRONTIER (largest hardware-viable Q per coupling x L x Trotter):", 1)
    log(f"  {'coupling':>8} {'L':>3} {'trot':>4} | {'max viable Q':>12} {'2q@thatQ':>9} {'fid':>9}", 1)
    any_viable = False
    for coupling in SW["coupling"]:
        for Lwin in SW["L"]:
            for trotter in SW["trotter"]:
                Q, two_q, fid = frontier[(coupling, Lwin, trotter)]
                if Q is None:
                    log(f"  {coupling:>8} {Lwin:>3} {trotter:>4} | {'none':>12} {'-':>9} {'-':>9}", 1)
                else:
                    any_viable = True
                    log(f"  {coupling:>8} {Lwin:>3} {trotter:>4} | {Q:>12} {two_q:>9} {fid:>9.1e}", 1)

    # headline: the single best viable point (largest Q overall, then highest fid)
    viable = [(c, l, t, Q, q2, f) for (c, l, t), (Q, q2, f) in frontier.items() if Q is not None]
    if viable:
        c, l, t, Q, q2, f = max(viable, key=lambda r: (r[3], r[5]))
        headline = f"largest viable reservoir: Q={Q} at coupling={c}, L={l}, Trotter={t} (2q={q2}, fid~{f:.1e})"
        verdict = f"FRONTIER@floor{floor:g}: {headline}"
    else:
        headline = f"no (coupling,L,Trotter,Q) on the grid clears fid>={floor:g} at 2q error {err} ({src})"
        verdict = f"NO-VIABLE-POINT@floor{floor:g}"
    log("=" * 92)
    log(f"  {headline}", 0)
    log(f"  XAI> this is a feasibility map, not a forecast. The viable point(s) above are the configs to "
        f"FORECAST-test next (engine --coupling) to confirm the sparse reservoir still beats HAR.", 1)

    # standard logging
    CB.log_run_summary(
        run_id=run_id, start_time=CB._utcnow(), end_time=CB._utcnow(),
        duration_s=round(time.time() - t0, 1), script=Path(__file__).stem,
        device_id=DEVICE, provider="rigetti", backend="QPU",
        num_qubits=max(SW["sizes"]), d=D, g=G, tau=TAU,
        n_submitted=0, n_returned=0, n_failed=0,
        metric_name="frontier_maxQ", metric_value=(viable and max(v[3] for v in viable) or 0),
        verdict=verdict, status="sweep", proj_usd=0.0, actual_usd=0.0,
        notes=(f"frontier sweep; 2q_err={err}({src}); floor={floor:g}; "
               f"viable_settings={len(viable)}/{len(frontier)}; anchor=Yasuda_2310.06706"),
    )
    log(f"DONE in {time.time()-t0:.1f}s  (local, free; logged -> {CB.LOGS_SUMMARY_CSV.name})", 0)

    # XAI companion
    try:
        from xai_report import write_xai
        write_xai(__file__, {
            "what": "Rigetti hardware-viable-frontier sweep over coupling x L x Trotter x Q (local, free).",
            "inputs": f"config RIGETTI_DISCOVERY['sweep']; 2q error {err} ({src}); floor {floor:g}",
            "method": "transpile reset-based circuit per setting to the Rigetti basis; est.fid=(1-err)^(2q); "
                      "report largest Q clearing the floor per (coupling,L,Trotter).",
            "results": {"verdict": verdict, "viable_settings": len(viable), "headline": headline},
            "interpretation": "feasibility envelope for a gate-hardware demo of the daily-stream reservoir; "
                              "viable points are the configs to forecast-test (engine --coupling) next.",
        })
    except Exception:
        pass


if __name__ == "__main__":
    main()
