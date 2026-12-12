#!/usr/bin/env python3
"""
cloud_runs/rigetti_discovery_d0_probe.py
========================================
Rigetti Cepheus (107q) DISCOVERY -- stage D0 (capability) + D1 (layout & readout).
This is the FREE / NO-SPEND probe. It ONLY (a) reads device metadata and (b) builds &
transpiles circuits LOCALLY. It NEVER submits a paid task. Its output is the go/no-go
plus a projected depth/cost that GATE the paid hardware run (a later stage, D3).

WHY THIS PROBE (paper-facing rationale -- keep these notes for the manuscript) ---------
The closest prior art for a GATE-MODEL reservoir on real superconducting hardware is
  Yasuda, Suzuki, Kubota, Nakajima, Gao, Zhang, Shimono, Nurdin, Yamamoto,
  "Quantum reservoir computing with repeated measurements on superconducting devices",
  arXiv:2310.06706 (2023).
Two of its findings shape this probe directly:
  (1) Their scheme relies on MID-CIRCUIT MEASUREMENT + RESET (IBM "dynamic circuits").
      Our daily-stream reservoir resets the input block every step (RESET_INPUT), so the
      SAME device capability is required. => D0 checks Cepheus for it BEFORE any spend; if
      absent, the reset-based circuit cannot run as-is and a reset-free variant is needed.
  (2) Their >100-qubit run (90 system + 30 ancilla on ibm_washington, depth ~40) EXECUTED,
      but the forecast "does not work at all, probably due to overfitting" -- a readout /
      feature-collapse failure, not an execution failure. => the discovery's real job is
      not "does it run" (it will) but "at what SIZE do the features stay faithful, rich and
      input-discriminating", measured later in D2/D4. This probe sizes the circuit cost so
      that test is affordable.
Scaling-curve framing (performance vs system size) follows
  Kornjaca et al., "Large-scale quantum reservoir learning with an analog quantum
  computer", arXiv:2407.02553 (2024)  (improvement observed up to 108 atoms).
Our reservoir uses ALL-TO-ALL ZZ coupling; a key hardware reality this probe surfaces is
that on a limited-connectivity device the all-pairs interaction must be routed (SWAP
networks), which can blow up depth -- so we report both unconstrained and (if the coupling
map is available) connectivity-constrained depth.

WHAT IT DOES (all free) -----------------------------------------------------------------
  D0  capability: QbraidProvider().get_device(DEVICE) -> introspect & report num_qubits,
      native gate set, mid-circuit-reset / dynamic-circuit support, coupling map. Uses the
      EXACT access path of cloud_qrc.py (no new API surface). Defensive: if a field is not
      exposed, it is reported "unknown" rather than guessed.
  D1  layout + readout (local, no sim of the big sizes -- those are why we need hardware):
      * per SIZE Q in RIGETTI_DISCOVERY['size_ladder']: build the reset-based per-forecast
        circuit (reservoir.qrc_circuit.build_perforecast_circuit -- the SAME builder the
        cloud runner uses), transpile to a Rigetti-like basis, report per-step & full depth,
        2-qubit-gate count, and whether `reset` survives.
      * spatial MULTIPLEX: pack disjoint sub-reservoirs (RIGETTI_DISCOVERY['mux_packing'])
        into ONE circuit and VERIFY the bitstring-slicing readout reproduces the standalone
        features (small-size exact check -- proves composition + endianness + slicing).
      * PROJECT per-task / per-window / full-discovery cost via CB.device_cost.

ANCHORING (single source of truth = config_baseline_db) ----------------------------------
  device id, size ladder, shots, regimes, mux packing : CB.RIGETTI_DISCOVERY
  costs                                                : CB.device_cost / CB.DEVICE_COSTS
  reservoir params (reset-based daily-stream)          : CB.N_INPUT, CB.G_DEFAULT, CB.ISING
  logging (run summary + job ledger + device tag)      : CB.new_run_id / log_run_summary /
                                                         log_job / device_tag
Nothing here hardcodes a path, number, or device id that lives in config.

version: 1.1.2
CHANGELOG
  1.1.2  (2026-06-26) D0 now CAPTURES the per-2q-gate error from device metadata and PERSISTS it via
         CB.save_calibration, so the Rigetti depth sweep reads the real number (not a guess). The
         probe's own fidelity projection also reads CB.device_2q_error (measured if present, else the
         flagged default). Defensive: if the device does not expose a gate error, reset_support is still
         saved and the 2q error falls back to the documented assumption.
  1.1.1  (2026-06-26) initial: D0 capability probe + D1 multiplexed-layout & readout
         verification + per-size depth and cost projection. Free, no paid submission.
         Anchored on config 1.1.7 (DEVICE_COSTS, RIGETTI_DISCOVERY) + standard logging.

ONE-LINE RUN (your machine, qBraid creds active; FREE -- metadata + local transpile only):
  python cloud_runs/rigetti_discovery_d0_probe.py
SKIP the live metadata call (local layout/projection only, e.g. offline):
  python cloud_runs/rigetti_discovery_d0_probe.py --offline
FAST (transpile 1 step and scale by L; for a quick depth read):
  python cloud_runs/rigetti_discovery_d0_probe.py --quick
"""
from __future__ import annotations

import sys
import time
import argparse
from pathlib import Path

import numpy as np

# --- repo imports (anchor on config; reuse the cloud runner's building blocks) -----------
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in ("config", "reservoir", "experiments"):
    sys.path.insert(0, str(ROOT / p))
import config_baseline_db as CB          # noqa: E402  single source of truth (logging+params+costs)
import qrc_circuit as C                  # noqa: E402  build_perforecast_circuit / FV / features_from_counts

# quiet 3rd-party deprecation spam (same set the cloud runner silences)
import warnings as _warnings
import logging as _logging
_warnings.filterwarnings("ignore")
for _n in ("qbraid", "qiskit", "qiskit_qasm3_import", "botocore", "boto3", "urllib3", "braket"):
    _logging.getLogger(_n).setLevel(_logging.ERROR)

__version__ = "1.1.2"

# reservoir cell = the locked daily-stream winner (d=2 Q=6 g=1.5 tau=0.3 L=22), scaled in Q only
D          = 2
G          = CB.G_DEFAULT                 # 1.5
TAU        = 0.30
TROTTER    = 2
J          = CB.ISING["J"]               # 1.0
L          = 22                           # daily window length (lags)
N_INPUT    = CB.N_INPUT                   # 2 (reset-based input block)
RD         = CB.RIGETTI_DISCOVERY
DEVICE     = RD["device_id"]
RIGETTI_BASIS = ["rz", "rx", "cz"]        # Rigetti native-ish (RZ, RX, CZ); reset added when probing
# 2-qubit gate error for the rough circuit-survival estimate, read from config: MEASURED if a prior
# D0 run captured it (CB.save_calibration), else the flagged default. Survival ~ (1-err)^(2q count)
# is optimistic (ignores T1/T2, readout, crosstalk).
TWO_Q_ERR, TWO_Q_ERR_SRC = CB.device_2q_error(DEVICE)


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


# =============================================================================
# D0 -- capability (live, free). Defensive introspection; never guesses a field.
# =============================================================================
def probe_capability(run_id):
    """Read Cepheus metadata via the same path cloud_qrc uses. Returns a dict of findings.
    Everything is wrapped so that no creds / no network degrades gracefully to 'unknown'."""
    out = {"reachable": False, "num_qubits": None, "native_gates": None,
           "reset_support": "unknown", "coupling_map": None, "raw": ""}
    try:
        from qbraid.runtime import QbraidProvider
        device = QbraidProvider().get_device(DEVICE)          # SAME access path as cloud_qrc.py
        out["reachable"] = True
        CB.log_job(__file__, run_id, DEVICE, "capability", "returned")
    except Exception as e:                                     # no creds / offline / sdk change
        out["raw"] = f"get_device failed: {type(e).__name__}: {str(e)[:200]}"
        CB.log_job(__file__, run_id, DEVICE, "capability", "failed", error=e)
        return out

    # introspect defensively: try the common qBraid metadata surfaces, report what exists
    prof = getattr(device, "profile", None)
    def grab(*names):
        for src in (device, prof):
            for n in names:
                v = getattr(src, n, None) if src is not None else None
                if v is None and isinstance(src, dict):
                    v = src.get(n)
                if v is not None:
                    return v
        return None
    try:
        out["num_qubits"] = grab("num_qubits", "numQubits", "n_qubits")
        out["native_gates"] = grab("native_gates", "basis_gates", "gateset", "nativeGateSet")
        out["coupling_map"] = grab("coupling_map", "couplingMap", "connectivity", "edges")
        # per-2q-gate error: try the common calibration surfaces; many providers expose an average
        # 2q fidelity or error. Defensive -- record only if a plausible value (0,1) is found.
        e2 = grab("two_qubit_error", "cz_error", "ecr_error", "avg_2q_error", "twoQubitError")
        if e2 is None:
            f2 = grab("two_qubit_fidelity", "cz_fidelity", "avg_2q_fidelity", "twoQubitFidelity")
            e2 = (1.0 - float(f2)) if f2 is not None else None
        try:
            out["per_2q_error"] = float(e2) if (e2 is not None and 0.0 < float(e2) < 1.0) else None
        except Exception:
            out["per_2q_error"] = None
        # mid-circuit reset / dynamic circuits: look in any capabilities/metadata blob
        blob = str(grab("capabilities", "metadata", "_data") or "") + " " + str(prof or "")
        bl = blob.lower()
        if any(k in bl for k in ("dynamic", "mid-circuit", "mid_circuit", "midcircuit", "reset")):
            out["reset_support"] = "declared" if "reset" in bl or "dynamic" in bl else "unknown"
        out["raw"] = str(prof or device)[:600]
    except Exception as e:
        out["raw"] = f"introspect partial: {type(e).__name__}: {str(e)[:200]}"
    return out


# =============================================================================
# D1 -- circuit cost per size (local transpile; free)
# =============================================================================
def _build_window_angles(Q, n_steps):
    """A representative encode-angle window in [0,1] (values do not affect depth/2q-count)."""
    rng = np.random.default_rng(0)
    return np.clip(rng.normal(0.5, 0.15, n_steps), 0.0, 1.0)


def size_depth(Q, quick=False):
    """Transpile the reset-based circuit at size Q to a Rigetti-like basis (no coupling
    constraint). Returns per-step + full-window depth and 2q count, and whether reset survives.
    quick=True transpiles ONE step and scales by L (depth ~ linear in L) for speed."""
    from qiskit import transpile
    steps = 1 if quick else L
    angles = _build_window_angles(Q, steps)
    qc = C.build_perforecast_circuit(D, N_INPUT, Q - N_INPUT, J, G, TAU, TROTTER,
                                     angles, coupling="all", measure=True)
    tqc = transpile(qc, basis_gates=RIGETTI_BASIS + ["reset"], optimization_level=1)
    ops = tqc.count_ops()
    two_q = sum(v for k, v in ops.items() if k in ("cz", "cx", "ecr"))
    depth = tqc.depth()
    has_reset = ops.get("reset", 0) > 0
    if quick:                                   # scale a 1-step transpile up to the full L window
        depth = depth * L
        two_q = two_q * L
    return {"Q": Q, "qubits": Q * C.qpq_for(D), "depth": int(depth),
            "two_q": int(two_q), "reset_in_circuit": bool(has_reset)}


# =============================================================================
# D1 -- spatial multiplexing + bitstring-slicing readout VERIFICATION (small-size, exact)
# =============================================================================
def _exact_probs(qc):
    """Exact computational-basis outcome distribution = diagonal of the final density matrix.
    NB: NO final measurement is added -- a measure + shots=1 would collapse the state to one
    random outcome and corrupt save_probabilities. Mid-circuit resets in qc are kept (dynamics)."""
    from qiskit_aer import AerSimulator
    from qiskit import transpile
    sim = AerSimulator(method="density_matrix")
    qc2 = qc.copy(); qc2.save_probabilities()
    return np.asarray(sim.run(transpile(qc2, sim), shots=1).result().data(0)["probabilities"])

def _exact_features(qc, d, Q):
    """Exact features for a small reset-based circuit (qc has NO final measure). Same FV layout
    as the hardware readout, so multiplex-slice vs standalone is an apples-to-apples check."""
    FV, _, _ = C.build_feature_value_matrix(d, Q)
    probs = _exact_probs(qc)
    counts = {format(i, f"0{Q*C.qpq_for(d)}b"): probs[i] for i in range(len(probs)) if probs[i] > 1e-12}
    return C.features_from_counts(counts, d, Q, FV)


def verify_multiplex(sizes_small=(3, 4)):
    """Compose disjoint sub-reservoirs into ONE circuit, then slice the joint distribution back
    per block and confirm each block's features EQUAL the standalone run. Proves the multiplex
    composition + bitstring endianness + slicing are correct. Small sizes only (exact sim)."""
    from qiskit import QuantumCircuit
    qpq = C.qpq_for(D)
    # standalone circuits + their exact features
    standalone, offsets, off = {}, {}, 0
    sub_circs = []
    for Q in sizes_small:
        ang = _build_window_angles(Q, 4)            # short window for speed; logic is L-independent
        qc = C.build_perforecast_circuit(D, N_INPUT, Q - N_INPUT, J, G, TAU, TROTTER,
                                         ang, coupling="all", measure=False)
        standalone[Q] = _exact_features(qc, D, Q)        # qc has NO final measure
        sub_circs.append((Q, qc, ang))
        offsets[Q] = off; off += Q * qpq
    nq_total = off
    # compose on disjoint qubit ranges (no gates between blocks) -> one circuit; NO final measure
    big = QuantumCircuit(nq_total, nq_total)
    for Q, qc, _ in sub_circs:
        base = offsets[Q]
        big.compose(qc, qubits=list(range(base, base + Q * qpq)), inplace=True)
    probs = _exact_probs(big)                            # joint outcome distribution
    results = {}
    for Q in sizes_small:
        base, width = offsets[Q], Q * qpq
        FV, _, _ = C.build_feature_value_matrix(D, Q)
        # marginalise the joint distribution onto this block's qubits (bits base..base+width-1)
        sub_counts = {}
        for idx, p in enumerate(probs):
            if p <= 0:
                continue
            sub = (idx >> base) & ((1 << width) - 1)        # extract this block's bits
            key = format(sub, f"0{width}b")
            sub_counts[key] = sub_counts.get(key, 0.0) + p
        feats = C.features_from_counts(sub_counts, D, Q, FV)
        results[Q] = float(np.max(np.abs(feats - standalone[Q])))
    return results


# =============================================================================
# main
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Rigetti Cepheus discovery probe (D0+D1, free)")
    ap.add_argument("--offline", action="store_true", help="skip the live metadata call")
    ap.add_argument("--quick", action="store_true", help="transpile 1 step and scale by L (fast depth read)")
    a = ap.parse_args()

    run_id = CB.new_run_id()
    t0 = time.time()
    log("=" * 86)
    log(f"RIGETTI DISCOVERY  D0+D1 probe  v{__version__}   run={run_id}   device={CB.device_tag(DEVICE)}")
    log("=" * 86)
    log(f"  cell d={D} Q=<ladder> g={G} tau={TAU} L={L}  (locked daily-stream winner, scaled in Q)")
    log(f"  XAI> FREE probe. No paid task is submitted. It tells us (a) can Cepheus run our "
        f"reset-based circuit, (b) how deep it gets per size, (c) does the multiplex readout slice "
        f"correctly, (d) what the real run will cost. Anchored on Yasuda 2310.06706.", 0)

    # ---- D0 capability ----
    if a.offline:
        cap = {"reachable": False, "raw": "offline (skipped live metadata)", "num_qubits": None,
               "native_gates": None, "reset_support": "unknown", "coupling_map": None}
        log("D0 capability: SKIPPED (--offline)", 1)
    else:
        log("D0 capability: querying device metadata (free)...", 1)
        cap = probe_capability(run_id)
    if cap["reachable"]:
        # persist measured device params so the depth sweep reads the REAL 2q error (not a guess)
        calib = {"reset_support": cap["reset_support"], "num_qubits": cap.get("num_qubits"),
                 "native_gates": str(cap.get("native_gates")), "source": "D0 metadata"}
        if cap.get("per_2q_error") is not None:
            calib["per_2q_error"] = cap["per_2q_error"]
        cpath = CB.save_calibration(DEVICE, **calib)
        log(f"  reachable=YES  num_qubits={cap['num_qubits']}  reset/dynamic={cap['reset_support']}  "
            f"2q_err={cap.get('per_2q_error')}", 2)
        log(f"  saved calibration -> {cpath.name} (the sweep will read the real 2q error from here)", 2)
        log(f"  native_gates={cap['native_gates']}", 2)
        log(f"  coupling_map={'present' if cap['coupling_map'] else 'not exposed'}", 2)
        log(f"  XAI> reset/dynamic support is the GATE: if our reset-based circuit can't run, we "
            f"switch to a reset-free variant before any spend.", 2)
    else:
        log(f"  reachable=NO ({cap['raw'][:80]}) -> run on your machine with qBraid creds for D0.", 2)

    # ---- D1 per-size depth + 2q count ----
    log("D1 layout: transpiling reset-based circuit per size (free, local)...", 1)
    depths = []
    for Q in RD["size_ladder"]:
        d = size_depth(Q, quick=a.quick)
        d["est_fid"] = (1.0 - TWO_Q_ERR) ** d["two_q"]            # survival at the config 2q error
        depths.append(d)
        log(f"  Q={d['Q']:>2} ({d['qubits']:>3} qubits): depth~{d['depth']:>6}  2q-gates~{d['two_q']:>6}  "
            f"reset={'yes' if d['reset_in_circuit'] else 'NO'}  est.fid~{d['est_fid']:.1e}", 2)
    best_fid = max(d["est_fid"] for d in depths)                 # best (smallest) size's survival
    log(f"  XAI> est.fid ~ (1-{TWO_Q_ERR})^(2q count) [2q error: {TWO_Q_ERR_SRC}]: a ROUGH survival "
        f"estimate. All-to-all ZZ x L={L} x Trotter={TROTTER} makes "
        f"2q-count explode -> this is the decoherence wall Yasuda's >100q forecast hit.", 2)
    if best_fid < 1e-3:
        log(f"  !! DEPTH WALL: even the smallest size (Q={RD['size_ladder'][0]}) projects est.fid "
            f"{best_fid:.1e} -- the all-to-all/L{L} circuit is likely too deep for this hardware as-is. "
            f"Levers: sparser coupling, shorter L, fewer Trotter steps, or a reset-free variant.", 2)

    # ---- D1 multiplex readout verification (small, exact) ----
    log("D1 readout: verifying multiplex bitstring-slicing (small-size exact check)...", 1)
    try:
        diffs = verify_multiplex((3, 4))
        worst = max(diffs.values())
        for Q, dd in diffs.items():
            log(f"  sub Q={Q}: |multiplex-sliced - standalone| = {dd:.2e}", 2)
        mux_ok = worst < 1e-9
        log(f"  -> multiplex readout {'VERIFIED bit-for-bit' if mux_ok else 'MISMATCH'} (worst {worst:.1e})", 2)
        log(f"  XAI> proves packing many sub-reservoirs in ONE task and slicing the bitstring back is "
            f"correct -> we get several sizes/forecasts per paid task (Yasuda: minimise task count).", 2)
    except Exception as e:
        mux_ok = None
        log(f"  multiplex check skipped: {type(e).__name__}: {str(e)[:120]} (needs qiskit-aer)", 2)

    # ---- cost projection (via config) ----
    shots = RD["shots"]; n_win = RD["n_windows"]; tasks_per_win = len(RD["mux_packing"])
    tasks_total = tasks_per_win * n_win
    c_task = CB.device_cost(DEVICE, shots=shots, tasks=1)
    c_win = CB.device_cost(DEVICE, shots=shots, tasks=tasks_per_win)
    c_all = CB.device_cost(DEVICE, shots=shots, tasks=tasks_total)
    log("PROJECTION (cost from config DEVICE_COSTS):", 1)
    log(f"  packing={RD['mux_packing']} -> {tasks_per_win} tasks/window, {shots} shots each", 2)
    log(f"  1 task ${c_task:.2f} | 1 window ${c_win:.2f} | full discovery ({n_win} windows, "
        f"{tasks_total} tasks) ${c_all:.2f}", 2)

    # ---- verdict + standard logging ----
    depth_wall = best_fid < 1e-3
    if depth_wall:
        verdict = (f"DEPTH-WALL (est.fid<{1e-3:g} even at Q={RD['size_ladder'][0]}; sparsify/shorten "
                   f"before spend)")
    elif cap["reachable"] and cap["reset_support"] in ("declared",):
        verdict = "GO (reset declared, depth ok)"
    elif cap["reachable"] and cap["reset_support"] == "unknown":
        verdict = "CONFIRM-RESET (capability not exposed; check docs / tiny smoke before spend)"
    elif not cap["reachable"]:
        verdict = "RERUN-WITH-CREDS (D0 needs your machine)"
    else:
        verdict = "NO-GO-RESET (need reset-free variant)"

    CB.log_run_summary(
        run_id=run_id, start_time=CB._utcnow(), end_time=CB._utcnow(),
        duration_s=round(time.time() - t0, 1), script=Path(__file__).stem,
        device_id=DEVICE, provider="rigetti", backend="QPU",
        num_qubits=max(d["qubits"] for d in depths),
        d=D, Q=max(RD["size_ladder"]), g=G, tau=TAU, L=L, K=shots,
        n_submitted=0, n_returned=0, n_failed=0,
        metric_name="probe", metric_value="",
        feature_agreement=("multiplex_ok" if mux_ok else "unverified"),
        verdict=verdict, status="probe",
        proj_usd=round(c_all, 2), actual_usd=0.0,
        notes=(f"D0+D1 free probe; sizes={RD['size_ladder']}; "
               f"maxdepth~{max(d['depth'] for d in depths)}; max2q~{max(d['two_q'] for d in depths)}; "
               f"best_est_fid~{best_fid:.1e}@2qerr{TWO_Q_ERR}({TWO_Q_ERR_SRC}); reset_support={cap['reset_support']}; "
               f"anchor=Yasuda_2310.06706"),
    )
    log("=" * 86)
    log(f"VERDICT: {verdict}", 0)
    log(f"DONE in {time.time()-t0:.1f}s  (free; logged to {CB.LOGS_SUMMARY_CSV.name})", 0)

    # ---- XAI companion ----
    try:
        from xai_report import write_xai
        write_xai(__file__, {
            "what": "Rigetti Cepheus discovery D0 (capability) + D1 (layout/readout/cost). Free, no spend.",
            "inputs": f"config RIGETTI_DISCOVERY (device={DEVICE}, sizes={RD['size_ladder']}, shots={shots})",
            "method": "QbraidProvider().get_device metadata; reset-based circuit transpile per size; "
                      "multiplex compose + bitstring-slice verification; cost via CB.device_cost.",
            "results": {"verdict": verdict, "depths": depths, "multiplex_ok": mux_ok,
                        "proj_full_usd": round(c_all, 2), "reset_support": cap["reset_support"]},
            "interpretation": "GO/NO-GO for the reset-based gate reservoir on real 107q hardware; "
                              "per-size depth sets the noise expectation (cf. Yasuda 2310.06706 >100q "
                              "forecast collapse); cost gates the paid D3 run.",
        })
    except Exception:
        pass


if __name__ == "__main__":
    main()
