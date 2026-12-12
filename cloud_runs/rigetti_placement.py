#!/usr/bin/env python3
"""
cloud_runs/rigetti_placement.py
===============================
CALIBRATION-AWARE PLACEMENT for the modular reservoir on Cepheus-1-108Q (free -- no QPU jobs).

Uses the coupling map + per-edge calibrations newly exposed by the qBraid SDK pre-release
(pip install --upgrade --pre qbraid) to select M DISJOINT best-calibrated chains of module_Q
physical qubits, avoiding the dead qubit (q8) and -- per the Rigetti QCS FAQ -- any qubit or edge
that lacks CZ/readout calibration data (a gate may not be available on every edge; the calibrated
set is the authoritative native set and it CHANGES OVER TIME, so placements are timestamped and
consumers should refresh when stale).

Topology (per qBraid): single 12x9 square lattice, qubit id = 9*row + column; physically twelve
9-qubit chiplets. Chains are simple paths in the lattice graph; score = sum(edge CZ error) +
sum(node readout error); selection is greedy-with-backtracking from the best-calibrated starts.

OUTPUTS
  logs/rigetti_pilot/placement_M{M}xQ{Q}.json   chains (physical qubit ids), per-chain error stats,
                                                calibration timestamp, SDK versions (atomic write)
  cloud_runs/rigetti_placement_<run>.png        lattice colored by CZ error with chains marked
  logs_summary                                  one row (status=placement)

If the pre-release SDK surfaces (device.coupling_map / device.get_calibrations()) are missing or the
calibration payload has an unexpected shape, the script prints the RAW payload sample and falls back
to the geometric 12x9 lattice with uniform errors (still produces a valid disjoint placement, just
not calibration-optimal) -- paste the raw sample back and the parser gets wired to it.

version: 1.1.3
CHANGELOG
  1.1.3  (2026-07-22) parse the OBSERVED raw payload shape: top-level LIST 'edges' (per-entry qubit
         pair + error/fidelity field, flexible names) and LIST 'qubits' (readout error), timestamp
         from lastCalibrated. If the error field name is still unrecognised, prints the sample entry
         keys to paste back.
  1.1.2  (2026-07-22) survive the qBraid pre-release schema bug: device.coupling_map is a property
         that internally calls get_calibrations(), whose pydantic model currently rejects the API's
         own payload (physicalDeviceId missing) -- both accesses now guarded; added a raw REST fetch
         bypassing the validator; geometric fallback still yields a valid disjoint placement.
  1.1.1  (2026-07-22) initial: SDK calibration pull with flexible parsing, dead/uncalibrated qubit+
         edge filtering, disjoint chain search (greedy + bounded backtracking), placement JSON with
         timestamp + staleness contract, lattice/chains figure, logs_summary row, geometric fallback.

COMMANDS (free)
  pip install --upgrade --pre qbraid
  python cloud_runs/rigetti_placement.py                          # 12 chains x 8 qubits (default)
  python cloud_runs/rigetti_placement.py --modules 4 --module-Q 8 # just the N=32 placement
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

import warnings as _warnings
_warnings.filterwarnings("ignore")

__version__ = "1.1.3"
DEVICE = "rigetti:rigetti:qpu:cepheus-1-108q"
ROWS, COLS = 12, 9
DEAD_QUBITS = {8}                        # confirmed by qBraid: qubit 8 is dead (107/108 live)
STALE_HOURS = 48


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


def pilot_dir():
    try:
        d = CB.LOGS_SUMMARY_CSV.parent / "rigetti_pilot"
    except Exception:
        d = ROOT / "logs" / "rigetti_pilot"
    d.mkdir(parents=True, exist_ok=True)
    return d


def geometric_edges():
    """All NN edges of the 12x9 lattice (qubit id = 9*row + col), excluding dead qubits."""
    edges = []
    for r in range(ROWS):
        for c in range(COLS):
            q = 9 * r + c
            if q in DEAD_QUBITS:
                continue
            if c + 1 < COLS and (q + 1) not in DEAD_QUBITS:
                edges.append((q, q + 1))
            if r + 1 < ROWS and (q + 9) not in DEAD_QUBITS:
                edges.append((q, q + 9))
    return edges


def _num(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except Exception:
        return None


def _extract_pair_error(entry):
    """Flexible: calibration entries may be dicts with various key names."""
    if isinstance(entry, (int, float)):
        return _num(entry)
    if isinstance(entry, dict):
        for k in ("cz_error", "error", "cz_err", "two_qubit_error", "fCZ_error", "gate_error"):
            if k in entry and _num(entry[k]) is not None:
                return _num(entry[k])
        for k in ("fidelity", "cz_fidelity", "fCZ"):
            if k in entry and _num(entry[k]) is not None:
                return max(0.0, 1.0 - _num(entry[k]))
    return None


def fetch_calibrations():
    """Returns (edges{(a,b):cz_err}, nodes{q:ro_err}, timestamp, source). Falls back to geometry."""
    try:
        from qbraid.runtime import QbraidProvider
        device = QbraidProvider().get_device(DEVICE)
    except Exception as e:
        log(f"  SDK device init failed ({type(e).__name__}: {str(e)[:120]}) -> geometric fallback", 1)
        return {tuple(sorted(e)): 0.009 for e in geometric_edges()}, {}, None, "geometric"

    # NOTE: device.coupling_map is a PROPERTY that internally calls get_calibrations();
    # qBraid's pre-release pydantic model currently rejects their own API payload
    # (missing physicalDeviceId), so BOTH accesses must be guarded, and we also try a RAW
    # REST fetch that bypasses their validator.
    cmap, cal = None, None
    try:
        cmap = device.coupling_map
    except Exception as e:
        log(f"  device.coupling_map raised ({type(e).__name__}: {str(e)[:110]}) -- known "
            f"pre-release schema bug (report to qBraid: DeviceCalibration.physicalDeviceId "
            f"missing from API payload).", 1)
    try:
        cal = device.get_calibrations()
    except Exception as e:
        log(f"  get_calibrations() failed ({type(e).__name__}: {str(e)[:110]}) -- trying raw REST "
            f"fetch that bypasses the pydantic validator...", 1)
        for attr in ("client",):
            cli = getattr(device, attr, None)
            if cli is None:
                continue
            sess = getattr(cli, "session", None)
            for path in (f"/quantum-devices/{DEVICE}/calibrations",
                         f"/devices/{DEVICE}/calibrations",
                         f"/quantum-devices/{getattr(device, 'id', DEVICE)}/calibrations"):
                try:
                    resp = sess.get(path)
                    data = resp.json() if hasattr(resp, "json") else None
                    if isinstance(data, dict) and data:
                        cal = data.get("data", data)
                        log(f"  raw fetch OK via {path} (keys: {list(cal.keys())[:8]})", 2)
                        break
                except Exception:
                    continue
            if cal is not None:
                break
        if cal is None:
            log("  raw fetch also failed -> geometric fallback (placement still valid: disjoint "
                "adjacent chains avoiding q8, just not calibration-weighted).", 1)

    edges = {}
    if cmap:
        try:
            for e in cmap:
                a, b = int(e[0]), int(e[1])
                if a in DEAD_QUBITS or b in DEAD_QUBITS:
                    continue
                edges[tuple(sorted((a, b)))] = None
            log(f"  coupling_map: {len(edges)} unique live edges", 1)
        except Exception as e:
            log(f"  coupling_map parse failed ({type(e).__name__}) -> geometric", 1)
    if not edges:
        edges = {tuple(sorted(e)): None for e in geometric_edges()}

    nodes, ts = {}, None
    if isinstance(cal, dict):
        ts = (cal.get("lastCalibrated") or cal.get("timestamp") or cal.get("updated_at")
              or cal.get("fetchedAt") or cal.get("time"))
        # qBraid raw payload shape (observed 2026-07-22): top-level LISTS 'edges' and 'qubits',
        # each entry a dict. Parse those first.
        def _ids_of(entry):
            for k in ("qubits", "ids", "pair", "edge", "nodes"):
                v = entry.get(k)
                if isinstance(v, (list, tuple)) and len(v) >= 2:
                    try:
                        return int(v[0]), int(v[1])
                    except Exception:
                        pass
            a, b = entry.get("q1", entry.get("source")), entry.get("q2", entry.get("target"))
            try:
                return int(a), int(b)
            except Exception:
                return None
        def _err_of(entry):
            for k, v in entry.items():
                kl = str(k).lower()
                if "error" in kl or kl in ("czerr", "cz_err"):
                    e = _num(v)
                    if e is not None:
                        return e
            for k, v in entry.items():
                if "fidelity" in str(k).lower():
                    f = _num(v)
                    if f is not None:
                        return max(0.0, 1.0 - f)
            return None
        if isinstance(cal.get("edges"), list):
            for entry in cal["edges"]:
                if not isinstance(entry, dict):
                    continue
                ids = _ids_of(entry)
                err = _err_of(entry)
                if ids is None:
                    continue
                tkey = tuple(sorted(ids))
                if err is not None and tkey in edges:
                    edges[tkey] = err
            if not any(v is not None for v in edges.values()) and cal["edges"]:
                log(f"  edges list present but no error field recognised; sample entry keys: "
                    f"{list(cal['edges'][0].keys())[:10]} -- paste this back.", 2)
        if isinstance(cal.get("qubits"), list):
            for entry in cal["qubits"]:
                if not isinstance(entry, dict):
                    continue
                qid = None
                for k in ("id", "qubit", "index", "q"):
                    if k in entry:
                        try:
                            qid = int(entry[k])
                            break
                        except Exception:
                            pass
                if qid is None:
                    continue
                err = None
                for k, v in entry.items():
                    kl = str(k).lower()
                    if "readout" in kl and ("error" in kl or "err" in kl):
                        err = _num(v)
                        break
                if err is None:
                    err = _err_of(entry)
                if err is not None:
                    nodes[qid] = err
        # edge errors: look for a pair-keyed sub-dict
        for key in ("cz", "CZ", "edges", "two_qubit", "2q", "cz_errors", "pairs"):
            sub = cal.get(key)
            if isinstance(sub, dict):
                for pk, pv in sub.items():
                    try:
                        if isinstance(pk, str):
                            a, b = (int(x) for x in pk.replace("(", "").replace(")", "")
                                    .replace(" ", "").replace("-", ",").split(",")[:2])
                        else:
                            a, b = int(pk[0]), int(pk[1])
                    except Exception:
                        continue
                    err = _extract_pair_error(pv)
                    t = tuple(sorted((a, b)))
                    if err is not None and t in edges:
                        edges[t] = err
        # node readout errors
        for key in ("readout", "readout_error", "ro", "measure", "nodes", "1q", "qubits"):
            sub = cal.get(key)
            if isinstance(sub, dict):
                for nk, nv in sub.items():
                    try:
                        q = int(nk)
                    except Exception:
                        continue
                    err = _extract_pair_error(nv)
                    if err is not None:
                        nodes[q] = err
        n_cal = sum(1 for v in edges.values() if v is not None)
        log(f"  calibrations parsed: {n_cal}/{len(edges)} edges with CZ error, "
            f"{len(nodes)} qubits with readout error, timestamp={ts}", 1)
        if n_cal == 0:
            log("  NOTE: could not locate per-edge errors in the payload -- raw top-level keys: "
                f"{list(cal.keys())[:12]}. Paste this back to wire the parser; proceeding with "
                f"uniform edge weights.", 1)
    else:
        log(f"  calibrations unavailable (type={type(cal).__name__}) -> uniform edge weights", 1)

    # FAQ rule: an edge without calibration may not carry a native CZ -> DROP uncalibrated edges
    # when at least some edges are calibrated; otherwise keep all with the published median.
    if any(v is not None for v in edges.values()):
        edges = {k: v for k, v in edges.items() if v is not None}
        log(f"  FAQ filter: keeping only calibrated edges -> {len(edges)} usable", 1)
    else:
        edges = {k: 0.009 for k in edges}
    return edges, nodes, ts, "sdk"


def find_disjoint_chains(edges, nodes, M, Q, tries=4000, seed=42):
    """M disjoint simple paths of Q qubits minimizing sum(edge err) + sum(node readout err).
    Greedy best-first growth with randomized restarts."""
    rng = np.random.default_rng(seed)
    adj = {}
    for (a, b), err in edges.items():
        adj.setdefault(a, []).append((b, err))
        adj.setdefault(b, []).append((a, err))
    ro = lambda q: nodes.get(q, 0.02)

    def grow(start, used):
        path, cost = [start], ro(start)
        while len(path) < Q:
            cands = [(nb, err) for nb, err in adj.get(path[-1], [])
                     if nb not in used and nb not in path]
            if not cands:
                return None, None
            cands.sort(key=lambda t: t[1] + ro(t[0]))
            k = min(len(cands), 2)
            nb, err = cands[int(rng.integers(0, k))]
            path.append(nb)
            cost += err + ro(nb)
        return path, cost

    starts = sorted(adj.keys(), key=ro)
    chains, used = [], set()
    for _ in range(M):
        best = (None, np.inf)
        budget = tries // M
        for s in starts:
            if s in used:
                continue
            for _ in range(max(1, budget // max(len(starts), 1)) + 2):
                p, c = grow(s, used)
                if p is not None and c < best[1]:
                    best = (p, c)
        if best[0] is None:
            break
        chains.append({"qubits": best[0], "cost": round(float(best[1]), 5)})
        used.update(best[0])
    return chains


def main():
    ap = argparse.ArgumentParser(description="Calibration-aware disjoint chain placement (free).")
    ap.add_argument("--modules", type=int, default=12)
    ap.add_argument("--module-Q", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    run_id = CB.new_run_id()
    t0 = time.time()
    log("=" * 96)
    log(f"RIGETTI PLACEMENT v{__version__}  run={run_id}  target {a.modules} x {a.module_Q} qubits (free)")
    log("=" * 96)

    edges, nodes, ts, source = fetch_calibrations()
    chains = find_disjoint_chains(edges, nodes, a.modules, a.module_Q, seed=a.seed)
    if len(chains) < a.modules:
        log(f"  WARNING: only {len(chains)}/{a.modules} disjoint chains found -- lattice/calibration "
            f"constraints; proceeding with what fits.", 1)
    for i, ch in enumerate(chains):
        log(f"  chain {i}: {ch['qubits']}  (cost {ch['cost']})", 1)

    out = {"device": DEVICE, "created": str(CB._utcnow()), "calibration_timestamp": str(ts),
           "source": source, "stale_hours_contract": STALE_HOURS,
           "modules": len(chains), "module_Q": a.module_Q, "chains": chains,
           "dead_qubits": sorted(DEAD_QUBITS), "notes":
           "FAQ: native set changes over time; refresh placement if older than the contract."}
    pf = pilot_dir() / f"placement_M{len(chains)}xQ{a.module_Q}.json"
    tmp = pf.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=2))
    os.replace(tmp, pf)
    log(f"  placement -> {pf}", 1)

    # figure: lattice colored by CZ error with chains overlaid
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8.5, 10))
        errs = [v for v in edges.values() if v is not None]
        vmin, vmax = (min(errs), max(errs)) if errs else (0.005, 0.02)
        cmapf = plt.cm.viridis
        for (q1, q2), err in edges.items():
            x1, y1 = q1 % 9, q1 // 9
            x2, y2 = q2 % 9, q2 // 9
            cval = 0.5 if err is None or vmax == vmin else (err - vmin) / (vmax - vmin)
            ax.plot([x1, x2], [y1, y2], color=cmapf(cval), lw=2, zorder=1)
        for q in range(ROWS * COLS):
            x, y = q % 9, q // 9
            if q in DEAD_QUBITS:
                ax.scatter([x], [y], s=70, marker="x", color="red", zorder=3)
            else:
                ax.scatter([x], [y], s=22, color="#666", zorder=2)
        colors = plt.cm.tab20(np.linspace(0, 1, max(len(chains), 1)))
        for i, ch in enumerate(chains):
            qs = ch["qubits"]
            xs = [q % 9 for q in qs]
            ys = [q // 9 for q in qs]
            ax.plot(xs, ys, color=colors[i], lw=4.5, alpha=0.85, zorder=4)
            ax.scatter([xs[0]], [ys[0]], s=90, color=colors[i], edgecolors="k", zorder=5)
        ax.set_title(f"Cepheus-1-108Q: {len(chains)} disjoint {a.module_Q}-qubit chains on the "
                     f"calibrated lattice\n(edges colored by CZ error; x = dead qubit; "
                     f"cal ts {ts})", fontsize=10)
        ax.invert_yaxis()
        ax.set_xticks(range(9))
        ax.set_yticks(range(12))
        ax.set_xlabel("column")
        ax.set_ylabel("row")
        outpng = HERE / f"rigetti_placement_{run_id}.png"
        fig.tight_layout()
        fig.savefig(outpng, dpi=150, bbox_inches="tight")
        log(f"  figure -> {outpng.name}", 1)
    except Exception as e:
        log(f"  figure skipped ({type(e).__name__}: {str(e)[:100]})", 1)

    CB.log_run_summary(
        run_id=run_id, start_time=CB._utcnow(), end_time=CB._utcnow(),
        duration_s=round(time.time() - t0, 1), script=Path(__file__).stem, device_id=DEVICE,
        provider="rigetti_qcs", backend="calibration", num_qubits=len(chains) * a.module_Q,
        Q=len(chains) * a.module_Q, n_submitted=0, n_returned=len(chains), n_failed=0,
        metric_name="mean_chain_cost",
        metric_value=(round(float(np.mean([c["cost"] for c in chains])), 5) if chains else ""),
        feature_agreement="", verdict=("PLACED" if len(chains) == a.modules else "PARTIAL"),
        status="placement", proj_usd=0.0, actual_usd=0.0,
        notes=f"{len(chains)}x{a.module_Q} chains, source={source}, cal_ts={ts}, file={pf.name}")
    try:
        CB.register(__file__, __version__)
    except Exception:
        pass
    log("=" * 96)
    log(f"DONE in {time.time()-t0:.1f}s. 0 credits.", 0)


if __name__ == "__main__":
    main()
