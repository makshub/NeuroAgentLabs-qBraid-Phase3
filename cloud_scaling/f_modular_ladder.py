#!/usr/bin/env python
"""
FULL PATH: C:/Users/milan/code/neuroagent_qrc/cloud_scaling/f_modular_ladder.py

f_modular_ladder.py -- MODULAR QRC: decompose a target total-qubit budget into N INDEPENDENT reservoir
blocks (validated sizes: 5 and 10, per f_split_probe.py's confirmed cloud results), run EACH block over
the SAME window of months as the rest of the ladder, concatenate the blocks' feature matrices column-wise,
and score with the SAME readout (score()) as every other rung. A genuinely different, honestly-labeled
architecture -- not an approximation of the monolithic all-to-all circuit -- with real precedent in the
reservoir-computing literature (parallel/multiplexed multi-reservoir architectures).

THE SPLIT FORMULA (why "more, smaller blocks" is the default hypothesis, not an arbitrary choice):
  Total features F = sum_i n_i*(n_i+1)/2 over blocks of size n_i -- convex in block size, so for a FIXED
  total qubit budget, F is MINIMIZED by using MORE, SMALLER blocks. This directly extends our own finding
  that Q5 was the single best monolithic rung (colDSB 0.1717, -46.5% vs HAR) -- the smallest F/N_train
  ratio in the whole ladder. Default --auto decomposition therefore prefers all-5-qubit blocks; --blocks
  lets you override with any explicit mix (e.g. "10,10,5" for a 25-qubit test) to check that empirically.

SUBMISSION: this script keeps its own concurrent/retry/resume loop (it needs per-block bit-order and
outage handling) but submits each circuit through the ONE shared helper track_c_common._run_shots -- the
same function build_cloud_rows now uses. The old `import cloud_qrc` ambiguity that motivated inlining a
private copy is gone (build_cloud_rows no longer imports cloud_qrc), so there is a single submit path.

version 1.1.1  (2026-07-03)  first cut.
version 1.1.4  (2026-07-05)  submit via shared TC._run_shots; dropped the inlined _run_shots_robust copy.
version 1.1.5  (2026-07-05)  log the FULL failure reason (status + metadata + result.details) to console
version 1.1.6  (2026-07-05)  batched submission via TC._run_shots_batch (--batch, default 10); per-month
version 1.1.7  (2026-07-06)  defaults -> SV1 + --batch 1 (qir-sv measured ~30min/dense-Q10 job and is
version 1.1.8  (2026-07-06)  FIX bit-order drift across resumes: _pin_or_detect_order() pins ONE canonical
                             order from existing partials and deletes any partial with a different order
                             (they re-run), curing the "inconsistent bit_order across partials" gate.
                             unsuitable for dense blocks; batch>~15 can hit a 30s job-creation timeout).
                             fallback inside a failed batch; default device -> qir-sv (FREE).
                             and ledger (was truncated to 60/160 chars, hiding the real cause).
"""
from __future__ import annotations

import sys
import re
import math
import time
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))
import track_c_common as TC                       # noqa: E402  (PURE functions only -- see docstring)
import numpy as np                                # noqa: E402
import config_baseline_db as CB                   # noqa: E402
import qrc_circuit as QC                          # noqa: E402  (low-level gate builders)
import f_cloud_check as FC                        # noqa: E402  (LOCAL-only exact_features, no cloud import)
from qiskit import QuantumCircuit, transpile      # noqa: E402
from qiskit.circuit.library import UnitaryGate    # noqa: E402
from qiskit.qasm3 import dumps                    # noqa: E402

__version__ = "1.1.9"

CHANGELOG_1_1_9 = """
version 1.1.9  (2026-07-14)  FIX: --seed only affected the final Ridge scoring step (the circuit
    is fully deterministic on real market data, never seeded), so a different --seed silently
    resumed/rescored the SAME seed-42 partials instead of submitting fresh circuits. Now tags by
    seed (tag_root += f"_s{seed}" when seed != 42) so a genuinely new SV1 submission happens, with
    real independent shot-noise sampling. Also ADDED a cost projection + --confirm gate before any
    real (non-free-simulator) submission -- this script previously had none, unlike every other
    spend-touching script in this project; SV1 bills per-MINUTE (not per-shot/task), and a full
    modular run is expensive enough (Q20 historical: ~362 min / ~2715 credits at 7.50 cr/min) to
    warrant a stop-and-check before committing, especially for larger block counts (Q25/Q30).
"""
log = TC.log

try:
    CB.register(__file__, __version__,
                "Modular QRC ladder: N independent blocks, concatenated features. "
                "v1.1.9: seed now forces fresh submission (was silently reusing seed-42 "
                "partials); added cost projection + --confirm gate before real spend.")
except Exception:
    pass

VALIDATED_SIZES = (5, 10)

def _decimalize_qasm(qasm, sigfigs=6):
    def _pi(m):
        return f"({eval(m.group(1), {'__builtins__': {}}, {'pi': math.pi}):.{sigfigs}g})"
    qasm = re.sub(r"\(([^()]*\bpi\b[^()]*)\)", _pi, qasm)
    qasm = re.sub(r"\((-?\d+\.\d+(?:[eE][-+]?\d+)?)\)",
                  lambda m: f"({float(m.group(1)):.{sigfigs}g})", qasm)
    return qasm


def build_block_qasm(n, d, J, h, tau, trotter, angles):
    """All-to-all coupling WITHIN a block of n qubits only (no cross terms) -- same low-level gates as
    the real reservoir circuit, so this is physically faithful per block."""
    dt = tau / max(1, trotter)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    Utrans = UnitaryGate(QC.transverse_gate(d, h, dt), label="transv")
    Ucoup = UnitaryGate(np.diag(QC.coupling_diag(d, J, dt)), label="ZZ")
    qc = QuantumCircuit(n, n)
    for x in angles:
        ge = UnitaryGate(QC.encode_gate(d, float(x)), label="enc")
        qc.append(ge, [0])
        for _ in range(trotter):
            for (i, j) in pairs:
                qc.append(Ucoup, [i, j])
            for q in range(n):
                qc.append(Utrans, [q])
    qc.measure(range(n), range(n))
    qc = transpile(qc, basis_gates=["rz", "rx", "ry", "h", "cx"], optimization_level=1)
    return _decimalize_qasm(dumps(qc))


def _pin_or_detect_order(tag, order):
    """Establish ONE canonical bit-order for a block and HEAL drift: if partials already exist, pin the
    order from the earliest-month partial and DELETE any partial written with a different order (they
    re-run this pass with the canonical order). Prevents the 'inconsistent bit_order across partials'
    consistency-gate failure that happens when a resume re-detects the order from a different first-
    pending month. Returns True if an order was pinned from existing partials, else False (caller detects
    on first success). Partials store decoded features (not raw counts), so a mismatch cannot be re-
    decoded in place -- deleting + re-running is the only correct heal."""
    parts = TC._read_partials(tag)
    if not parts:
        return False
    with_bo = {m: tuple(r.get("bit_order", [])) for m, r in parts.items() if r.get("bit_order")}
    if not with_bo:
        return False
    canon = with_bo[min(with_bo)]                      # earliest month's order = deterministic canonical
    order["choice"] = canon
    pdir = TC._partials_dir(tag)
    removed = 0
    for m, bo in with_bo.items():
        if bo != canon:
            try:
                (pdir / f"m_{int(m):05d}.json").unlink(); removed += 1
            except OSError:
                pass
    if removed:
        log(f"    block {tag}: healed {removed} partial(s) with a stale bit-order -> canonical "
            f"{TC.NAMES.get(canon, canon)}; those months re-run this pass.", 1)
    else:
        log(f"    block {tag}: bit-order pinned from partials = {TC.NAMES.get(canon, canon)}", 1)
    return True


def run_block(prep, n, d, g, tau, L, inj_scale, device, window_months, max_inflight, K, tag,
             script_file, run_id):
    """Submit ALL window months for ONE block (concurrent, retry, resume-safe partials), auto-detect the
    bit-order once from the first month against a LOCAL exact reference, then return the (window x F)
    feature matrix + aligned months via the coverage gate. Mirrors build_cloud_rows but self-contained."""
    J, trotter = 1.0, 2
    done = TC._read_partials(tag)
    pending = [t for t in window_months if t not in done]
    order = {"choice": None}
    _pin_or_detect_order(tag, order)                   # heal drift + pin canonical order if partials exist
    if order["choice"] is not None:                    # a purge may have freed months -> recompute pending
        done = TC._read_partials(tag)
        pending = [t for t in window_months if t not in done]
    outage = {"consec_fail": 0, "tripped": False}
    _outage_n = int(CB.CLOUD_RETRY.get("outage_consec_fail", 5))
    _lock = __import__("threading").Lock()

    def _one(t):
        if outage["tripped"]:                            # sustained outage already detected -> no new work
            return t, None
        me = int(prep["month_end"][t])
        angles = TC._angles(prep, me, L, inj_scale)
        qasm = build_block_qasm(n, d, J, g, tau, trotter, angles)
        t0 = time.time()
        CB.log_job(str(script_file), run_id, "modular", f"{tag}_m{t}", "submitted", shots=K)
        _rt = CB.CLOUD_RETRY; maxtry = int(_rt["max_tries"])
        counts = None
        for attempt in range(1, maxtry + 1):
            try:
                counts = TC._run_shots(device, qasm, K); break   # shared submit path (real reason on fail)
            except Exception as e:
                CB.log_job(str(script_file), run_id, "modular", f"{tag}_m{t}", "failed",
                           attempt=attempt, wall_s=round(time.time() - t0, 1), error=str(e)[:500])
                if attempt == maxtry:
                    log(f"    block {tag}: month {t} FAILED after {maxtry} tries -> skipped "
                        "(resume re-runs just this month)", 1)
                    log(f"      reason: {str(e)[:500]}", 2)
                    with _lock:
                        outage["consec_fail"] += 1
                        if outage["consec_fail"] >= _outage_n and not outage["tripped"]:
                            outage["tripped"] = True
                            log(f"    block {tag}: OUTAGE DETECTED ({outage['consec_fail']} consecutive "
                                "months failed, no intervening success) -> stopping new submissions for "
                                "this block rather than grinding for hours. Partials are safe; re-run the "
                                "SAME command later to resume only the missing months.", 1)
                    return t, None
                time.sleep(min(_rt["backoff_cap_s"], _rt["backoff_base_s"] * (2 ** (attempt - 1))))
        with _lock:
            outage["consec_fail"] = 0
            if order["choice"] is None:                     # detect bit-order once, vs a LOCAL exact reference
                f_exact, FV = FC.exact_features(d, n, g, tau, angles)
                best = min(((rs, ri) for rs in (False, True) for ri in (False, True)),
                           key=lambda o: np.linalg.norm(TC.shot_correlators(counts, d, n, *o) - f_exact))
                order["choice"] = best
                log(f"    block {tag}: bit-order = {TC.NAMES.get(best, best)}", 1)
        f = np.asarray(TC.shot_correlators(counts, d, n, *order["choice"]), float)
        CB.log_job(str(script_file), run_id, "modular", f"{tag}_m{t}", "returned",
                   wall_s=round(time.time() - t0, 1), shots=K)
        TC._write_partial(tag, t, {
            "ts": time.time(), "schema_version": "1.0.0", "tag": tag, "d": d, "Q": n, "K": K,
            "month_index": int(t), "month_end": me, "bit_order": list(order["choice"]),
            "n_features": int(f.shape[0]), "feat": f.tolist(), "status": "ran",
            "script": str(script_file), "script_version": __version__})
        return t, f

    if pending:
        t0 = pending[0]
        try:
            _one(t0)
        except Exception as e:
            log(f"    block {tag}: month {t0} ERROR: {str(e)[:100]}", 1)
        rest = pending[1:]
        if rest:
            with ThreadPoolExecutor(max_workers=max(1, max_inflight)) as ex:
                futs = {ex.submit(_one, t): t for t in rest}
                for fu in as_completed(futs):
                    try:
                        fu.result()
                    except Exception as e:
                        log(f"    block {tag}: submit ERROR: {type(e).__name__}: {str(e)[:100]}", 1)

    return TC.assemble_window_features(tag, window_months)      # coverage gate; raises if incomplete


def run_block_batched(prep, n, d, g, tau, L, inj_scale, device, window_months, K, tag,
                      script_file, run_id, batch, cap):
    """Same result as run_block, but submits `batch` months per device.run(...) call (the batch lever)
    instead of one job per month. Resume-safe (skips months already in partials), bit-order detected once
    from the first completed circuit, per-batch retry + outage breaker. Falls back to per-month inside a
    failed batch so ONE bad month can't strand a whole group."""
    J, trotter = 1.0, 2
    done = TC._read_partials(tag)
    order = {"choice": None}
    _pin_or_detect_order(tag, order)                   # heal drift + pin canonical order if partials exist
    done = TC._read_partials(tag)                       # re-read: a purge may have freed months
    pending = [t for t in window_months if t not in done]
    if not pending:
        return TC.assemble_window_features(tag, window_months)
    consec_fail = 0
    _rt = CB.CLOUD_RETRY
    maxtry = int(_rt["max_tries"]); outage_n = int(_rt.get("outage_consec_fail", 5))

    def _detect_order(month_t, counts0):
        me0 = int(prep["month_end"][month_t]); ang0 = TC._angles(prep, me0, L, inj_scale)
        f_exact, _FV = FC.exact_features(d, n, g, tau, ang0)
        best = min(((rs, ri) for rs in (False, True) for ri in (False, True)),
                   key=lambda o: np.linalg.norm(TC.shot_correlators(counts0, d, n, *o) - f_exact))
        order["choice"] = best
        log(f"    block {tag}: bit-order = {TC.NAMES.get(best, best)}", 1)

    def _save(month_t, counts):
        me = int(prep["month_end"][month_t])
        f = np.asarray(TC.shot_correlators(counts, d, n, *order["choice"]), float)
        TC._write_partial(tag, month_t, {
            "ts": time.time(), "schema_version": "1.0.0", "tag": tag, "d": d, "Q": n, "K": K,
            "month_index": int(month_t), "month_end": me, "bit_order": list(order["choice"]),
            "n_features": int(f.shape[0]), "feat": f.tolist(), "status": "ran",
            "script": str(script_file), "script_version": __version__})

    for g0 in range(0, len(pending), batch):
        grp = pending[g0:g0 + batch]
        qasms = [build_block_qasm(n, d, J, g, tau, trotter,
                                  TC._angles(prep, int(prep["month_end"][t]), L, inj_scale)) for t in grp]
        t0 = time.time()
        CB.log_job(str(script_file), run_id, "modular", f"{tag}_b{grp[0]}-{grp[-1]}", "submitted", shots=K)
        counts_list = None
        for attempt in range(1, maxtry + 1):
            try:
                counts_list = TC._run_shots_batch(device, qasms, K, cap); break
            except Exception as e:
                CB.log_job(str(script_file), run_id, "modular", f"{tag}_b{grp[0]}-{grp[-1]}", "failed",
                           attempt=attempt, wall_s=round(time.time() - t0, 1), error=str(e)[:500])
                if attempt == maxtry:
                    log(f"    block {tag}: batch [{grp[0]}..{grp[-1]}] FAILED after {maxtry} tries", 1)
                    log(f"      reason: {str(e)[:500]}", 2)
                time.sleep(min(_rt["backoff_cap_s"], _rt["backoff_base_s"] * (2 ** (attempt - 1))))
        if counts_list is None:                              # whole batch failed -> isolate per month
            log(f"    block {tag}: isolating batch [{grp[0]}..{grp[-1]}] month-by-month...", 1)
            any_ok = False
            for t, q in zip(grp, qasms):
                try:
                    c = TC._run_shots(device, q, K, cap)
                    if order["choice"] is None:
                        _detect_order(t, c)
                    _save(t, c); any_ok = True
                except Exception as e:
                    log(f"      month {t} FAILED -> skipped: {str(e)[:300]}", 2)
            consec_fail = 0 if any_ok else consec_fail + 1
            if consec_fail >= outage_n:
                log(f"    block {tag}: OUTAGE DETECTED ({consec_fail} batches with no success) -> stopping; "
                    "resume the SAME command to retry only missing months.", 1)
                return TC.assemble_window_features(tag, window_months)
            continue
        consec_fail = 0
        if order["choice"] is None:
            _detect_order(grp[0], counts_list[0])
        for t, c in zip(grp, counts_list):
            _save(t, c)
        CB.log_job(str(script_file), run_id, "modular", f"{tag}_b{grp[0]}-{grp[-1]}", "returned",
                   wall_s=round(time.time() - t0, 1), shots=K)
        log(f"    block {tag}: batch [{grp[0]}..{grp[-1]}] ({len(grp)} months) done in "
            f"{time.time() - t0:.1f}s  ({(time.time() - t0) / len(grp):.1f}s/month)", 1)

    return TC.assemble_window_features(tag, window_months)


def auto_decompose(total_q, unit=5):
    n = total_q // unit
    rem = total_q - n * unit
    blocks = [unit] * n
    if rem:
        blocks[-1] += rem
    return blocks


def f_for(blocks):
    return sum(n * (n + 1) // 2 for n in blocks)


def main():
    ap = argparse.ArgumentParser(description="Modular QRC: N independent blocks, concatenated features")
    ap.add_argument("--device", default="aws:aws:sim:sv1",
                    help="SV1 = reliable for dense blocks. qir-sv is FREE but ~30min/dense-Q10 job "
                         "(sparse sim chokes on full entanglement) -- use it only for sparse/reference.")
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--total-q", dest="total_q", type=int, default=None)
    ap.add_argument("--blocks", default=None, help="explicit comma-separated block sizes, e.g. '10,10'")
    ap.add_argument("--g", type=float, default=CB.G_DEFAULT)
    ap.add_argument("--tau", type=float, default=0.30)
    ap.add_argument("--L", type=int, default=22)
    ap.add_argument("--inj-scale", dest="inj_scale", type=float, default=0.44)
    ap.add_argument("--K", type=int, default=2000)
    ap.add_argument("--n-train", dest="n_train", type=int, default=CB.REFIT_WINDOW["n_train"])
    ap.add_argument("--n-test", dest="n_test", type=int, default=CB.REFIT_WINDOW["n_test"])
    ap.add_argument("--anchor-q", dest="anchor_q", type=int, default=6)
    ap.add_argument("--max-inflight", dest="max_inflight", type=int, default=8)
    ap.add_argument("--batch", type=int, default=1,
                    help="months per device.run() call. 1 = proven per-month path (default; use with "
                         "--max-inflight 4). >1 batches (fewer round-trips) but SV1 runs them as N tasks "
                         "anyway and lists >~15 can hit a 30s job-creation timeout; keep <=10 if used.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    ap.add_argument("--sv1-cr-per-min", dest="sv1_cr_per_min", type=float, default=7.50,
                    help="SV1 per-minute credit rate, for the cost projection (default 7.50)")
    ap.add_argument("--est-min-per-block", dest="est_min_per_block", type=float, default=90.5,
                    help="minutes/block estimate for the projection, from the Q20 historical run "
                         "(21721.5s / 4 blocks = 90.5 min/block, 220 months) -- override if your "
                         "config differs")
    ap.add_argument("--confirm", action="store_true",
                    help="REQUIRED to actually submit to a real (non-free) device. Without this, "
                         "prints the cost projection and stops -- no network call, no spend.")
    a = ap.parse_args()

    if a.blocks:
        blocks = [int(x) for x in a.blocks.split(",") if x.strip()]
    elif a.total_q:
        blocks = auto_decompose(a.total_q, unit=5)
    else:
        log("  need --total-q (auto-decompose) or --blocks (explicit list)", 0); return
    total_q = sum(blocks)
    F_total_expected = f_for(blocks)

    # ---- cost projection + confirmation gate (added: this script had none before, unlike every
    # other spend-touching script in this project; SV1 bills per-MINUTE, not per-shot/task, and
    # the projected cost here is large enough to warrant an explicit stop-and-check) ----
    is_free_device = "qir-sv" in a.device or "sim:qir" in a.device
    if not is_free_device:
        est_min = a.est_min_per_block * len(blocks)
        est_cr = est_min * a.sv1_cr_per_min
        log("=" * 92)
        log(f"  COST PROJECTION (device={a.device}, NOT free): {len(blocks)} blocks x "
            f"~{a.est_min_per_block:.1f} min/block (from the Q20 historical rate) "
            f"= ~{est_min:.0f} min (~{est_min/60:.1f} hours)")
        log(f"  at {a.sv1_cr_per_min:.2f} credits/min -> ~{est_cr:.0f} credits projected. "
            f"This is an ESTIMATE from one historical data point (Q20), not a guarantee.")
        log("=" * 92)
        if not a.confirm:
            log("  DRY RUN ONLY -- no network call made, nothing submitted, $0 spent.")
            log("  To actually submit: add --confirm")
            return
        log(f"  --confirm passed -- proceeding with real submission to {a.device}.")

    started = time.time(); run_id = CB.new_run_id()
    log("=" * 92)
    log(f"F MODULAR LADDER  v{__version__}   device={CB.device_tag(a.device)}  blocks={blocks}  "
        f"total_Q={total_q}  F_expected={F_total_expected}  K={a.K}")
    log("=" * 92)
    log(f"  XAI> {len(blocks)} INDEPENDENT reservoir blocks (sizes {blocks}), each submitted concurrently "
        "on the cloud, resume-safe partials, bit-order auto-detected per block; features concatenated and "
        f"scored with the ladder's own readout. F={F_total_expected} (vs monolithic Q{total_q} which would "
        f"need {total_q * (total_q + 1) // 2}).", 1)
    if any(n > 15 for n in blocks):
        log(f"  NOTE: block size(s) {[n for n in blocks if n > 15]} exceed our validated <=15q range.", 1)

    tag_root = f"modular_{CB.device_tag(a.device)}_d{a.d}_{'-'.join(map(str, blocks))}_K{a.K}"
    if a.seed != 42:
        # FIX (v1.1.9): without this, --seed only changed the final Ridge scoring step -- the
        # circuit itself is fully deterministic (angles come from real market data, never seed),
        # so a different seed would silently resume/rescore the SAME seed-42 partials instead of
        # submitting genuinely new circuits. Tagging by seed forces fresh submission -> fresh SV1
        # shot sampling -> a real second reading, not a re-fit of the same measurement.
        tag_root += f"_s{a.seed}"
    prep = TC.prep_once(a.v3_npz)
    log(f"  prep ready: T={prep['T']} months", 1)

    device, cap = TC.load_device(a.device)
    log(f"  device loaded: {getattr(device, 'id', a.device)}  shot_cap={cap}", 1)

    log(f"  anchor Q={a.anchor_q} (exact, local) -> valid months for the window", 1)
    _, valid_months = TC.exact_features(prep, a.d, a.anchor_q, a.g, a.tau, a.L, a.inj_scale, workers=8)
    window = TC.refit_window_months(prep, a.n_train, a.n_test, valid_months)
    log(f"  window: {a.n_train}tr+{a.n_test}te -> {len(window)} months", 1)

    block_mats = []
    for bi, n in enumerate(blocks):
        btag = f"{tag_root}_blk{bi}Q{n}"
        log(f"  --- block {bi} (Q={n}, {n * (n + 1) // 2} features) ---", 1)
        try:
            if a.batch and a.batch > 1:
                F_win, aligned = run_block_batched(prep, n, a.d, a.g, a.tau, a.L, a.inj_scale, device,
                                                   window, a.K, btag, _HERE, run_id, a.batch, cap)
            else:
                F_win, aligned = run_block(prep, n, a.d, a.g, a.tau, a.L, a.inj_scale, device, window,
                                           a.max_inflight, a.K, btag, _HERE, run_id)
        except RuntimeError as e:
            log(f"  block {bi} INCOMPLETE: {str(e)[:120]}", 1)
            log(f"  re-run the SAME command to resume -- partials saved under logs/refit_partials/{btag}/", 1)
            return
        log(f"  block {bi}: F={F_win.shape[1]}, {len(aligned)}/{len(window)} months complete", 1)
        block_mats.append((F_win, aligned))

    aligned_ref = block_mats[0][1]
    F_win_combined = np.concatenate([m for m, _ in block_mats], axis=1)
    log(f"  CONCATENATED: F_total={F_win_combined.shape[1]} across {len(blocks)} blocks, "
        f"{len(aligned_ref)} months", 1)

    T = prep["Z"].shape[0]
    Fd = np.zeros((T, F_win_combined.shape[1]))
    for i, m in enumerate(aligned_ref):
        Fd[m] = F_win_combined[i]
    ql, sc = TC.score(prep, Fd, window, a.seed)
    har = CB.DEFAULT_WALL["HAR-RV"][0]; esn = CB.DEFAULT_WALL["ESN"][0]
    log("=" * 92)
    log(f"  MODULAR Q{total_q} (blocks={blocks})  colDSB = {ql:.4f}   vs HAR {har:.4f} "
        f"({100 * (ql - har) / har:+.1f}%)   vs ESN {esn:.4f} ({100 * (ql - esn) / esn:+.1f}%)", 0)

    CB.log_ladder_row(f"{a.device}(modular)", a.d, total_q, a.K, len(window), ql,
                      round(time.time() - started, 1), status="ran",
                      tag=f"modular:blocks={blocks}:F={F_win_combined.shape[1]}")
    log(f"  appended to {CB.LADDER_CSV}  (tag records the block decomposition for Table L1)", 1)
    TC.run_summary(str(_HERE), run_id, a.device, started, d=a.d, Q=total_q, K=a.K, status="ran",
                   notes=f"modular blocks={blocks} F={F_win_combined.shape[1]} colDSB={ql:.4f}")


if __name__ == "__main__":
    main()
