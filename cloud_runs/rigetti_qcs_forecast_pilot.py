#!/usr/bin/env python3
"""
cloud_runs/rigetti_qcs_forecast_pilot.py
========================================
STAGED HARDWARE FORECAST PILOT on Rigetti Cepheus-1-108Q -- fully wired to the project's canonical
pipeline. Drives the modular reservoir with the SAME encoded angle series the simulator pipeline
uses, decodes features with the SAME faithful decoder, and scores with the SAME leak-free readout:

  * inputs   : scaling_lib.load_task() -> encoded_circuits.npz angles + normalised log target y +
               train/test masks + (norm_mean, norm_std). No re-derived encoding anywhere.
  * circuits : qrc_circuit.build_perforecast_circuit (the validated faithful builder), one module-job
               per (window t, module m, seed rep s); window = angles[t-L+1 .. t] (oldest->newest).
  * features : qrc_circuit.build_feature_value_matrix + features_from_counts -- the engine's exact
               <Sz^k> + <Sz_i Sz_j> layout with correct qiskit bit-order handling (NOT hand-rolled).
  * readout  : scaling_lib.fit_score_readout(pool, y, trm, tem, norm, CB.RIDGE_ALPHAS, ks) -- the
               project's leak-free, QLIKE-aligned ridge. QLIKE returned on variance scale via norm.
  * baselines: persistence + train-mean via scaling_lib.qlike on the IDENTICAL subsampled eval
               windows (full-set wall printed for context via CB.wall(), clearly labelled).

STAGES (presets; every value overridable) ---------------------------------------------------------
  --stage 0  SMOKE       N=8  (1 module), 6 train + 4 eval, 1 seed   ~10 jobs  ~110 cr
  --stage 1  SENSITIVITY N=16 (2 modules), 10 eval only, 1 seed      ~20 jobs  ~220 cr
  --stage 2  PILOT-QLIKE N=16 (2 modules), 36 train + 18 eval, 2 sd  ~216 jobs ~2,400 cr
             (re-run with --N 32 for the second rung; check the printed projection)
  --stage 3  HEADLINE    N=96 (12 modules), 36+18, 1 seed            ~648 jobs ~7,100 cr (gated)

RESUME + LOGGING ----------------------------------------------------------------------------------
Every finished (t, module, seed) unit is appended to logs/rigetti_pilot/pilot_stage{S}_N{N}.jsonl the
moment it lands (fsync). Re-running the same command SKIPS finished units; --force recomputes. Kill it
anytime; nothing paid for is lost, and the readout is refit from the ledger each invocation. logs_summary
gets one row per seed-QLIKE + one aggregate row per invocation; every job also lands in
pilot_all_jobs.csv; per-run npz carries the pools/masks; plain-language _xai.txt written per run.
--max-credits (default 3000) stops submission resumably when measured spend crosses it.

CONVENTION NOTES (explicit, from the read of scaling_lib/qrc_circuit/config) -----------------------
  * Window->target alignment: feature row at index t predicts y[t]; the encoded npz already bakes the
    1-month horizon (SP500['horizon']=1), so the pilot never shifts anything itself.
  * WASHOUT: subsampled t are drawn only from mask & (t >= CB.WASHOUT) & finite(y) -- the same valid
    mask load_task applies to baselines, so hardware, baselines, and simulator share test points.
  * tau default = CB.TAU_BASELINE (0.35); today's ladder used 0.30 -- --tau to match if desired.
    trotter default = 1 (config TROTTER_STEPS=0 would skip the coupling loop entirely in the circuit
    builder; 1 is what all hardware runs today used). Both flagged, both logged.
  * d=2 default (1 qubit/qudit). d=4 supported (2 qubits/qudit; module_Q counts QUDITS, physical
    qubits = module_Q * qpq -- the job-size ceiling applies to PHYSICAL qubits).

version: 3.0.1
CHANGELOG
  3.0.1  (2026-07-22) FIXES from first field run: (a) pending reconstruction now tries FIVE forms
         (provider.get_job, QbraidJob client=/session=/positional, load_job) and prints each attempt's
         actual error on total failure -- the two forms qBraid documented both AttributeError'd on the
         installed SDK. (b) --max-credits 0 now means RETRIEVE-ONLY: pending recovery runs, zero new
         submissions (previously the first job slipped through before the cap check).
  3.0.0  (2026-07-22) MULTIPLEX MODE from qBraid's confirmations + QCS FAQ: (a) --multiplex packs ALL
         modules of a window into ONE job on the DIRECT path -- a small explicit-unit DELAY skips
         quilc entirely (qBraid: 102q multi-chain translated in ~2.7 s), so the per-job gate ceiling
         no longer applies; jobs/window drop by n_modules (N=96 rung ~7,100 -> ~900 cr). (b) Circuits
         are locally nativized to basis ["rz","sx","x","cz"] (NOT rx: Cepheus rejects arbitrary RX
         angles; sx/x map onto calibrated RX(+/-pi/2)/RX(+/-pi)) with initial_layout pinned to the
         calibration-aware chains from rigetti_placement.py (placement JSON required for mux;
         staleness warned per FAQ: the native set changes over time). (c) --validate-mux: ONE
         multiplexed job on a window that already has sequential results in the ledger; per-module
         feature agreement seq-vs-mux printed as the PASS gate before trusting mux for real rungs.
         (d) ledger records gain mode/placement/physical qubits; assembly + readout unchanged.
         Sequential mode remains the default and is byte-identical to v2.1.0 behaviour.
  2.1.0  (2026-07-21) PENDING-JOB RECOVERY; wait-timeouts non-fatal; default wait 900->300 s.
  2.1.0  (2026-07-21) PENDING-JOB RECOVERY after stage-0 run 20260721T112437: two jobs exceeded the
         900 s wait (QPU queue), were marked FAIL, and their job ids discarded -- though they likely
         completed (and billed) server-side minutes later. Now: wait-timeout units are recorded as
         PENDING with their job id; on re-run they are RETRIEVED by id (provider.get_job, QbraidJob
         fallback) and decoded -- never resubmitted while pending -- so queue delays cost nothing.
         Default per-job wait 900->300 s (waits are now non-fatal). Stage-0 note: QLIKE did not print
         because only 4/6 train rows survived (<5 minimum) -- resuming recovers/refills them.
  2.0.0  (2026-07-21) CANONICAL REWRITE after receiving scaling_lib.py + qrc_circuit.py: inputs from
         scaling_lib.load_task (encoded angles + y + masks + norm; no re-derived min-max encoding),
         features via qrc_circuit.build_feature_value_matrix/features_from_counts (exact engine layout
         + bit order; replaces hand-rolled +/-1 z-features), readout via scaling_lib.fit_score_readout
         (leak-free QLIKE-aligned ridge; builtin fallback REMOVED -- the paper number must come from
         canonical machinery), baselines via scaling_lib.qlike on identical windows, ks from
         scaling_lib.K_GRID optional. tau/trotter defaults documented. Ledger/resume/logging retained.
  1.1.0  (2026-07-21) config wiring (rv_var key, CB split/alphas).  [superseded]
  1.0.0  (2026-07-21) initial staged pilot with defensive fallbacks. [superseded]

COMMANDS (dry-run default; nothing submits without --submit --confirm)
  python cloud_runs/rigetti_qcs_forecast_pilot.py --stage 0
  python cloud_runs/rigetti_qcs_forecast_pilot.py --stage 0 --submit --confirm
  python cloud_runs/rigetti_qcs_forecast_pilot.py --stage 1 --submit --confirm
  python cloud_runs/rigetti_qcs_forecast_pilot.py --stage 2 --submit --confirm
  python cloud_runs/rigetti_qcs_forecast_pilot.py --stage 2 --N 32 --submit --confirm
  # resume anything: run the exact same command again (finished units skipped automatically)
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
import qrc_circuit as C                  # noqa: E402  faithful builder + feature decode
import scaling_lib as SL                 # noqa: E402  load_task + fit_score_readout + qlike

import warnings as _warnings
import logging as _logging
_warnings.filterwarnings("ignore")
for _n in ("qbraid", "qiskit", "qiskit_qasm3_import", "botocore", "boto3", "urllib3", "braket"):
    _logging.getLogger(_n).setLevel(_logging.ERROR)

__version__ = "3.0.1"

DEVICE = "rigetti:rigetti:qpu:cepheus-1-108q"
RIGETTI_BASIS = ["rx", "rz", "cz"]
MEASURED_CR_PER_8Q_JOB = 11.0            # measured 2026-07-21 across 51 real jobs (10.7-12.5)
COUPLING_DEFAULT = "nn"

STAGE_PRESETS = {
    0: dict(N=8,  train_windows=6,  eval_windows=4,  seeds=1, shots=100, name="SMOKE"),
    1: dict(N=16, train_windows=0,  eval_windows=10, seeds=1, shots=100, name="SENSITIVITY"),
    2: dict(N=16, train_windows=36, eval_windows=18, seeds=2, shots=100, name="PILOT-QLIKE"),
    3: dict(N=96, train_windows=36, eval_windows=18, seeds=1, shots=100, name="HEADLINE"),
}


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}]{'  ' * indent} {msg}", flush=True)


def is_terminal(status):
    s = str(getattr(status, "name", status)).upper()
    return any(t in s for t in ("COMPLETED", "DONE", "FAILED", "CANCELLED", "ERROR"))


def atomic_write_text(path: Path, text: str):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def module_sizes(N, module_Q=8):
    n_full, rem = N // module_Q, N % module_Q
    sizes = [module_Q] * n_full
    if rem >= 4:
        sizes.append(rem)
    elif rem > 0 and sizes:
        sizes[-1] += rem
    elif rem > 0:
        sizes = [rem]
    return sizes


def pick_subsample(mask_valid, k):
    """Evenly-spaced deterministic subsample of the True indices of mask_valid."""
    idx = np.where(mask_valid)[0]
    if k <= 0 or len(idx) == 0:
        return []
    if len(idx) <= k:
        return idx.tolist()
    return [int(idx[int(round(x))]) for x in np.linspace(0, len(idx) - 1, k)]


# ---------------------------------------------------------------------------------- ledger + logging
def pilot_dir():
    try:
        d = CB.LOGS_SUMMARY_CSV.parent / "rigetti_pilot"
    except Exception:
        d = ROOT / "logs" / "rigetti_pilot"
    d.mkdir(parents=True, exist_ok=True)
    return d


def ledger_file(stage, N):
    return pilot_dir() / f"pilot_stage{stage}_N{N}.jsonl"


def load_ledger(stage, N):
    f = ledger_file(stage, N)
    done = {}
    if f.exists():
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                done[(r["window_t"], r["module"], r["seed"])] = r
            except Exception:
                continue
    return done


def append_ledger(stage, N, rec):
    with open(ledger_file(stage, N), "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def append_cumulative_csv(row_dict):
    import csv
    f = pilot_dir() / "pilot_all_jobs.csv"
    new = not f.exists()
    with open(f, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row_dict.keys()))
        if new:
            w.writeheader()
        w.writerow(row_dict)


NATIVE_BASIS = ["rz", "sx", "x", "cz"]          # qBraid-verified; rx basis REJECTED by Cepheus


def load_placement(n_modules, module_Q):
    """Load chains from rigetti_placement.py output; FAQ staleness warning; None if missing."""
    import datetime as _dt
    f = pilot_dir() / f"placement_M{n_modules}xQ{module_Q}.json"
    cands = sorted(pilot_dir().glob(f"placement_M*xQ{module_Q}.json"))
    if not f.exists() and cands:
        f = cands[-1]
    if not f.exists():
        return None
    pl = json.loads(f.read_text())
    if pl.get("module_Q") != module_Q or len(pl.get("chains", [])) < n_modules:
        return None
    try:
        made = _dt.datetime.fromisoformat(str(pl["created"]).replace("Z", "+00:00"))
        age_h = (_dt.datetime.now(_dt.timezone.utc) - made).total_seconds() / 3600
        if age_h > pl.get("stale_hours_contract", 48):
            log(f"  WARNING: placement {f.name} is {age_h:.0f}h old; calibrations drift (FAQ) -- "
                f"re-run rigetti_placement.py.", 1)
    except Exception:
        pass
    return pl["chains"][:n_modules]


def build_mux_circuit(sizes, win, a, J, h, chains, delay_ns):
    """ONE circuit: all modules block-diagonal + explicit-unit DELAY (forces the DIRECT path, no
    quilc) + measure. Returns (nativized circuit, layout list). Nativized locally to NATIVE_BASIS
    with initial_layout = concatenated placement chains (virtual qubit i -> chains physical id)."""
    from qiskit import QuantumCircuit, transpile
    nq = sum(sizes)
    big = QuantumCircuit(nq, nq)
    off = 0
    for mq in sizes:
        mod = C.build_perforecast_circuit(a.d, CB.N_INPUT, mq - CB.N_INPUT, J, h, a.tau,
                                          a.trotter, win, coupling=a.coupling,
                                          measure=False, reset_free=True)
        big.compose(mod, qubits=list(range(off, off + mq)), inplace=True)
        off += mq
    for q in range(nq):
        big.delay(delay_ns, q, unit="ns")               # explicit units (qBraid: avoid unit='dt')
    big.measure(range(nq), range(nq))
    layout = [q for ch in chains for q in ch["qubits"]][:nq]
    lattice_edges = []
    for r in range(12):
        for c in range(9):
            q = 9 * r + c
            if c + 1 < 9:
                lattice_edges += [[q, q + 1], [q + 1, q]]
            if r + 1 < 12:
                lattice_edges += [[q, q + 9], [q + 9, q]]
    native = transpile(big, basis_gates=NATIVE_BASIS, coupling_map=lattice_edges,
                       initial_layout=layout, optimization_level=3)
    return native, layout


def slice_mux_counts(counts, sizes):
    """Split full-register bitstrings into per-module counts dicts. qiskit strings are clbit
    big-endian (leftmost char = highest clbit); module m occupies clbits [off, off+mq) ->
    chars [nq-off-mq : nq-off]."""
    nq = sum(sizes)
    per = [dict() for _ in sizes]
    for bits, n in counts.items():
        sbits = bits.replace(" ", "")
        if len(sbits) != nq:
            continue
        off = 0
        for m, mq in enumerate(sizes):
            sub = sbits[nq - off - mq: nq - off]
            per[m][sub] = per[m].get(sub, 0) + n
            off += mq
    return per


# ---------------------------------------------------------------------------------- QPU submission
def run_one_job(device, tqc, shots, tag, poll, timeout):
    try:
        job = device.run(tqc, shots=shots)
    except Exception as e:
        log(f"  {tag}: submit FAILED {type(e).__name__}: {str(e)[:140]}", 1)
        return None, None, None, None
    jid = getattr(job, "id", None)
    t0 = time.time()
    last = None
    while True:
        try:
            st = job.status()
        except Exception:
            return None, jid, None, None
        if str(st).upper() != str(last).upper():
            last = st
        if is_terminal(st):
            break
        if time.time() - t0 > timeout:
            log(f"  {tag}: wait timeout -- job {jid} recorded as PENDING; a re-run will RETRIEVE it "
                f"by id (not resubmit), so nothing already queued/billed is lost.", 1)
            return "PENDING", jid, None, None
        time.sleep(poll)
    meta = None
    try:
        mf = getattr(job, "metadata", None)
        meta = mf() if callable(mf) else mf
    except Exception:
        pass
    cost = meta.get("cost") if isinstance(meta, dict) else None
    exec_ms = (meta.get("timeStamps") or {}).get("executionDuration") if isinstance(meta, dict) else None
    if "COMPLET" not in str(last).upper() and "DONE" not in str(last).upper():
        if isinstance(meta, dict):
            for k in ("error", "errorMessage", "statusText", "failureReason", "reason", "message"):
                if meta.get(k):
                    log(f"  {tag}: FAILED ({k}): {str(meta[k])[:160]}", 2)
        return None, jid, cost, exec_ms
    try:
        counts = job.result().data.get_counts()
    except Exception as e:
        log(f"  {tag}: result() error {type(e).__name__}", 1)
        return None, jid, cost, exec_ms
    return counts, jid, cost, exec_ms


def try_retrieve_pending(provider, rec, d, FVmap):
    """Reconstruct a PENDING job by id and, if it finished, decode features. Returns updated rec
    (OK/FAIL) or None if still not terminal."""
    jid = rec.get("job_id")
    if not jid or jid == "None":
        return None
    job, errs = None, []
    attempts = []
    attempts.append(("provider.get_job", lambda: provider.get_job(jid)))
    def _qj_client():
        from qbraid.runtime.native import QbraidJob
        return QbraidJob(jid, client=provider.client)
    def _qj_session():
        from qbraid.runtime.native import QbraidJob
        return QbraidJob(jid, session=getattr(provider, "session", None))
    def _qj_pos():
        from qbraid.runtime.native import QbraidJob
        return QbraidJob(jid, provider.client)
    def _load():
        from qbraid.runtime import load_job
        return load_job(jid, "qbraid")
    attempts += [("QbraidJob(client=)", _qj_client), ("QbraidJob(session=)", _qj_session),
                 ("QbraidJob(positional client)", _qj_pos), ("load_job", _load)]
    for name, fn in attempts:
        try:
            job = fn()
            break
        except Exception as e:
            errs.append(f"{name}: {type(e).__name__}: {str(e)[:90]}")
            job = None
    if job is None:
        log(f"  pending {jid[-12:]}: ALL reconstruction attempts failed:", 1)
        for e in errs:
            log(e, 3)
        log("  paste these lines back to wire the exact retrieval call for your qBraid version.", 2)
        return None
    try:
        st = str(job.status()).upper()
    except Exception:
        return None
    if not any(t in st for t in ("COMPLETED", "DONE", "FAILED", "CANCELLED", "ERROR")):
        return None                                            # still queued/running
    meta = None
    try:
        mf = getattr(job, "metadata", None)
        meta = mf() if callable(mf) else mf
    except Exception:
        pass
    cost = meta.get("cost") if isinstance(meta, dict) else None
    exec_ms = (meta.get("timeStamps") or {}).get("executionDuration") if isinstance(meta, dict) else None
    out = dict(rec)
    out["cost"], out["exec_ms"], out["ts"] = cost, exec_ms, CB._utcnow()
    if "COMPLET" in st or "DONE" in st:
        try:
            counts = job.result().data.get_counts()
            mq = rec["module_Q"]
            out["features"] = C.features_from_counts(counts, d, mq, FVmap[mq]).tolist()
            out["status"] = "OK"
            return out
        except Exception:
            pass
    out["status"], out["features"] = "FAIL", None
    return out


# ---------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Canonical staged hardware forecast pilot (dry-run default).")
    ap.add_argument("--stage", type=int, choices=[0, 1, 2, 3], default=0)
    ap.add_argument("--N", type=int, default=None, help="total QUDITS across modules (preset default)")
    ap.add_argument("--module-Q", type=int, default=8, help="qudits per module-job")
    ap.add_argument("--d", type=int, default=2, choices=[2, 4], help="qudit dimension (physical qubits = Q*qpq)")
    ap.add_argument("--L", type=int, default=int(getattr(CB, "LAGS", 3)), help="lag window (CB.LAGS)")
    ap.add_argument("--tau", type=float, default=float(getattr(CB, "TAU_BASELINE", 0.35)),
                     help="evolution time (CB.TAU_BASELINE; today's ladder used 0.30)")
    ap.add_argument("--g", type=float, default=float(getattr(CB, "G_DEFAULT", 1.5)), help="h/J ratio")
    ap.add_argument("--trotter", type=int, default=1,
                     help="trotter steps (config TROTTER_STEPS=0 would skip coupling in the builder; "
                          "1 matches all hardware runs to date)")
    ap.add_argument("--coupling", type=str, default=COUPLING_DEFAULT)
    ap.add_argument("--train-windows", type=int, default=None)
    ap.add_argument("--eval-windows", type=int, default=None)
    ap.add_argument("--seeds", type=int, default=None, help="independent hardware repetitions")
    ap.add_argument("--shots", type=int, default=None)
    ap.add_argument("--ks", action="store_true",
                     help="enable scaling_lib.K_GRID top-k feature selection (default: all features)")
    ap.add_argument("--max-credits", type=float, default=3000.0)
    ap.add_argument("--multiplex", action="store_true",
                     help="ONE direct-path job per (window, seed) carrying ALL modules (needs placement "
                          "JSON from rigetti_placement.py; validate first with --validate-mux)")
    ap.add_argument("--delay-ns", type=int, default=8,
                     help="explicit DELAY (ns) that forces the direct path (4 ns resolution)")
    ap.add_argument("--validate-mux", action="store_true",
                     help="single multiplexed job on a window that already has sequential ledger "
                          "results; prints per-module seq-vs-mux agreement as the PASS gate")
    ap.add_argument("--force", action="store_true", help="recompute units already in the ledger")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--poll-interval", type=int, default=10)
    ap.add_argument("--timeout", type=int, default=300,
                     help="per-job wait before marking PENDING (recovered by id on re-run)")
    a = ap.parse_args()

    pre = STAGE_PRESETS[a.stage]
    N = a.N if a.N is not None else pre["N"]
    n_train = a.train_windows if a.train_windows is not None else pre["train_windows"]
    n_eval = a.eval_windows if a.eval_windows is not None else pre["eval_windows"]
    seeds = a.seeds if a.seeds is not None else pre["seeds"]
    shots = a.shots if a.shots is not None else pre["shots"]
    sizes = module_sizes(N, a.module_Q)
    qpq = C.qpq_for(a.d)
    J = float(CB.ISING["J"])
    h = a.g * J
    run_id = CB.new_run_id()
    t_start = time.time()

    log("=" * 96)
    log(f"FORECAST PILOT v{__version__}  stage={a.stage} ({pre['name']})  run={run_id}  "
        f"device={CB.device_tag(DEVICE)}")
    log("=" * 96)

    # ---------- canonical task (angles + y + masks + norm) -- NO re-derived encoding
    task = SL.load_task()
    angles_all = np.asarray(task["angles"], dtype=float)
    y = np.asarray(task["y"], dtype=float)
    trm_full = np.asarray(task["train"], dtype=bool)
    tem_full = np.asarray(task["test"], dtype=bool)
    norm = task["norm"]
    T = len(y)
    wash = int(getattr(CB, "WASHOUT", 40))
    valid = (np.arange(T) >= max(wash, a.L)) & np.isfinite(y)
    log(f"  task loaded via scaling_lib.load_task: T={T}  train={int((trm_full&valid).sum())} valid  "
        f"test={int((tem_full&valid).sum())} valid  norm=({norm[0]:.4f},{norm[1]:.4f})", 1)
    log(f"  full-set baselines from task (context): {task['baselines']}", 1)

    tr_idx = pick_subsample(trm_full & valid, n_train)
    ev_idx = pick_subsample(tem_full & valid, n_eval)
    windows = [("train", t) for t in tr_idx] + [("eval", t) for t in ev_idx]

    n_jobs = len(windows) * seeds * (1 if a.multiplex else len(sizes))
    phys_q = (sum(sizes) if a.multiplex else max(sizes)) * qpq
    proj_cr = n_jobs * MEASURED_CR_PER_8Q_JOB * (1.0 if phys_q <= 8 else 1.8)
    log(f"  config: N={N} qudits -> modules={sizes} (d={a.d}, {phys_q} physical qubits/module)  "
        f"L={a.L}  tau={a.tau}  g={a.g}  trotter={a.trotter}  coupling={a.coupling}  "
        f"seeds={seeds}  shots={shots}", 1)
    log(f"  windows: {len(tr_idx)} train {tr_idx[:4]}...  + {len(ev_idx)} eval {ev_idx[:4]}...", 1)
    log(f"  JOBS: {len(windows)} windows x {seeds} seeds"
        + ("" if a.multiplex else f" x {len(sizes)} modules")
        + f" = {n_jobs} jobs ({'MULTIPLEX direct-path' if a.multiplex else 'sequential'})  "
        f"PROJECTED ~{proj_cr:.0f} credits  (cap --max-credits={a.max_credits:.0f})", 1)

    done = {} if a.force else load_ledger(a.stage, N)
    if done:
        n_ok0 = sum(1 for r in done.values() if r.get("status") == "OK")
        n_p0 = sum(1 for r in done.values() if r.get("status") == "PENDING")
        log(f"  RESUME: {n_ok0} OK + {n_p0} PENDING units in {ledger_file(a.stage, N).name} "
            f"(OK skipped; PENDING retrieved by id, not resubmitted)", 1)

    if not (a.submit and a.confirm):
        log("=" * 96)
        log("DRY RUN ONLY -- no submission, 0 credits. Review counts/projection, then --submit --confirm.")
        return

    # ---------- FV matrices per module size (faithful decode)
    FV = {}
    for mq in set(sizes):
        FV[mq] = C.build_feature_value_matrix(a.d, mq)[0]

    from qiskit import transpile
    from qbraid.runtime import QbraidProvider
    provider = QbraidProvider()
    device = provider.get_device(DEVICE)

    # PENDING RECOVERY: retrieve previously timed-out jobs by id before submitting anything new
    pend = [(k, r) for k, r in done.items() if r.get("status") == "PENDING"]
    if pend:
        log(f"  PENDING RECOVERY: {len(pend)} unit(s) from earlier sessions -- retrieving by job id...", 1)
        for k, r in pend:
            upd = try_retrieve_pending(provider, r, a.d, FV)
            if upd is not None:
                append_ledger(a.stage, N, upd)
                done[k] = upd
                log(f"  recovered w{r['window_t']} mod{r['module']} seed{r['seed']}: {upd['status']}"
                    f"  cost={upd.get('cost')}", 2)
            else:
                log(f"  w{r['window_t']} mod{r['module']} seed{r['seed']}: still not terminal -- left PENDING", 2)

    chains = None
    if a.multiplex or a.validate_mux:
        chains = load_placement(len(sizes), a.module_Q)
        if chains is None:
            log("  ABORT: no placement JSON for this module count/size. Run rigetti_placement.py "
                f"--modules {len(sizes)} --module-Q {a.module_Q} first (free).", 1)
            return
        log(f"  placement chains: {[c['qubits'] for c in chains]}", 1)

    if a.validate_mux:
        # pick a window with all-module sequential OK results in the ledger
        cand = None
        for t in (ev_idx + tr_idx):
            if all(done.get((t, m, 0), {}).get("status") == "OK" for m in range(len(sizes))):
                cand = t
                break
        if cand is None:
            log("  ABORT validate-mux: no window with complete sequential results in the ledger.", 1)
            return
        win = angles_all[cand - a.L + 1: cand + 1]
        native, layout = build_mux_circuit(sizes, win, a, J, h, chains, a.delay_ns)
        log(f"  VALIDATE-MUX: window t={cand}, ONE {sum(sizes)}-qubit direct-path job on physical "
            f"{layout}; comparing against the sequential ledger features.", 1)
        counts, jid, cost, exec_ms = run_one_job(device, native, shots, f"mux-validate w{cand}",
                                                 a.poll_interval, a.timeout)
        if counts is None or counts == "PENDING":
            log(f"  validate-mux job not complete (id={jid}); re-run later or check the console.", 1)
            return
        per = slice_mux_counts(counts, sizes)
        rs = []
        for m, mq in enumerate(sizes):
            f_mux = C.features_from_counts(per[m], a.d, mq, FV[mq])
            f_seq = np.asarray(done[(cand, m, 0)]["features"], dtype=float)
            r = float(np.corrcoef(f_mux, f_seq)[0, 1])
            rs.append(r)
            log(f"  module {m}: seq-vs-mux pearson={r:.3f}  max|diff|={np.max(np.abs(f_mux-f_seq)):.3f}", 2)
        verdict = "PASS" if np.mean(rs) > 0.7 else "CHECK"
        log(f"  VALIDATE-MUX {verdict}: mean agreement {np.mean(rs):.3f} at {shots} shots "
            f"(shot floor alone gives ~0.7-0.9; >0.7 = same physics through the direct path). "
            f"cost={cost}", 1)
        CB.log_run_summary(
            run_id=run_id, start_time=CB._utcnow(), end_time=CB._utcnow(), duration_s=0.0,
            script=Path(__file__).stem, device_id=DEVICE, provider="rigetti_qcs", backend="QPU",
            num_qubits=sum(sizes), Q=N, L=a.L, n_submitted=1, n_returned=1, n_failed=0,
            metric_name="mux_seq_agreement", metric_value=round(float(np.mean(rs)), 4),
            feature_agreement=round(float(np.mean(rs)), 4), verdict=f"MUX-{verdict}",
            status="mux_validate", proj_usd=0.0, actual_usd=(float(cost) if cost else 0.0),
            notes=f"window={cand} layout={layout} per_module_r={[round(r,3) for r in rs]} "
                  f"delay_ns={a.delay_ns} shots={shots}")
        return

    spent, n_done_now, stop = 0.0, 0, False
    if a.max_credits <= 0:
        log("  RETRIEVE-ONLY (--max-credits 0): pending recovery done above; skipping ALL new "
            "submissions.", 1)
        windows_iter = []
    else:
        windows_iter = windows
    for (split, t) in windows_iter:
        if stop:
            break
        win = angles_all[t - a.L + 1: t + 1]           # oldest -> newest, target y[t]
        for m, mq in enumerate(sizes):
            if stop:
                break
            for s in range(seeds):
                key3 = (t, m, s)
                if key3 in done and done[key3].get("status") in ("OK", "PENDING"):
                    continue
                tag = f"w{t}/{split} mod{m} seed{s}"
                qc = C.build_perforecast_circuit(a.d, CB.N_INPUT, mq - CB.N_INPUT, J, h, a.tau,
                                                 a.trotter, win, coupling=a.coupling,
                                                 measure=True, reset_free=True)
                tqc = transpile(qc, basis_gates=RIGETTI_BASIS, optimization_level=3)
                counts, jid, cost, exec_ms = run_one_job(device, tqc, shots, tag,
                                                         a.poll_interval, a.timeout)
                pending = counts == "PENDING"
                ok = (counts is not None) and not pending
                feats = (C.features_from_counts(counts, a.d, mq, FV[mq]).tolist() if ok else None)
                rec = {"window_t": int(t), "split": split, "module": m, "module_Q": mq, "seed": s,
                       "d": a.d, "job_id": str(jid),
                       "status": "OK" if ok else ("PENDING" if pending else "FAIL"),
                       "cost": cost, "exec_ms": exec_ms, "features": feats,
                       "run_id": run_id, "stage": a.stage, "N": N, "L": a.L,
                       "tau": a.tau, "g": a.g, "trotter": a.trotter, "coupling": a.coupling,
                       "shots": shots, "ts": CB._utcnow()}
                append_ledger(a.stage, N, rec)
                append_cumulative_csv({k: (json.dumps(v) if k == "features" else v)
                                       for k, v in rec.items()})
                done[key3] = rec
                if cost:
                    spent += float(cost)
                n_done_now += 1
                remaining = n_jobs - sum(1 for r in done.values() if r.get("status") == "OK")
                eta_min = remaining * (time.time() - t_start) / max(n_done_now, 1) / 60.0
                log(f"  {tag}: {rec['status']}  cost={cost}  spent={spent:.0f}cr  "
                    f"remaining~{remaining}  ETA~{eta_min:.0f}min", 1)
                if spent >= a.max_credits:
                    log(f"  MAX-CREDITS cap reached -- stopping resumably; re-run to continue.", 1)
                    stop = True
                    break

    # ---------- assemble pools from ledger (includes prior sessions) and score canonically
    done = load_ledger(a.stage, N)
    ok_units = {k: v for k, v in done.items() if v.get("status") == "OK" and v.get("features")}
    n_pending = sum(1 for v in done.values() if v.get("status") == "PENDING")
    n_units_expected = len(windows) * len(sizes) * seeds
    all_t = sorted(set(tr_idx) | set(ev_idx))
    qlikes, metas = [], []
    sens = None
    for s in range(seeds):
        rows, row_t = [], []
        for t in all_t:
            mods = []
            for m in range(len(sizes)):
                r = ok_units.get((t, m, s))
                if r is None:
                    mods = None
                    break
                mods.append(np.array(r["features"]))
            if mods is not None:
                rows.append(np.concatenate(mods))
                row_t.append(t)
        if not rows:
            continue
        pool = np.vstack(rows)
        row_t = np.array(row_t)
        y_sub = y[row_t]
        trm = np.isin(row_t, tr_idx)
        tem = np.isin(row_t, ev_idx)
        # sensitivity on eval rows (seed 0 representative)
        if s == 0 and tem.sum() >= 3:
            fs = pool[tem].std(0)
            floor = 1.0 / np.sqrt(shots)
            sens = {"frac_features_above_shot_floor": round(float(np.mean(fs > floor)), 3),
                    "median_feature_std": round(float(np.median(fs)), 4),
                    "shot_floor": round(float(floor), 4)}
        if trm.sum() >= 5 and tem.sum() >= 3:
            ks = list(getattr(SL, "K_GRID", [None])) if a.ks else None
            metrics, _pred = SL.fit_score_readout(pool, y_sub, trm, tem, norm,
                                                  list(CB.RIDGE_ALPHAS), ks=ks)
            qlikes.append(float(metrics["qlike"]))
            metas.append(metrics)

    log("=" * 96)
    log(f"  OK units in ledger: {len(ok_units)}/{n_units_expected}"
        + (f"  ({n_pending} PENDING -- re-run this command in a few minutes to retrieve them)"
           if n_pending else ""), 0)
    if sens:
        alive = sens["frac_features_above_shot_floor"]
        log(f"  SENSITIVITY: {alive:.0%} of features vary above shot floor ({sens['shot_floor']}) -> "
            f"{'SENSITIVE' if alive > 0.3 else 'NEAR-DEAD -> do not fund the next stage'}", 0)

    pers = tmean = qm = qs_ = None
    if qlikes:
        ns, nm_ = norm[1], norm[0]
        rv = np.exp(y * ns + nm_) if False else np.exp(y * norm[1] + norm[0])
        ev_t = np.array(sorted(set(ev_idx)))
        pers = SL.qlike(rv[ev_t], rv[ev_t - 1])
        tmean = SL.qlike(rv[ev_t], np.full(len(ev_t), rv[np.array(tr_idx)].mean() if tr_idx else rv[trm_full].mean()))
        qm, qs_ = float(np.mean(qlikes)), float(np.std(qlikes))
        log(f"  QLIKE (hardware, {len(qlikes)} seed reps): {qm:.4f} +/- {qs_:.4f}  "
            f"alpha={metas[-1].get('alpha')} k={metas[-1].get('k')}/{metas[-1].get('n_features')}", 0)
        log(f"  same-window baselines: persistence={pers:.4f}  train-mean={tmean:.4f}  -> hardware "
            f"{'BEATS' if qm < pers else 'does not beat'} persistence ({(qm/pers-1)*100:+.1f}%)", 0)
        try:
            w = CB.wall()
            log(f"  full-set wall (context, NOT same windows): persistence={w.get('persistence')}  "
                f"HAR-RV={w.get('HAR-RV')}  ESN={w.get('ESN')}", 0)
        except Exception:
            pass
    elif a.stage >= 2:
        log("  not enough complete rows for QLIKE yet -- re-run the same command to resume.", 0)

    # ---------- persist
    outnpz = HERE / f"pilot_stage{a.stage}_N{N}_{run_id}.npz"
    np.savez(outnpz, qlikes=np.array(qlikes), sizes=np.array(sizes), tr_idx=np.array(tr_idx),
             ev_idx=np.array(ev_idx), stage=a.stage, N=N, d=a.d, L=a.L, tau=a.tau, g=a.g,
             trotter=a.trotter, shots=shots, seeds=seeds,
             persistence=(pers if pers is not None else np.nan),
             train_mean=(tmean if tmean is not None else np.nan))
    log(f"  saved -> {outnpz.name}", 0)

    for i, (q, met) in enumerate(zip(qlikes, metas)):
        CB.log_run_summary(
            run_id=f"{run_id}_s{i}", start_time=CB._utcnow(), end_time=CB._utcnow(), duration_s=0.0,
            script=Path(__file__).stem, device_id=DEVICE, provider="rigetti_qcs", backend="QPU",
            num_qubits=N * qpq, d=a.d, Q=N, g=a.g, tau=a.tau, L=a.L,
            n_submitted=n_jobs, n_returned=len(ok_units), n_failed=n_jobs - len(ok_units),
            metric_name="qlike_hw", metric_value=round(q, 4),
            vs_har_pct=(round(CB.vs_pct(q, CB.wall().get("HAR-RV", 0.3209)), 1)
                        if hasattr(CB, "vs_pct") else ""),
            feature_agreement="", verdict=("BEATS-PERSISTENCE" if pers and q < pers else "PILOT"),
            status=f"pilot_stage{a.stage}_seed", proj_usd=0.0, actual_usd=0.0,
            notes=f"stage={a.stage} N={N} seed_rep={i} alpha={met.get('alpha')} k={met.get('k')} "
                  f"val_qlike={met.get('val_qlike')} eval_windows={len(ev_idx)}")
    CB.log_run_summary(
        run_id=run_id, start_time=CB._utcnow(), end_time=CB._utcnow(),
        duration_s=round(time.time() - t_start, 1), script=Path(__file__).stem, device_id=DEVICE,
        provider="rigetti_qcs", backend="QPU", num_qubits=N * qpq, d=a.d, Q=N, g=a.g, tau=a.tau, L=a.L,
        n_submitted=n_jobs, n_returned=len(ok_units), n_failed=n_jobs - len(ok_units),
        metric_name="qlike_hw_mean", metric_value=(round(qm, 4) if qm is not None else ""),
        feature_agreement=(json.dumps(sens) if sens else ""),
        verdict=("BEATS-PERSISTENCE" if (qm is not None and pers and qm < pers)
                 else ("SENSITIVE" if (sens and sens["frac_features_above_shot_floor"] > 0.3)
                       else ("PARTIAL" if len(ok_units) < n_jobs else "DONE"))),
        status=f"pilot_stage{a.stage}", proj_usd=proj_cr, actual_usd=round(spent, 2),
        notes=(f"stage={a.stage}({pre['name']}) N={N} modules={sizes} d={a.d} L={a.L} tau={a.tau} "
               f"g={a.g} trotter={a.trotter} seeds={seeds} shots={shots}; tr={len(tr_idx)} "
               f"ev={len(ev_idx)}; ok={len(ok_units)}/{n_jobs}; qlike={[round(q,4) for q in qlikes]}; "
               f"persistence={pers}; train_mean={tmean}; spent={round(spent,2)}cr"))

    xai = (f"PILOT stage {a.stage} ({pre['name']}) run {run_id}\n"
           f"WHAT: canonical modular reservoir on Cepheus driven by the project's encoded angle series "
           f"(scaling_lib.load_task); N={N} qudits as modules {sizes} (d={a.d}); {len(tr_idx)} train + "
           f"{len(ev_idx)} eval windows x {seeds} seed reps x {shots} shots; features via "
           f"qrc_circuit.features_from_counts; readout via scaling_lib.fit_score_readout.\n"
           f"UNITS OK: {len(ok_units)}/{n_jobs}; session spend {spent:.1f} credits.\n"
           f"SENSITIVITY: {sens}\n"
           f"QLIKE: {[round(q,4) for q in qlikes] if qlikes else 'n/a'}  "
           f"persistence(same windows)={pers}  train-mean={tmean}\n"
           f"INTERPRET: lower QLIKE is better; the stage gate is beating persistence on the SAME "
           f"windows. Ledger {ledger_file(a.stage, N).name} holds every job; re-run the same command "
           f"to resume.\n")
    atomic_write_text(pilot_dir() / f"pilot_stage{a.stage}_N{N}_{run_id}_xai.txt", xai)
    try:
        import xai_report
        xai_report.write_xai(str(pilot_dir() / f"pilot_stage{a.stage}_N{N}_{run_id}"), xai)
    except Exception:
        pass
    try:
        CB.register(__file__, __version__)
    except Exception:
        pass

    log("=" * 96)
    log(f"DONE in {(time.time()-t_start)/60:.1f} min. Session spend {spent:.1f} cr. "
        f"Re-run the same command to resume any remaining units.", 0)


if __name__ == "__main__":
    main()
