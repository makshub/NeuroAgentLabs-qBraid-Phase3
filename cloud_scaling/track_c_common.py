"""
FULL PATH: C:/Users/milan/code/neuroagent_qrc/cloud_scaling/track_c_common.py

track_c_common.py -- shared engine for the Track C (cloud scaling) experiments.

WHAT (plain language): one place that (a) builds the daily-stream prep + readout scaffolding,
(b) builds the EXACT local reset-free features (reference), (c) builds CLOUD-sampled features for a
chosen set of forecast months on a qBraid device, and (d) scores colDSB (the QLIKE) through the SAME
readout the headline uses. Both experiment scripts (f_qlike_vs_shots, f_qir_ladder) sit thin on top.

WHY a shared module: the cloud submission + bit-order decode + scoring is identical across experiments;
DRY keeps it faithful to the proven f_cloud_check path (CQ._run_shots / CQ._counts_features) and routes
every number through config_baseline_db (the single source of truth).

REUSES (no new physics): f_cloud_check.exact_features / reset_free_qasm (proven == engine ~5e-14),
f_reservoir.build_features_parallel (exact local), qrc_bestprep_05_daily (prep + score_daily_columns),
cloud_qrc._run_shots / _counts_features, config_baseline_db (registry, device cap, job ledger).

  changelog
  1.1.21 (2026-07-05) add _run_shots_batch(): submit many circuits in ONE device.run call (batch lever
                      for the modular ladder); refactor into _poll_terminal/_fetch_counts primitives.
  1.1.20 (2026-07-05) poll timeout 600s->1800s (SV1 Q10 @ 8 workers measured ~735s/job).
  1.1.19 (2026-07-05) _job_reason() now reports status + FULL metadata + result.details (both), so the
                      real backend failure reason is captured, not a fragment.
  1.1.18 (2026-07-05) SINGLE shared cloud submit helper _run_shots() (poll-to-terminal, shard>cap, retry
                      the FETCH on the counts-propagation race, and on a genuine backend FAILED raise with
                      the REAL reason -- status message + result.details -- instead of a blind 'resubmit').
                      build_cloud_rows now calls this local _run_shots directly and NO LONGER does
                      `import cloud_qrc as CQ`, killing the duplicate-cloud_qrc.py resolution landmine.
                      f_connection_check / f_split_probe / f_modular_ladder / f_api_probe all route through
                      this same function, so the submit/status/counts logic can never drift across scripts.
  1.1.17 (2026-07-04) load_device() calls CB.verify_qbraid_org() (best-effort) before any real cloud
                      device load, so org/credit misrouting is visible immediately, not after hours.
  1.1.16 (2026-07-03) OUTAGE CIRCUIT BREAKER in build_cloud_rows._one: N consecutive backend-FAILED
                      months (config CLOUD_RETRY.outage_consec_fail, default 5) with no intervening
                      success trips a flag that stops new submissions immediately (in-flight finish),
                      instead of hammering a dead backend for hours -- matters doubly on paid QPUs.
  1.1.15 (2026-07-03) batched execution: LocalAerDevice.run_batch (aer.run(list)) + build_cloud_rows
                      batched branch for batch-capable devices (per-circuit fallback); threaded cloud path
                      unchanged. GPU workspace runs 220 months as ~9 batched calls, not 220 thread submits.
  1.1.14 (2026-07-03) LocalAerDevice use_gpu -> cuQuantum GPU backend on a qBraid GPU workspace (qBraid-
                      recommended path for Q20-25; managed cloud sims cannot: SV1 ~10-12k CX limit). CPU fallback.
  1.1.13 (2026-07-03) _LocalJob.status()=COMPLETED so the robust counts-retrieval polls it correctly.
  1.1.12 (2026-07-03) PARALLEL-SAFE partials: unique tmp per process + skip-if-exists + retry the
                      atomic replace on a Windows cross-process lock -> two ladders can run at once.
  1.1.11 (2026-07-03) LocalAerDevice docstring marked OFFLINE FALLBACK ONLY (cloud is the deliverable).
  1.1.10 (2026-07-03) LocalAerDevice + load_device local branch: run the reset-free circuits on a LOCAL
                      qiskit-aer statevector sim (same .run(qasm,shots) interface) -> the full-cloud
                      refit reaches Q20/25 with NO cloud (no outages) and NO 2^Q matrix (shot decoder).
                      Verified: Q6 decode == exact to 1/sqrt(K); Q20 runs, F=210, 2^20 never formed.
  1.1.9  (2026-07-01) cloud_refit_qlike auto-retries a coverage gap (resubmits only the missing months,
                      partials reused) up to CLOUD_RETRY.coverage_retries before the gate raises.
  1.1.8  (2026-06-30) submission retry now CB.CLOUD_RETRY (max_tries=6 + exponential backoff) instead
                      of 2 flat tries -> transient qBraid network blips resume instead of skipping.
  1.1.7  (2026-06-30) cloud_refit_qlike(): FULL-CLOUD-REFIT colDSB on a reduced window straddling the
                      train/test boundary -- cloud features for ALL window months (no exact base),
                      coverage-gated, scored by the SAME score_daily_columns readout. refit_window_months
                      picks n_train recent train + n_test earliest test months (valid-month restricted).
  1.1.6  (2026-06-30) per-month ATOMIC partials + assemble_window_features() coverage/consistency/
                      lockstep gate (readout never fits a partial window); build_cloud_rows partial_tag=
                      writes+resumes month FEATURES (fixes resume-loses-features); bit-order reused from
                      a prior partial.
  1.1.5  (2026-06-30) shot_correlators(): decode <Sz_q^k>+<Sz_iSz_j> straight from bitstrings, NO 2^Q
                      (== FV decoder bit-for-bit, verified). build_cloud_rows decoder="auto" -> shot at
                      Q>=HIGH_Q_THRESHOLD; skips the (F,2^Q) FV build AND per-month exact features when
                      the bit-order is pinned -> the Q=20/25/30 memory wall is removed.
  1.1.4  (2026-06-30) cloud counts-error RETRY(2x)+skip instead of crash; first month guarded;
                      build_cloud_rows/cloud_qlike accept fixed_order (detect-once bit-order).
  1.1.3  (2026-06-29) resume ledger key now device+depth specific (device_tag_dDQLKm) so a
                      multi-device / multi-L sweep never skips a device as already-done.
  1.1.2  (2026-06-29) route logging through config: CB.log_job (submitted/returned/failed)
                      in the submit loop + run_summary() helper -> CB.log_run_summary.
  1.1.1  (2026-06-29) initial: prep_once, exact_features, build_cloud_rows (threaded, bit-order once,
                      resume via job ledger), score, device loader. Routes results to CB registries.
"""
from __future__ import annotations

import sys
import time
import threading
from pathlib import Path

# --- repo path setup so this runs from anywhere (cloud_scaling/ is one level under repo root) ---
_HERE = Path(__file__).resolve()
_ROOT = _HERE.parent.parent
for _p in (_ROOT, _ROOT / "experiments", _ROOT / "config", _ROOT / "reservoir"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np                              # noqa: E402
import config_baseline_db as CB                 # noqa: E402
import qrc_bestprep_05_daily as D5              # noqa: E402
import qr2_rolling as Q2                        # noqa: E402
import qrc_circuit as QC                        # noqa: E402
import f_cloud_check as FC                      # exact_features, reset_free_qasm, reset_free_circuit
from qudit_ops import level_diag as _level_diag  # noqa: E402  (Sz levels for the shot-correlator decoder)

# Q at/above which we decode features from shot bitstrings (no 2^Q) instead of FV @ probs.
# Below it the FV decoder is identical (verified bit-for-bit) and keeps the exact-base path unchanged.
# Single-source note: moves to config REFIT_WINDOW.high_q_threshold in the config increment.
HIGH_Q_THRESHOLD = int(getattr(CB, "HIGH_Q_THRESHOLD", 16))

__version__ = "1.1.23"
# 1.1.23 (2026-07-09) SECOND fix, same symptom: _one()'s bit-order/reference call to FC.exact_features()
#        was always running the reference statevector on CPU even when the target device is GPU-local --
#        at d=4 Q=16 (64GB state) this was an independent, large bottleneck alongside the QASM round-trip
#        fixed in 1.1.22. Now passes device="GPU" when the local device is GPU-backed (getattr(device,
#        "_gpu", False)). Requires f_cloud_check.py >= 1.1.5 (adds the device= parameter, CPU-default,
#        every other caller unaffected).
# 1.1.22 (2026-07-09) FIX: local execution (LocalAerDevice) no longer round-trips through QASM3 text.
#        Both _one() (single-month path) and the batch path now call FC.reset_free_circuit() directly
#        (native QuantumCircuit, already validated ~5e-14 vs the engine) instead of FC.reset_free_qasm()
#        + qasm3.loads() + a second transpile. Root cause + measurements: Appendix G (GPU Acceleration
#        Study) -- ~4,600x build-stage speedup measured on the probe at d=4 Q=12, L=22. Real cloud-API
#        devices (qBraid/AWS/IonQ) are UNCHANGED -- they still need QASM text for submission; only the
#        local:aer / local:aer:gpu path is affected. No physics change (same validated circuit).

SC = 1.0 / np.pi                                # the daily-stream angle scale used everywhere
N_INPUT = D5.N_INPUT
# the 4-way measurement bit-order convention (whole-string reverse x intra-qudit swap); detected ONCE
NAMES = {(False, False): "native", (True, False): "string-reversed",
         (False, True): "intra-qudit-swapped", (True, True): "fully-reversed"}


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}] {'  ' * indent}{msg}", flush=True)


# -----------------------------------------------------------------------------------------------
# Prep + scoring (identical scaffolding to d_ladder_run / f_cloud_check)
# -----------------------------------------------------------------------------------------------
def prep_once(v3_npz):
    """Build the daily-stream + readout scaffolding ONCE (shared across all d, Q, K)."""
    BASE, RR, qcfg5 = D5.BASE, D5.RR, D5.qcfg
    prep, msg = BASE.load_prep(v3_npz, None)
    if prep is None:
        raise RuntimeError(f"load_prep failed: {msg}")
    alphas = qcfg5.RIDGE_ALPHAS
    st = BASE.build_split_target(prep, alphas)
    Z = BASE.standardize(st["feats"], st["trm"])
    sel, _ = RR.forward_select(Z, st["y_fit"], np.where(st["trm"])[0], alphas, max_feats=8)
    flat, month_end, T, dmsg = D5.load_daily(v3_npz)
    if flat is None:
        raise RuntimeError(f"daily stream missing: {dmsg} (build with prep_data.py --v3)")
    train_cut = month_end[min(int(st["trm"].sum()) + qcfg5.WASHOUT, T - 1)]
    mu, sd = flat[:train_cut].mean(), flat[:train_cut].std() + 1e-12
    return {"BASE": BASE, "RR": RR, "qcfg": qcfg5, "alphas": alphas, "st": st, "Z": Z, "sel": sel,
            "flat_std": (flat - mu) / sd, "month_end": month_end, "T": T, "train_cut": int(train_cut)}


def exact_features(prep, d, Q, g, tau, L, inj_scale, workers):
    """EXACT local reset-free feature matrix (T, F) + valid months, via the proven engine."""
    from f_reservoir import build_features_parallel
    n_memory = Q - N_INPUT
    return build_features_parallel(prep["flat_std"], prep["month_end"], prep["T"],
                                   d, n_memory, g, tau, inj_scale, "input", L, workers)


def score(prep, Fd, months, seed=42):
    """colDSB (the QLIKE) through score_daily_columns -- the SAME readout as the headline."""
    sc = D5.score_daily_columns(prep["Z"], prep["sel"], prep["st"], prep["alphas"], Fd, months, seed)
    return float(sc["colDSB"]), sc


def tail_eval_months(months, eval_window):
    """The last `eval_window` forecast months (date split -> the tail is the TEST set).
    None/<=0/>=len -> the full set."""
    months = list(months)
    if not eval_window or eval_window <= 0 or eval_window >= len(months):
        return months
    return months[-int(eval_window):]


def run_summary(script_file, run_id, device_id, started, **fields):
    """Write ONE per-run row to logs/logs_summary.csv via the single source of truth.
    `started` is the epoch seconds at run start; duration is computed here. Extra SUMMARY_COLUMNS
    fields (num_qubits, d, Q, K, n_submitted, n_returned, metric_name, metric_value, vs_har_pct,
    proj_usd, status, notes, ...) pass straight through. Routes through CB.log_run_summary -- never
    a hand-rolled CSV write."""
    base = {"run_id": run_id, "script": Path(script_file).stem, "device_id": device_id or "local",
            "start_time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(started)),
            "end_time": CB._utcnow(), "duration_s": round(time.time() - started, 1)}
    base.update(fields)
    try:
        CB.log_run_summary(**base)
    except Exception as e:
        log(f"  (run-summary write skipped: {type(e).__name__}: {str(e)[:80]})", 1)


# -----------------------------------------------------------------------------------------------
# Cloud device + per-month cloud feature build (threaded, bit-order once, resume-safe)
# -----------------------------------------------------------------------------------------------
class _LocalStatus:
    name = "COMPLETED"


class _LocalResult:
    def __init__(self, counts): self._c = counts
    def get_counts(self): return self._c


class _LocalJob:
    def __init__(self, counts): self._r = _LocalResult(counts)
    def result(self): return self._r
    def status(self): return _LocalStatus()


class LocalAerDevice:
    """A qiskit-aer statevector backend with the same .run(qasm, shots) interface as a qBraid device, so
    the whole pipeline runs on it (shot decoder, no 2^Q matrix). use_gpu=True selects the cuQuantum GPU
    backend on a qBraid GPU WORKSPACE -- qBraid's recommended path for Q20-25, because the managed cloud
    simulators (SV1/qir-sv/DM1/TN1) cannot handle our entanglement depth (SV1 hard-limits ~10-12k CX; ours
    is 16.7k/26.4k). A GPU holds the 2^25 state in ~536 MB VRAM and runs 26k CX in minutes. CPU (use_gpu
    False) is the offline dev fallback and reaches Q<=~29 in host RAM."""
    def __init__(self, method="statevector", use_gpu=False):
        from qiskit_aer import AerSimulator
        self._gpu = False
        if use_gpu:
            try:
                avail = AerSimulator().available_devices()      # ('CPU',) or ('CPU','GPU')
            except Exception:
                avail = ("CPU",)
            if "GPU" in avail:
                self._sim = AerSimulator(method=method, device="GPU")   # cuQuantum on the GPU workspace
                self._gpu = True
            else:
                self._sim = AerSimulator(method=method)         # no GPU present -> CPU fallback
        else:
            self._sim = AerSimulator(method=method)
        self.id = f"local:aer:sim:{method}" + ("-gpu" if self._gpu else "")

    def run(self, qasm, shots):
        from qiskit.qasm3 import loads
        from qiskit import transpile
        circ = loads(qasm) if isinstance(qasm, str) else qasm
        circ = transpile(circ, self._sim, optimization_level=0)
        res = self._sim.run(circ, shots=int(shots)).result()
        return _LocalJob(res.get_counts())

    def run_batch(self, qasm_list, shots):
        """Run a LIST of circuits in ONE Aer call -> Aer chunks them into concurrent CUDA streams on the
        GPU (qBraid's recommended pattern; far better than many processes fighting one CUDA context).
        Returns a list of counts dicts aligned to qasm_list."""
        from qiskit.qasm3 import loads
        from qiskit import transpile
        circs = [loads(q) if isinstance(q, str) else q for q in qasm_list]
        circs = transpile(circs, self._sim, optimization_level=0)
        res = self._sim.run(circs, shots=int(shots)).result()
        return [res.get_counts(i) for i in range(len(circs))]


def load_device(device_id):
    """Load a device + its shot cap. `local:aer:...` -> a LOCAL aer statevector sim; add 'gpu' anywhere in
    the id (e.g. local:aer:gpu) to use the cuQuantum GPU backend on a qBraid GPU workspace. Otherwise a
    qBraid cloud device (raises if unavailable)."""
    did = (device_id or "").lower()
    if did.startswith("local") or did.startswith("aer") or "aer:sim" in did:
        use_gpu = "gpu" in did
        method = "statevector"
        for m in ("matrix_product_state", "density_matrix", "statevector"):
            if m in did:
                method = m; break
        return LocalAerDevice(method=method, use_gpu=use_gpu), 10_000_000    # huge cap -> never shards
    from qbraid.runtime import QbraidProvider
    CB.verify_qbraid_org()                            # best-effort; prints org+credits, never raises
    device = QbraidProvider().get_device(device_id)
    cap = CB.device_shot_cap(device_id) or 2000
    return device, cap


# -----------------------------------------------------------------------------------------------
# THE single cloud submit -> poll -> read helper. Every cloud_scaling script routes through this one
# (build_cloud_rows here, plus f_connection_check / f_split_probe / f_modular_ladder / f_api_probe),
# so submit/status/counts behaviour can never drift across scripts, and there is no `import cloud_qrc`
# whose resolution could silently pick up a stale duplicate on sys.path. On a genuine backend FAILED it
# raises with the REAL reason (status message + result.details), not a blind 'resubmit'.
# -----------------------------------------------------------------------------------------------
_TERMINAL = {"COMPLETED", "DONE", "FAILED", "CANCELLED", "CANCELED", "ERROR"}
_BAD = {"FAILED", "CANCELLED", "CANCELED", "ERROR"}
_POLL_TIMEOUT_S = 1800.0    # per-job poll ceiling. SV1 Q10 @ 8-way concurrency measured ~735s/job, so
                            # the old 600s cap falsely failed slow-but-fine jobs. 1800s gives margin.


def _status_name(job):
    try:
        s = job.status()
        return getattr(s, "name", str(s)).upper()
    except Exception as e:
        return f"ERR({e})"


def _job_reason(job):
    """Best-effort: dig the REAL reason out of a finished job -- status name + message, then the FULL
    metadata() and result.details (both, not just the first). Never raises; returns a human string.
    Used inline in raised errors; the f_block_probe autopsy prints the same fields as indented JSON."""
    bits = []
    try:
        s = job.status()
        nm = getattr(s, "name", str(s))
        msg = getattr(s, "status_message", "") or getattr(s, "value", "")
        bits.append(f"status={nm}" + (f"/{msg}" if msg and str(msg).upper() != str(nm).upper() else ""))
    except Exception as e:
        bits.append(f"status?({str(e)[:60]})")
    for getter in ("metadata", "result"):
        try:
            obj = getattr(job, getter)()
            det = getattr(obj, "details", obj) if getter == "result" else obj
            txt = str(det)
            if txt and txt not in ("None", "{}", "[]"):
                bits.append(f"{getter}={txt[:400]}")
        except Exception as e:
            bits.append(f"{getter}?({type(e).__name__}:{str(e)[:80]})")
    return " | ".join(bits) if bits else "backend exposed no reason"


def _poll_terminal(job):
    """Poll a job to a terminal status (or timeout). Returns the upper-case status name."""
    st, waited, delay = "", 0.0, 2.0
    while waited < _POLL_TIMEOUT_S:
        st = _status_name(job)
        if st in _TERMINAL or st.startswith("ERR"):
            break
        time.sleep(delay); waited += delay; delay = min(delay * 2, 30.0)
    return st


def _fetch_counts(job):
    """Fetch counts from a COMPLETED job, retrying the FETCH (not a resubmit) through the counts-
    propagation lag. Raises with the real reason if counts never arrive."""
    last = ""
    for _ in range(6):
        try:
            res = job.result()
            c = res.data.get_counts() if hasattr(res, "data") else res.get_counts()
            if c:
                return c
            last = "counts empty (propagation lag)"
        except Exception as e:
            last = str(e)[:100]
        time.sleep(2.0)
    raise RuntimeError(f"job COMPLETED (id={getattr(job, 'id', '?')}) but no counts after 6 fetches "
                       f"({last}) -> {_job_reason(job)}")


def _one_shot_batch(device, qasm, shots):
    """Submit ONE job, poll to terminal, surface the real reason on failure, fetch counts (retry lag)."""
    out = device.run(qasm, shots=int(shots))
    job = out[0] if isinstance(out, (list, tuple)) else out
    st = _poll_terminal(job)
    if st in _BAD:
        raise RuntimeError(f"job {st} (id={getattr(job, 'id', '?')}) -> {_job_reason(job)}")
    return _fetch_counts(job)


def _batch_counts_from_result(res, i, n):
    """Extract counts for circuit i from a SINGLE batch job's result (shape varies by SDK)."""
    try:
        c = res.data.get_counts() if hasattr(res, "data") else res.get_counts()
        return c[i] if isinstance(c, list) else c
    except Exception:
        pass
    try:
        r = res[i]
        return r.data.get_counts() if hasattr(r, "data") else r.get_counts()
    except Exception as e:
        raise RuntimeError(f"batch result: could not extract counts for circuit {i}/{n}: {str(e)[:120]}")


def _run_shots_batch(device, qasms, shots, cap=None):
    """Submit a LIST of circuits in ONE device.run(...) call and return a list of counts dicts aligned to
    `qasms`. This is the batch lever: one submission round-trip and one server-side dispatch for many
    circuits, instead of one job per month. Robust to both qBraid batch shapes -- device.run([...]) may
    return a LIST of jobs (one per circuit) OR a single batch job whose result carries per-circuit counts.
    Keep shots <= cap (batch does not also shard; batch is the win, not sharding). On any genuine failure
    it raises with the real reason so the caller can retry the whole group or fall back to per-month."""
    qs = list(qasms)
    K = int(shots)
    if cap and K > cap:
        raise ValueError(f"_run_shots_batch: shots {K} exceeds device cap {cap}; lower --K or the cap")
    out = device.run(qs, shots=K)
    jobs = list(out) if isinstance(out, (list, tuple)) else [out]

    if len(jobs) == 1 and len(qs) > 1:                       # one batch job carrying all circuits
        job = jobs[0]
        st = _poll_terminal(job)
        if st in _BAD:
            raise RuntimeError(f"batch job {st} (id={getattr(job, 'id', '?')}) -> {_job_reason(job)}")
        res = job.result()
        return [_batch_counts_from_result(res, i, len(qs)) for i in range(len(qs))]

    if len(jobs) != len(qs):                                 # one-job-per-circuit, but count mismatch
        raise RuntimeError(f"batch returned {len(jobs)} jobs for {len(qs)} circuits (unexpected shape)")
    results = []                                             # one job per circuit
    for job in jobs:
        st = _poll_terminal(job)
        if st in _BAD:
            raise RuntimeError(f"job {st} (id={getattr(job, 'id', '?')}) -> {_job_reason(job)}")
        results.append(_fetch_counts(job))
    return results


def _run_shots(device, qasm, shots, cap=None):
    """Run `shots` shots of `qasm`. If the device caps shots/job (qir-sv: 2000) and shots>cap, shard into
    <=cap sub-jobs and SUM the counts (summing independent runs of one circuit == one big run for a
    noiseless sim). THE shared submit entry point -- see the section header above."""
    K = int(shots)
    if not cap or K <= cap:
        return _one_shot_batch(device, qasm, K)
    agg, rem = {}, K
    while rem > 0:
        take = min(cap, rem); rem -= take
        for k, v in _one_shot_batch(device, qasm, take).items():
            agg[k] = agg.get(k, 0) + v
    return agg


def _angles(prep, me, L, inj_scale):
    x = np.asarray(Q2.encode_angles(prep["flat_std"][me - L:me]), float) * SC
    return inj_scale * x


def shot_correlators(counts, d, Q, reverse_string=False, rev_intra=False):
    """Decode the reservoir features <Sz_q^k> (k=1..d-1, q outer/k inner) then all-pairs <Sz_i Sz_j>
    DIRECTLY from shot bitstrings -- O(n_keys * F), with NO 2^Q ever formed. Applies the SAME bit-order
    convention as cloud_qrc._counts_features (reverse_string flips the whole string; rev_intra swaps the
    qpq bits within each qudit), so the output is bit-for-bit identical to the FV decoder where both run
    (verified: max diff 0.0 over d in {2,4}, Q<=15, all 4 conventions). This is what lets the qubit
    ladder reach Q=20/25/30 where FV @ probs (the (F, 2^Q) matrix) is infeasible.
    Returns an (F,) feature vector; F = Q*(d-1) + Q(Q-1)/2.
    """
    qpq = QC.qpq_for(d); lev = _level_diag(d); mask = (1 << qpq) - 1
    pairs = QC.all_pairs(Q)
    keys = list(counts.keys()); n_keys = len(keys)
    Lidx = np.empty((n_keys, Q), dtype=np.intp); wt = np.empty(n_keys, dtype=float)
    for r, bits in enumerate(keys):
        s = bits.replace(" ", "")
        if reverse_string:
            s = s[::-1]
        b = int(s, 2)
        if rev_intra and qpq > 1:                    # swap qpq bits WITHIN each qudit (same as FV decoder)
            nb = 0
            for q in range(Q):
                grp = (b >> (q * qpq)) & mask
                nb |= int(format(grp, f"0{qpq}b")[::-1], 2) << (q * qpq)
            b = nb
        for q in range(Q):
            Lidx[r, q] = (b >> (q * qpq)) & (d - 1)   # level index of qudit q
        wt[r] = counts[bits]
    v = lev[Lidx]                                     # (n_keys, Q) level VALUES
    cols = [v[:, q] ** k for q in range(Q) for k in range(1, d)]   # moments: q outer, k inner
    feats = np.stack(cols, axis=1) if cols else np.empty((n_keys, 0))
    if pairs:
        i_idx = np.fromiter((i for i, _ in pairs), int)
        j_idx = np.fromiter((j for _, j in pairs), int)
        feats = np.concatenate([feats, v[:, i_idx] * v[:, j_idx]], axis=1)   # all-pairs correlators
    return (wt[:, None] * feats).sum(0) / max(1.0, wt.sum())


def decode_features(counts, d, Q, FV, reverse_string, rev_intra, use_shot):
    """Route feature decode: shot-based (no 2^Q) when use_shot, else the FV @ probs decoder.
    Identical output where both are valid."""
    if use_shot:
        return shot_correlators(counts, d, Q, reverse_string, rev_intra)
    import cloud_qrc as CQ
    return CQ._counts_features(counts, d, Q, FV, reverse_string, rev_intra)


def _detect_order(counts, d, Q, FV, f_exact, use_shot=False):
    norm = np.linalg.norm(f_exact) + 1e-12
    cand = {(rs, ri): float(np.linalg.norm(decode_features(counts, d, Q, FV, rs, ri, use_shot) - f_exact) / norm)
            for rs in (False, True) for ri in (False, True)}
    choice = min(cand, key=cand.get)
    return choice, cand


# --------------------- per-month partials + coverage-verified assembly (step 2) ---------------------
# Mirrors the sister-project scatter/gather: each month writes an ATOMIC partial; the assembler verifies
# coverage (every requested month present exactly once), consistency, and lockstep BEFORE the readout sees
# the matrix -- so a few failed/missing months can never silently produce a wrong QLIKE.
_PARTIAL_SCHEMA = "1.0.0"
import itertools as _itertools
_PARTIAL_CTR = _itertools.count()          # unique tmp suffix within a process (parallel-safe writes)


def _partials_dir(tag):
    d = CB.LOGS_DIR / "refit_partials" / str(tag)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write_partial(tag, month_index, rec):
    """Atomic, PARALLEL-SAFE write. Unique tmp per process (so two runs never collide on the tmp), then
    os.replace (atomic; last-writer-wins, and every writer's content is a valid partial for this month).
    Retries os.replace on a Windows cross-process lock instead of crashing."""
    import os, json, time
    d = _partials_dir(tag)
    final = d / f"m_{int(month_index):05d}.json"
    uniq = f"{os.getpid()}.{next(_PARTIAL_CTR)}"
    tmp = d / f".m_{int(month_index):05d}.{uniq}.json.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rec, f)
    for attempt in range(8):
        try:
            os.replace(tmp, final); return
        except (PermissionError, OSError):
            if attempt == 7:
                try: os.remove(tmp)
                except OSError: pass
                raise
            time.sleep(0.05 * (attempt + 1))


def _read_partials(tag):
    """Return {month_index -> record}. Skips any half-written file (atomic write should prevent it)."""
    import json
    out = {}
    for p in sorted(_partials_dir(tag).glob("m_*.json")):
        try:
            with open(p, encoding="utf-8") as f:
                r = json.load(f)
            out[int(r["month_index"])] = r
        except Exception:
            continue
    return out


def assemble_window_features(tag, requested_months):
    """Read per-month partials for `tag`; return (F_matrix, aligned_months) with one row per requested
    month IN ORDER. RAISES on:
      COVERAGE    -- any requested month missing, or duplicates in requested_months;
      CONSISTENCY -- differing d/Q/K/n_features/bit_order across partials;
      LOCKSTEP    -- a partial whose feature length != n_features.
    The readout is NEVER fit on a partial/incoherent window -- this is the structural gate."""
    req = [int(m) for m in requested_months]
    if len(set(req)) != len(req):
        dups = sorted({m for m in req if req.count(m) > 1})
        raise RuntimeError(f"coverage gate [{tag}]: requested_months has duplicates: {dups}")
    parts = _read_partials(tag)
    missing = [m for m in req if m not in parts]
    if missing:
        head = missing[:10]; more = "..." if len(missing) > 10 else ""
        raise RuntimeError(f"coverage gate [{tag}]: {len(missing)}/{len(req)} month(s) missing: {head}{more}")
    for k in ("d", "Q", "K", "n_features"):
        vs = {parts[m].get(k) for m in req}
        if len(vs) != 1:
            raise RuntimeError(f"consistency gate [{tag}]: inconsistent {k} across partials: {vs}")
    bos = {tuple(parts[m].get("bit_order", [])) for m in req}
    if len(bos) != 1:
        raise RuntimeError(f"consistency gate [{tag}]: inconsistent bit_order across partials: {bos}")
    nf = int(parts[req[0]]["n_features"])
    F = np.empty((len(req), nf), dtype=float)
    for i, m in enumerate(req):
        feat = np.asarray(parts[m]["feat"], dtype=float)
        if feat.shape[0] != nf:
            raise RuntimeError(f"lockstep gate [{tag}]: month {m} feat len {feat.shape[0]} != {nf}")
        F[i] = feat
    return F, req


def refit_window_months(prep, n_train, n_test, valid_months):
    """The reduced FULL-CLOUD-REFIT window straddling the train/test boundary: the most recent `n_train`
    TRAIN months + the earliest `n_test` TEST months, restricted to VALID forecast months so the indexing
    matches score_daily_columns (which uses st['trm']/st['tem'] over the same month space). Returns a
    sorted list of month indices. n_train/n_test = None -> use all train/all test valid months."""
    st = prep["st"]
    valid = np.asarray(sorted(int(m) for m in valid_months), int)
    tr = valid[st["trm"][valid]]
    te = valid[st["tem"][valid]]
    win_tr = tr[-int(n_train):] if n_train else tr
    win_te = te[:int(n_test)] if n_test else te
    return sorted(int(x) for x in np.concatenate([win_tr, win_te]))


def cloud_refit_qlike(prep, d, Q, g, tau, L, inj_scale, device, cap, K, n_train, n_test,
                      max_inflight, script_file, run_id, valid_months, fixed_order=None, seed=42,
                      decoder="auto", partial_tag=None, coverage_retries=None):
    """FULL-CLOUD-REFIT colDSB on the reduced window: CLOUD features for ALL window months (no exact base,
    no 2^Q at high Q), assembled through the COVERAGE GATE, then scored by the SAME score_daily_columns
    readout as the exact ladder -> directly comparable, just fewer months. `valid_months` is the list of
    valid forecast-month indices (Q-independent; pass from a cheap exact build). At high Q pass fixed_order
    (detected at a low Q -- the high-Q decoder has no exact reference to self-detect).
    On a coverage gap (transient cloud misses) the missing months are resubmitted up to coverage_retries
    times (partials persist -> only the gap resubmits) before the gate finally raises.
    Returns (colDSB, sc_dict, bit_order, n_submits, window_months)."""
    window_months = refit_window_months(prep, n_train, n_test, valid_months)
    if partial_tag is None:
        partial_tag = f"{CB.device_tag(getattr(device, 'id', '') or 'cloud')}_refit_d{d}Q{Q}L{L}K{K}"
    nretry = CB.CLOUD_RETRY.get("coverage_retries", 3) if coverage_retries is None else coverage_retries
    order, submits_total = fixed_order, 0
    F_win = aligned = None
    for attempt in range(nretry + 1):
        rows, order, submits = build_cloud_rows(prep, d, Q, g, tau, L, inj_scale, device, cap, K,
                                                window_months, max_inflight, script_file, run_id,
                                                fixed_order=fixed_order, decoder=decoder,
                                                partial_tag=partial_tag)
        submits_total += submits
        try:
            F_win, aligned = assemble_window_features(partial_tag, window_months)   # COVERAGE GATE
            break
        except RuntimeError as e:
            if attempt >= nretry:
                raise
            log(f"coverage gap ({str(e)[:70]}) -> retry {attempt + 1}/{nretry}: resubmitting missing "
                "month(s) only (saved partials are reused)", 2)
            time.sleep(CB.CLOUD_RETRY.get("coverage_wait_s", 30.0))
    T = prep["Z"].shape[0]
    if not (max(window_months) < T):
        raise RuntimeError(f"month-index space mismatch: window max {max(window_months)} >= Z rows {T}")
    Fd = np.zeros((T, F_win.shape[1]), dtype=float)
    for i, m in enumerate(aligned):
        Fd[m] = F_win[i]
    ql, sc = score(prep, Fd, window_months, seed)        # SAME readout/metric as the exact ladder
    return ql, sc, order, submits_total, window_months


def build_cloud_rows(prep, d, Q, g, tau, L, inj_scale, device, cap, K, eval_months,
                     max_inflight, script_file, run_id, fixed_order=None, decoder="auto", partial_tag=None):
    """Build cloud-sampled feature rows for `eval_months` on `device` at K shots.
    - decoder: "auto" -> shot-based decode (no 2^Q) when Q>=HIGH_Q_THRESHOLD, else FV; "shot"/"fv" force.
    - Detects the device's measurement bit-order ONCE (on the first month), then decodes the rest;
      at high Q pass fixed_order (detected at a low Q) since the exact reference is infeasible.
    - Threads up to `max_inflight` submissions concurrently (= free-tier concurrency).
    - Resume: a month already 'returned' in the job ledger (logs/log_<script>.csv) is skipped.
    Returns {month -> feature_vector}, the bit-order tuple used, and the count of cloud submits.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    eval_months = list(eval_months)
    use_shot = (decoder == "shot") or (decoder == "auto" and Q >= HIGH_Q_THRESHOLD)
    FV = None if use_shot else QC.build_feature_value_matrix(d, Q)[0]   # skip the (F,2^Q) build at high Q
    me_arr = prep["month_end"]
    job_csv = CB.job_log_csv(script_file)
    dev_id = getattr(device, "id", "") or "cloud"
    # item key includes DEVICE and depth L so a multi-device / multi-depth sweep never collides on resume
    key_prefix = f"{CB.device_tag(dev_id)}_d{d}Q{Q}L{L}K{K}m"

    # resume: which months already returned for THIS device+depth+Q+K?
    done_keys = set()
    try:
        import csv as _csv
        if Path(job_csv).exists():
            with open(job_csv, newline="", encoding="utf-8") as f:
                for r in _csv.DictReader(f):
                    if r.get("event") == "returned" and r.get("item", "").startswith(key_prefix):
                        done_keys.add(r["item"])
    except Exception:
        pass

    order = {"choice": fixed_order}   # if caller pins the bit-order (detect-once), skip per-run detection
    lock = threading.Lock()
    outage = {"consec_fail": 0, "tripped": False}       # shared across threads -> outage circuit breaker
    _outage_n = int(CB.CLOUD_RETRY.get("outage_consec_fail", 5))

    def _compute_feature(t, counts, t0):
        """Decode (order['choice'] must already be set) + log 'returned' + write the atomic partial."""
        f_samp = np.asarray(decode_features(counts, d, Q, FV, *order["choice"], use_shot), float)
        CB.log_job(script_file, run_id, dev_id, f"{key_prefix}{t}", "returned",
                   wall_s=round(time.time() - t0, 1), shots=K)
        if partial_tag is not None:
            _write_partial(partial_tag, t, {
                "ts": time.time(), "schema_version": _PARTIAL_SCHEMA, "tag": str(partial_tag),
                "d": d, "Q": Q, "qubits": CB.qubits_for(d, Q), "K": K, "L": L,
                "month_index": int(t), "month_end": int(me_arr[t]),
                "bit_order": list(order["choice"]), "feat": f_samp.tolist(),
                "n_features": int(f_samp.shape[0]), "status": "ran",
                "wall_s": round(time.time() - t0, 1),
                "script": str(script_file), "script_version": __version__})
        return f_samp

    _native = hasattr(device, "run_batch")   # LocalAerDevice (CPU/GPU) -> build the reservoir circuit
                                              # NATIVELY and skip the QASM text round-trip entirely (root-
                                              # cause fix: dump-then-reparse was the build-stage bottleneck
                                              # measured in Appendix G -- ~4,600x slower build at d=4 Q=12).
                                              # Real cloud-API devices (qBraid/AWS/IonQ) still need QASM text
                                              # for submission, so they keep the original path unchanged.
    def _one(t):
        item = f"{key_prefix}{t}"
        if item in done_keys:
            return t, None, "skipped"
        if outage["tripped"]:                          # a sustained outage was already detected -> don't
            return t, None, "skipped-outage"            # submit new work; let already-in-flight finish
        me = int(me_arr[t]); angles = _angles(prep, me, L, inj_scale)
        f_exact = None
        if fixed_order is None:                      # exact reference only needed for bit-order detection
            f_exact, _ = FC.exact_features(d, Q, g, tau, angles,
                                           device="GPU" if getattr(device, "_gpu", False) else "CPU")
        qasm = (FC.reset_free_circuit(d, Q, g, tau, angles, measure=True) if _native
                else FC.reset_free_qasm(d, Q, g, tau, angles))
        CB.log_job(script_file, run_id, dev_id, item, "submitted", shots=K)
        t0 = time.time()
        counts = None
        _rt = CB.CLOUD_RETRY; _maxtry = int(_rt["max_tries"])
        for attempt in range(1, _maxtry + 1):
            try:
                counts = _run_shots(device, qasm, K, cap); break
            except Exception as e:
                CB.log_job(script_file, run_id, dev_id, item, "failed", attempt=attempt,
                           wall_s=round(time.time() - t0, 1), shots=K, error=str(e)[:200])
                if attempt == _maxtry:
                    log(f"month {t}: counts unavailable after {_maxtry} tries ({str(e)[:50]}) -> skipped "
                        "(its partial is absent, so a re-run resubmits only this month)", 2)
                    with lock:
                        outage["consec_fail"] += 1
                        if outage["consec_fail"] >= _outage_n and not outage["tripped"]:
                            outage["tripped"] = True
                            log(f"OUTAGE DETECTED: {outage['consec_fail']} consecutive months failed with "
                                "no intervening success -> this looks like a sustained backend outage, "
                                "not transient flakiness. Stopping further submissions now rather than "
                                "grinding for hours (and, on a paid device, possibly spending more on "
                                "doomed retries). Partials already written are safe -- re-run the SAME "
                                "command later to resume only the missing months.", 1)
                    return t, None, "failed"
                _sleep = min(_rt["backoff_cap_s"], _rt["backoff_base_s"] * (2 ** (attempt - 1)))
                time.sleep(_sleep)
        with lock:
            outage["consec_fail"] = 0                   # a success resets the streak
            if order["choice"] is None:
                order["choice"], cand = _detect_order(counts, d, Q, FV, f_exact, use_shot)
                tried = ", ".join(f"{NAMES[k]}={v:.3f}" for k, v in cand.items())
                log(f"bit-order detected: {NAMES[order['choice']]}  (tried: {tried})", 2)
        return t, _compute_feature(t, counts, t0), "ran"

    # detect bit-order synchronously on the first not-yet-done month, then process the remainder
    rows, submits = {}, 0
    if partial_tag is not None:                       # resume: recover already-computed months' FEATURES
        for m, r in _read_partials(partial_tag).items():
            if m in set(eval_months):
                rows[m] = np.asarray(r["feat"], float)
                if order["choice"] is None and r.get("bit_order"):
                    order["choice"] = tuple(r["bit_order"])   # reuse the pinned order from a prior partial
        if rows:
            log(f"resume: loaded {len(rows)} month(s) from partials [{partial_tag}]", 2)
    pending = [t for t in eval_months
               if (f"{key_prefix}{t}" not in done_keys) and (t not in rows)]
    use_batch = hasattr(device, "run_batch")          # LocalAerDevice (CPU/GPU) -> batched CUDA streams
    if pending:
        t_first = pending[0]
        try:
            tt, fv, _ = _one(t_first)                  # pins the bit-order (if not already fixed)
            if fv is not None:
                rows[tt] = fv; submits += 1
        except Exception as e:
            log(f"month submit ERROR: {type(e).__name__}: {str(e)[:90]}", 2)
        rest = pending[1:]
        if rest and use_batch and order["choice"] is not None:
            BS = max(1, int(getattr(CB, "BATCH_SIZE", 25)))
            for i in range(0, len(rest), BS):
                chunk = rest[i:i + BS]
                tb = time.time()
                try:
                    qasms = [FC.reset_free_circuit(d, Q, g, tau, _angles(prep, int(me_arr[t]), L, inj_scale),
                                                   measure=True)   # native circuit, no QASM text -- this
                             for t in chunk]                       # block only runs when use_batch is True
                                                                    # (LocalAerDevice), so always safe here.
                    for t in chunk:
                        CB.log_job(script_file, run_id, dev_id, f"{key_prefix}{t}", "submitted", shots=K)
                    counts_list = device.run_batch(qasms, K)
                    for t, counts in zip(chunk, counts_list):
                        rows[t] = _compute_feature(t, counts, tb); submits += 1
                    log(f"batch {i // BS + 1}: {len(chunk)} months on {CB.device_tag(dev_id)} "
                        f"in {time.time() - tb:.1f}s", 2)
                except Exception as e:                 # one bad circuit shouldn't lose the whole chunk
                    log(f"batch of {len(chunk)} failed ({str(e)[:60]}) -> per-circuit fallback", 2)
                    for t in chunk:
                        try:
                            tt, fv, _ = _one(t)
                            if fv is not None:
                                rows[tt] = fv; submits += 1
                        except Exception as e2:
                            log(f"month {t} ERROR: {str(e2)[:80]}", 2)
        elif rest:                                     # cloud devices: threaded concurrency (unchanged)
            with ThreadPoolExecutor(max_workers=max(1, max_inflight)) as ex:
                futs = {ex.submit(_one, t): t for t in rest}
                for fu in as_completed(futs):
                    try:
                        tt, fv, status = fu.result()
                        if fv is not None:
                            rows[tt] = fv; submits += 1
                    except Exception as e:
                        log(f"month submit ERROR: {type(e).__name__}: {str(e)[:90]}", 2)
    return rows, order["choice"], submits


def cloud_qlike(prep, d, Q, g, tau, L, inj_scale, device, cap, K, eval_window,
                max_inflight, base_Fd, months, script_file, run_id, seed=42, fixed_order=None):
    """Score colDSB with EXACT train features + CLOUD-sampled features on the eval-window TEST months.
    Returns (cloud_colDSB, n_cloud_months, bit_order, n_submits). base_Fd = the exact (T,F) matrix; we
    copy it and overwrite only the eval-window rows with cloud features (deployment-inference framing).
    fixed_order pins the bit-order (detect once at high K, reuse at low K -> avoids low-shot misdetection).
    """
    eval_months = tail_eval_months(months, eval_window)
    rows, order, submits = build_cloud_rows(prep, d, Q, g, tau, L, inj_scale, device, cap, K,
                                            eval_months, max_inflight, script_file, run_id,
                                            fixed_order=fixed_order)
    Fd = np.array(base_Fd, copy=True)
    for t, fv in rows.items():
        Fd[t] = fv
    ql, _sc = score(prep, Fd, months, seed)
    return ql, len(eval_months), order, submits


try:
    CB.register(__file__, __version__, "Track C shared cloud engine (prep, exact+cloud features, score); "
                "local execution now bypasses QASM round-trip (Appendix G fix)")
except Exception:
    pass
