#!/usr/bin/env python
"""
FULL PATH: C:/Users/milan/code/neuroagent_qrc/cloud_scaling/hybrid_entry.py

hybrid_entry.py -- runs INSIDE the AWS Braket Hybrid Job container (qBraid credits, official job ARN).
Loads angles from the input npz, rebuilds the REAL reset-free reservoir circuits with the BUNDLED
qrc_circuit.py (verbatim repo copy -> zero drift), runs them BATCHED on the embedded qiskit-aer
(GPU if present, CPU fallback), decodes shot-correlator features, and writes:
  - per-month JSON partials -> AMZN_BRAKET_CHECKPOINT_DIR   (synced to S3 CONTINUOUSLY -> crash-safe)
  - final features npz + manifest -> AMZN_BRAKET_JOB_RESULTS_DIR (uploaded at job end)
Resume: on start, loads any partials already in the checkpoint dir (copy_checkpoints_from_job=<arn>)
and skips those months. Config comes from hyperparameters (AMZN_BRAKET_HP_FILE): Q, K, batch, use_gpu.

version 1.1.1  (2026-07-03)  first cut. Decoder is a verbatim copy of track_c_common.shot_correlators
(equivalence enforced by f_hybrid_prepare before every submission).
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                       # bundled: qrc_circuit.py, qudit_ops.py, qudit_engine.py
import qrc_circuit as QC                        # noqa: E402  (verbatim repo copy)
from qudit_ops import level_diag as _level_diag  # noqa: E402

__version__ = "1.1.1"


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}] " + "    " * indent + str(msg), flush=True)


# ---------- decoder: VERBATIM copy of track_c_common.shot_correlators (checked by prepare) ----------
def shot_correlators(counts, d, Q, reverse_string=False, rev_intra=False):
    qpq = QC.qpq_for(d); lev = _level_diag(d); mask = (1 << qpq) - 1
    pairs = QC.all_pairs(Q)
    keys = list(counts.keys()); n_keys = len(keys)
    Lidx = np.empty((n_keys, Q), dtype=np.intp); wt = np.empty(n_keys, dtype=float)
    for r, bits in enumerate(keys):
        s = bits.replace(" ", "")
        if reverse_string:
            s = s[::-1]
        b = int(s, 2)
        if rev_intra and qpq > 1:
            nb = 0
            for q in range(Q):
                grp = (b >> (q * qpq)) & mask
                nb |= int(format(grp, f"0{qpq}b")[::-1], 2) << (q * qpq)
            b = nb
        for q in range(Q):
            Lidx[r, q] = (b >> (q * qpq)) & (d - 1)
        wt[r] = counts[bits]
    v = lev[Lidx]
    cols = [v[:, q] ** k for q in range(Q) for k in range(1, d)]
    feats = np.stack(cols, axis=1) if cols else np.empty((n_keys, 0))
    if pairs:
        i_idx = np.fromiter((i for i, _ in pairs), int)
        j_idx = np.fromiter((j for _, j in pairs), int)
        feats = np.concatenate([feats, v[:, i_idx] * v[:, j_idx]], axis=1)
    return (wt[:, None] * feats).sum(0) / max(1.0, wt.sum())


def build_circuit(d, Q, g, tau, angles, n_input, j_coup, trotter):
    """Same call as f_cloud_check.reset_free_circuit (constants shipped in the input npz)."""
    return QC.build_perforecast_circuit(d, n_input, Q - n_input, j_coup, g, tau, trotter,
                                        np.asarray(angles, float), coupling="all",
                                        measure=True, reset_free=True)


def main():
    log(f"hybrid_entry v{__version__} starting in container")
    # --- config from hyperparameters (all strings) ---
    with open(os.environ["AMZN_BRAKET_HP_FILE"], "r") as f:
        hp = json.load(f)
    Q = int(hp.get("Q", 20)); K = int(hp.get("K", 2000)); d = int(hp.get("d", 2))
    batch = int(hp.get("batch", 25)); use_gpu = hp.get("use_gpu", "1") == "1"
    rs = hp.get("reverse_string", "0") == "1"; ri = hp.get("rev_intra", "0") == "1"
    tag = hp.get("tag", f"hybrid_d{d}Q{Q}K{K}")
    cap = int(hp.get("months_cap", "0"))
    log(f"config: d={d} Q={Q} K={K} batch={batch} use_gpu={use_gpu} bit_order=(rs={rs},ri={ri}) tag={tag}", 1)

    # --- input npz: angles + months + circuit constants (prepared on the laptop) ---
    inp = os.path.join(os.environ["AMZN_BRAKET_INPUT_DIR"], "reservoir", "hybrid_input.npz")
    z = np.load(inp, allow_pickle=False)
    months = z["month_index"].astype(int); month_end = z["month_end"].astype(int)
    A = z["angles"]                              # (M, L) injection angles per window month
    if cap > 0:                                  # smoke job: only the first `cap` months
        months, month_end, A = months[:cap], month_end[:cap], A[:cap]
        log(f"SMOKE: months capped to {cap}", 1)
    g = float(z["g"]); tau = float(z["tau"]); inj = float(z["inj_scale"])
    n_input = int(z["n_input"]); j_coup = float(z["j_coup"]); trotter = int(z["trotter"]); L = int(z["L"])
    log(f"input: {len(months)} window months, L={L}, g={g}, tau={tau}, trotter={trotter}", 1)

    ckpt = os.environ.get("AMZN_BRAKET_CHECKPOINT_DIR", "./ckpt"); os.makedirs(ckpt, exist_ok=True)
    outd = os.environ.get("AMZN_BRAKET_JOB_RESULTS_DIR", "./results"); os.makedirs(outd, exist_ok=True)

    # --- resume from checkpoints (copy_checkpoints_from_job lands prior partials here) ---
    done = {}
    for fn in os.listdir(ckpt):
        if fn.startswith("m_") and fn.endswith(".json"):
            try:
                r = json.load(open(os.path.join(ckpt, fn)))
                done[int(r["month_index"])] = np.asarray(r["feat"], float)
            except Exception:
                pass
    if done:
        log(f"resume: {len(done)} month(s) already in checkpoints -> skipped", 1)
    todo = [i for i, m in enumerate(months) if int(m) not in done]

    # --- embedded simulator (NO cloud compiler, NO payload gate) ---
    from qiskit_aer import AerSimulator
    from qiskit import transpile
    avail = AerSimulator().available_devices()
    on_gpu = use_gpu and ("GPU" in avail)
    sim = AerSimulator(method="statevector", device="GPU") if on_gpu else AerSimulator(method="statevector")
    log(f"aer devices={avail} -> running on {'GPU' if on_gpu else 'CPU'}", 1)

    F_exp = Q * (d - 1) + Q * (Q - 1) // 2
    t_start = time.time(); n_done_run = 0
    for c0 in range(0, len(todo), batch):
        chunk = todo[c0:c0 + batch]
        tb = time.time()
        circs = [build_circuit(d, Q, g, tau, inj * A[i], n_input, j_coup, trotter) for i in chunk]
        circs = transpile(circs, sim, optimization_level=0)
        res = sim.run(circs, shots=K).result()
        for k, i in enumerate(chunk):
            counts = res.get_counts(k)
            f = np.asarray(shot_correlators(counts, d, Q, rs, ri), float)
            assert f.shape[0] == F_exp and np.all(np.isfinite(f)), f"bad decode month {months[i]}"
            rec = {"month_index": int(months[i]), "month_end": int(month_end[i]),
                   "d": d, "Q": Q, "K": K, "L": L, "bit_order": [rs, ri],
                   "n_features": int(F_exp), "feat": f.tolist(), "tag": tag,
                   "status": "ran", "ts": time.time(), "schema_version": "1.0.0",
                   "script": "hybrid_entry.py", "script_version": __version__}
            tmp = os.path.join(ckpt, f".m_{int(months[i]):05d}.tmp")
            with open(tmp, "w") as fh:
                json.dump(rec, fh)
            os.replace(tmp, os.path.join(ckpt, f"m_{int(months[i]):05d}.json"))   # atomic; S3-synced
            done[int(months[i])] = f
        n_done_run += len(chunk)
        rate = n_done_run / max(1e-9, time.time() - t_start)
        eta = (len(todo) - n_done_run) / max(1e-9, rate)
        log(f"batch {c0 // batch + 1}/{(len(todo) + batch - 1) // batch}: {len(chunk)} months in "
            f"{time.time() - tb:.1f}s | {len(done)}/{len(months)} total | eta {eta / 60:.1f} min", 1)

    # --- final aggregate -> results dir (uploaded at job end) ---
    missing = [int(m) for m in months if int(m) not in done]
    F = np.stack([done[int(m)] for m in months if int(m) in done]) if done else np.empty((0, F_exp))
    np.savez_compressed(os.path.join(outd, "hybrid_features.npz"),
                        month_index=np.asarray([m for m in months if int(m) in done], int),
                        features=F, d=d, Q=Q, K=K, L=L, bit_order=np.asarray([rs, ri]),
                        tag=np.asarray(tag))
    manifest = {"tag": tag, "d": d, "Q": Q, "K": K, "L": L, "n_months": len(months),
                "n_done": len(done), "missing": missing, "gpu": bool(on_gpu),
                "wall_s": round(time.time() - t_start, 1), "entry_version": __version__}
    json.dump(manifest, open(os.path.join(outd, "manifest.json"), "w"), indent=2)
    log(f"DONE: {len(done)}/{len(months)} months, missing={len(missing)}, wall {manifest['wall_s']}s "
        f"-> results uploaded to S3 at job end", 0)
    if missing:
        log(f"NOTE: resume the gaps with copy_checkpoints_from_job=<this job's ARN>", 0)


if __name__ == "__main__":
    main()
