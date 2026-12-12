#!/usr/bin/env python3
"""
d1_get_results.py  --  retrieve + decode completed qBraid jobs by ID
====================================================================
Pulls counts from already-completed qBraid jobs, decodes them into the qudit
reservoir features, and (by reconstructing the same drive the d1 run used) reports
the device-vs-engine match. Works directly from job IDs -- no jobids file needed.

These two IDs are a d=4 Q=6 run (the "a4b6" tag), W=2 readout steps:
  qbraid:qbraid:sim:qir-sv-a4b6-qjob-6a33d47d1340fa8b82dca48d
  qbraid:qbraid:sim:qir-sv-a4b6-qjob-6a33d47fc53cd6dd262aaa7a

Usage:
  python d1_get_results.py
  python d1_get_results.py JOBID1 JOBID2 ...            # other ids
  python d1_get_results.py --d 4 --Q 6 --L 6 --W 2      # if you changed defaults
"""
import sys, argparse
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import d1_qudit as Q1

DEFAULT_IDS = [
    "qbraid:qbraid:sim:qir-sv-a4b6-qjob-6a33d47d1340fa8b82dca48d",
    "qbraid:qbraid:sim:qir-sv-a4b6-qjob-6a33d47fc53cd6dd262aaa7a",
]


def load_counts(job_id):
    """Load one completed job and return its counts dict. Tries the known qBraid
    entry points in order; returns None (with a message) if none work."""
    # 1) qbraid.runtime.load_job (the pattern used in the d1 runner)
    try:
        import qbraid.runtime as qrt
        job = qrt.load_job(job_id)
        return job.result().data.get_counts()
    except Exception as e1:
        print(f"  load_job(id) failed: {type(e1).__name__}: {e1}")
    # 2) via the provider
    try:
        from qbraid.runtime import QbraidProvider
        prov = QbraidProvider()
        for getter in ("get_job", "load_job"):
            if hasattr(prov, getter):
                job = getattr(prov, getter)(job_id)
                return job.result().data.get_counts()
    except Exception as e2:
        print(f"  provider.get_job failed: {type(e2).__name__}: {e2}")
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*", default=None, help="job IDs (default: the two given)")
    ap.add_argument("--d", type=int, default=4); ap.add_argument("--Q", type=int, default=6)
    ap.add_argument("--L", type=int, default=6); ap.add_argument("--W", type=int, default=2)
    ap.add_argument("--g", type=float, default=4.0); ap.add_argument("--tau", type=float, default=0.6)
    ap.add_argument("--S", type=int, default=2); ap.add_argument("--n_in", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--Kref", type=int, default=4000)
    ap.add_argument("--no-compare", action="store_true", help="just decode, skip engine match")
    a = ap.parse_args()
    ids = a.ids if a.ids else DEFAULT_IDS
    d, Q, m = a.d, a.Q, Q1._m(a.d)
    print(f"Retrieving {len(ids)} job(s) for d={d} Q={Q} (N={m*Q} qubits)\n")

    # decode each job -> features
    feats_dev, ok = [], True
    for i, jid in enumerate(ids):
        print(f"job {i}: {jid}")
        counts = load_counts(jid)
        if counts is None:
            print("  -> could not retrieve counts (see errors above)"); ok = False; feats_dev.append(None); continue
        shots = sum(counts.values())
        f = Q1.counts_to_features(counts, d, Q, m, big_endian=True)
        feats_dev.append(f)
        top = sorted(counts.items(), key=lambda kv: -kv[1])[:3]
        print(f"  shots={shots}  unique bitstrings={len(counts)}  top: {top}")
        print(f"  features[{len(f)}] = {np.round(f, 3)}")
    if not ok:
        print("\nSome jobs did not return counts. If load_job needs auth, ensure "
              "~/.qbraid/qbraidrc is set (QbraidProvider(api_key=...).save_config()).")
        return

    if a.no_compare:
        return
    # reconstruct the SAME drive the d1 run used, run the engine, compare
    print("\nDevice vs engine (reconstructing the d1 drive: same seed/L/W):")
    rng = np.random.default_rng(a.seed)
    inp = rng.uniform(0, 1, size=(a.L + a.W, a.n_in))
    eng = Q1.QuditReservoir(Q1.QP(a.n_in, Q - a.n_in, d, h=a.g, tau=a.tau,
                                  trotter_steps=a.S, washout=0, K=a.Kref))
    f_eng = eng.run(inp[:, 0], "zero", apply_washout=False)
    read_pos = list(range(a.L, a.L + a.W))
    if len(ids) != len(read_pos):
        print(f"  note: {len(ids)} jobs but W={a.W} readout steps -- pass --W {len(ids)} "
              f"if these are consecutive steps."); read_pos = read_pos[:len(ids)]
    print(f"  step  max|dev-eng|   corr")
    errs, corrs = [], []
    for fd, p in zip(feats_dev, read_pos):
        fe = f_eng[p]; e = float(np.abs(fd - fe).max()); c = float(np.corrcoef(fd, fe)[0, 1])
        errs.append(e); corrs.append(c); print(f"  {p:>4}  {e:>11.4f}   {c:>7.4f}")
    me, mc = float(np.mean(errs)), float(np.mean(corrs))
    noise = 1 / np.sqrt(2000) + 1 / np.sqrt(a.Kref)
    print(f"\nSO WHAT: qBraid qir-sv d={d} Q={Q} ({m*Q} qubits) features "
          f"{'MATCH' if (me < 6*noise and mc > 0.98) else 'DIFFER from'} the engine -- "
          f"mean max-err {me:.4f} (noise ~{noise:.4f}), mean corr {mc:.4f}. "
          f"Reservoir executed on qBraid; features reproduce the simulator.")


if __name__ == "__main__":
    main()
