#!/usr/bin/env python
"""
FULL PATH: C:/Users/milan/code/neuroagent_qrc/cloud_scaling/f_hybrid_submit.py

f_hybrid_submit.py -- submit / fetch / score the Braket Hybrid Job (the qBraid-approved architecture
for Q20/25: embedded aer-GPU inside an official, traceable cloud job; no SV1 compiler, no payload gate).

THREE MODES:
  submit  (run on a FREE qBraid Lab CPU pod; `qbraid jobs enable braket` first; Windows is NOT supported
           for submission -- qBraid confirmed the credential interception is Linux/macOS/pod-only):
      python cloud_scaling/f_hybrid_submit.py --mode submit --q 6 --k 2000 --months smoke --instance ml.m5.xlarge --dry-run
      python cloud_scaling/f_hybrid_submit.py --mode submit --q 20 --instance ml.g4dn.xlarge
    --dry-run prints the full job config and submits NOTHING. The pod can be STOPPED right after
    submission -- the job runs and lands results in S3 independently.
  fetch   (any machine, incl. Windows): downloads results by ARN and unpacks the per-month partials into
           logs/refit_partials/<tag>/ so the standard gather/score machinery sees them:
      python cloud_scaling/f_hybrid_submit.py --mode fetch --arn <JOB_ARN>
  score   (Windows laptop, repo + data): assembles the partials through the coverage gate and scores
           colDSB with the SAME readout as the ladder -> the Q20/25 rung numbers:
      python cloud_scaling/f_hybrid_submit.py --mode score --q 20

version 1.1.1  (2026-07-03)  first cut. Facts per qBraid AI (July 3): InstanceConfig/StoppingCondition
objects; entry_point "<pkg>.hybrid_entry:main"; input_data channel mount; checkpoint dir S3-synced
continuously; download_result(extract_to=) by ARN from any machine; hyperparameters via HP file.
"""
from __future__ import annotations

import sys
import json
import time
import argparse
from pathlib import Path

_HERE = Path(__file__).resolve()
sys.path.insert(0, str(_HERE.parent))
import track_c_common as TC                       # noqa: E402
import numpy as np                                # noqa: E402
import config_baseline_db as CB                   # noqa: E402

__version__ = "1.1.1"
log = TC.log
ROOT = _HERE.parents[1]
PKG = ROOT / "hybrid_package"

try:
    CB.register(__file__, __version__, "Hybrid-job submit/fetch/score (Q20/25 via Braket Hybrid Jobs)")
except Exception:
    pass

RATES = {"ml.m5.xlarge": 1.5, "ml.m5.4xlarge": 6.0, "ml.g4dn.xlarge": 7.5, "ml.p3.2xlarge": 38.25}


def _tag(d, Q, K):
    return f"hybrid_d{d}Q{Q}K{K}"


def mode_submit(a):
    if not (PKG / "hybrid_entry.py").exists() or not (PKG / "data" / "hybrid_input.npz").exists():
        log("  package missing -- run f_hybrid_prepare.py on the laptop first (it must print READY).", 1)
        return
    tag = _tag(a.d, a.q, a.k)
    z = np.load(PKG / "data" / "hybrid_input.npz")
    n_months = int(len(z["month_index"]))
    if a.months == "smoke":
        log("  SMOKE mode: hyperparameter months_cap=3 -> the entry runs only the first 3 months.", 1)
    hp = {"Q": str(a.q), "d": str(a.d), "K": str(a.k), "batch": str(CB.BATCH_SIZE),
          "use_gpu": "1" if "g4dn" in a.instance or "p3" in a.instance else "0",
          "reverse_string": "0", "rev_intra": "0", "tag": tag,
          "months_cap": "3" if a.months == "smoke" else "0"}
    est_min = {"ml.m5.xlarge": 20, "ml.m5.4xlarge": 12, "ml.g4dn.xlarge": 15, "ml.p3.2xlarge": 10
               }.get(a.instance, 20) if a.months != "smoke" else 6
    est_cr = est_min * RATES.get(a.instance, 7.5)
    log(f"  job: name={a.name or tag}  instance={a.instance}  months={'3 (smoke)' if a.months == 'smoke' else n_months}", 1)
    log(f"  hyperparameters: {hp}", 1)
    log(f"  PROJECTED: ~{est_min} min incl. provisioning+pip -> ~{est_cr:.0f} credits "
        f"({RATES.get(a.instance, 7.5)}/min, 1-min minimum)  cap {a.max_hours} h", 1)
    if a.dry_run:
        log("  DRY RUN -- nothing submitted, 0 credits. Re-run without --dry-run on the Lab pod.", 1)
        return
    from braket.aws import AwsQuantumJob                          # qBraid intercepts creds on pod
    from braket.jobs.config import InstanceConfig, StoppingCondition
    kwargs = dict(
        device="arn:aws:braket:::device/quantum-simulator/amazon/sv1",   # routing register only; $0 SV1
        source_module=str(PKG),
        entry_point=f"{PKG.name}.hybrid_entry:main",
        job_name=(a.name or f"{tag}-{time.strftime('%m%d-%H%M')}").replace("_", "-"),
        instance_config=InstanceConfig(instanceType=a.instance, volumeSizeInGb=30, instanceCount=1),
        stopping_condition=StoppingCondition(maxRuntimeInSeconds=int(a.max_hours * 3600)),
        hyperparameters=hp,
        input_data={"reservoir": str(PKG / "data" / "hybrid_input.npz")},
        wait_until_complete=False,
    )
    if a.resume_arn:
        kwargs["copy_checkpoints_from_job"] = a.resume_arn
        log(f"  resuming from checkpoints of {a.resume_arn}", 1)
    job = AwsQuantumJob.create(**kwargs)
    log("=" * 92)
    log(f"  SUBMITTED.  ARN = {job.arn}", 0)
    log("  Track it in the qBraid Console -> Jobs tab (live logs there too). You may STOP this pod now.", 0)
    log(f"  Later, on any machine:  python cloud_scaling/f_hybrid_submit.py --mode fetch --arn {job.arn}", 0)
    Path("logs").mkdir(exist_ok=True)
    with open("logs/hybrid_jobs.jsonl", "a") as f:
        f.write(json.dumps({"ts": time.time(), "arn": job.arn, "tag": tag, "hp": hp,
                            "instance": a.instance}) + "\n")
    TC.run_summary(str(_HERE), a.run_id, a.instance, a.started, d=a.d, Q=a.q, K=a.k,
                   status="submitted", notes=f"hybrid job {job.arn}")


def mode_fetch(a):
    if not a.arn:
        log("  --arn required for fetch.", 1); return
    from braket.aws import AwsQuantumJob
    job = AwsQuantumJob(a.arn)
    st = job.state()
    log(f"  job state: {st}", 1)
    if st not in ("COMPLETED", "FAILED"):
        log("  not finished yet -- try again later (or job.logs() to stream).", 1); return
    outdir = ROOT / "logs" / "hybrid_results" / a.arn.split("/")[-1]
    outdir.mkdir(parents=True, exist_ok=True)
    job.download_result(extract_to=str(outdir))
    log(f"  downloaded + extracted to {outdir}", 1)
    # locate manifest + features, then unpack per-month partials into logs/refit_partials/<tag>/
    feats = list(outdir.rglob("hybrid_features.npz"))
    man = list(outdir.rglob("manifest.json"))
    if not feats:
        log("  no hybrid_features.npz in results (job failed before aggregate?) -- check manifest/logs; "
            "checkpoints may still hold partial months (resubmit with --resume-arn).", 1)
        return
    z = np.load(feats[0], allow_pickle=True)
    tag = str(z["tag"]); months = z["month_index"].astype(int); F = z["features"]
    rs, ri = [bool(x) for x in z["bit_order"]]
    pdir = TC._partials_dir(tag)
    for i, m in enumerate(months):
        TC._write_partial(tag, int(m), {
            "month_index": int(m), "d": int(z["d"]), "Q": int(z["Q"]), "K": int(z["K"]), "L": int(z["L"]),
            "bit_order": [rs, ri], "n_features": int(F.shape[1]), "feat": F[i].tolist(),
            "status": "ran", "ts": time.time(), "schema_version": "1.0.0",
            "tag": tag, "script": "hybrid_entry.py", "script_version": "fetched"})
    log(f"  unpacked {len(months)} month partials -> {pdir}", 1)
    if man:
        log(f"  manifest: {json.load(open(man[0]))}", 1)
    log(f"  provenance receipt (for the paper): saved job metadata -> {outdir / 'job_receipt.json'}", 1)
    json.dump(job.metadata(), open(outdir / "job_receipt.json", "w"), indent=2, default=str)
    log(f"  next: python cloud_scaling/f_hybrid_submit.py --mode score --q {int(z['Q'])} --k {int(z['K'])}", 1)


def mode_score(a):
    tag = _tag(a.d, a.q, a.k)
    prep = TC.prep_once(a.v3_npz)
    parts = TC._read_partials(tag)
    if not parts:
        log(f"  no partials under tag {tag} -- run fetch first.", 1); return
    window = sorted(parts.keys())
    log(f"  scoring {len(window)} months from {tag} with the SAME readout as the ladder", 1)
    F_win, aligned = TC.assemble_window_features(tag, window)       # coverage gate
    T = prep["Z"].shape[0]
    Fd = np.zeros((T, F_win.shape[1]))
    for i, m in enumerate(aligned):
        Fd[m] = F_win[i]
    ql, sc = TC.score(prep, Fd, window, a.seed)
    har = CB.WALL["har_rv"]
    log("=" * 92)
    log(f"  Q={a.q} HYBRID colDSB = {ql:.4f}   vs HAR {har:.4f} ({100 * (ql - har) / har:+.1f}%)", 0)
    CB.log_ladder_row(f"hybrid:{a.instance}", a.d, a.q, a.k, len(window), ql, 0.0,
                      status="ran", tag=tag)
    log(f"  appended to {CB.LADDER_CSV}", 1)


def main():
    ap = argparse.ArgumentParser(description="Hybrid Job submit/fetch/score for Q20/25")
    ap.add_argument("--mode", choices=["submit", "fetch", "score"], default="submit")
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--q", type=int, default=20)
    ap.add_argument("--k", type=int, default=2000)
    ap.add_argument("--months", choices=["all", "smoke"], default="all")
    ap.add_argument("--instance", default="ml.g4dn.xlarge",
                    choices=list(RATES.keys()))
    ap.add_argument("--name", default="")
    ap.add_argument("--max-hours", dest="max_hours", type=float, default=3.0)
    ap.add_argument("--dry-run", dest="dry_run", action="store_true")
    ap.add_argument("--resume-arn", dest="resume_arn", default="")
    ap.add_argument("--arn", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    a = ap.parse_args()
    a.started = time.time(); a.run_id = CB.new_run_id()
    log("=" * 92)
    log(f"F HYBRID SUBMIT  v{__version__}   mode={a.mode}  d={a.d} Q={a.q} K={a.k}")
    log("=" * 92)
    {"submit": mode_submit, "fetch": mode_fetch, "score": mode_score}[a.mode](a)


if __name__ == "__main__":
    main()
