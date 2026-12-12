#!/usr/bin/env python3
"""
FULL PATH: C:/Users/milan/code/neuroagent_qrc/config/config_baseline_db.py

config/config_baseline_db.py
============================
THE SINGLE SOURCE OF TRUTH for the whole NeuroAgent QRC project.

Everything important lives here and ONLY here:
  - the repo FOLDER MAP + NAMING convention (so we never reinvent the layout),
  - all PATHS, the dataset SPLIT, and every PROTOCOL parameter (washout, lags, seeds),
  - the LITERATURE anchors (Li et al.),
  - the RESULTS REGISTRY: every verified wall number with the exact split it was
    measured on and its provenance -- written by the baseline scripts, read by the
    paper and by tools/results_db.py.

RULE: no script hardcodes a path, split, parameter, or result number. It imports
this file. The three old configs (data_config.py, qrc_config.py, baselines.py) are
now thin shims that re-export from here, so every existing `import data_config as
dcfg` / `import qrc_config as qcfg` / `import baselines as B` keeps working unchanged.

version: 1.2.18
CHANGELOG
  1.2.18 (2026-07-13) FIX: IQM_EMERALD_DISCOVERY max_qubits/mux_packing corrected from 54 to 53 --
         a real submission at Q=54 was rejected by the live device ("used 54 qubits which is more
         than device count 53"). GA spec and device metadata both said 54; the live allocator is
         authoritative and enforces 53, almost certainly one qubit disabled by calibration since
         GA. iqm_emerald_submit.py v1.1.2 now also checks the LIVE count at runtime so a future
         recalibration can't cause the same failure silently.
  1.2.17 (2026-07-13) Update IQM_EMERALD_DISCOVERY["mux_packing"] from the 3-module placeholder to
         [[54]] -- the frontier sweep (iqm_emerald_frontier_sweep.py) found ring/nn at L=5, Trotter=1
         hit the real 54-qubit ceiling BEFORE the 1% noise floor (fid~6.7-7.0% at Q=54), so a single
         reservoir covers the whole chip in one task; no modular split needed on this device.
  1.2.16 (2026-07-13) Add IQM_EMERALD_DISCOVERY (mirrors RIGETTI_DISCOVERY; free D0+frontier pattern,
         capped at Emerald's real 54-qubit ceiling) + PUBLISHED_2Q_ERR entry for aws:iqm:qpu:emerald
         (0.005, cited GA announcement) -- Emerald supports dynamic circuits over the STANDARD Braket
         path (ordinary per-shot/task USD billing) and has roughly half Rigetti's published 2q error,
         making it worth probing before further Rigetti spend. Also FIX a silent cost gap: the Rigetti
         QCS path (rigetti:rigetti:qpu:cepheus-1-108q -- the only Rigetti path with reset, so the only
         one our real circuit can use) was entirely missing from DEVICE_COSTS, so device_cost() would
         have silently reported it as free; it is billed per-QPU-minute in qBraid credits (12,000/min,
         live pricing dump 20260713T073008_6b99Z), not per-shot/task like every other row, and the
         credit-to-USD rate is not yet confirmed. Added an explicit None sentinel so any future call
         crashes loudly instead of returning a silently wrong $0.
  1.2.15 (2026-07-13) Extend RIGETTI_DISCOVERY["sweep"]["sizes"] from [6,8,10,12,16,20,30] to add
         40,50,60,80,100,102 -- the Q=30 top of the old grid cleared the 1% floor comfortably for
         ring/nn (7.3%/6.6%), so the true ceiling was unmapped. Re-running local_rigetti_discovery_
         frontier.py with the extended grid found the real ceiling: nn/ring viable to Q=50 (L=5,
         Trotter=1; 2q=490/500, fid~1.1-1.2%), Q=60+ fails everywhere. NOTE: this version bump was
         shipped without this changelog entry in the same turn -- the __version__ string was correct
         but undocumented. Fixing that gap now; going forward the changelog entry ships in the SAME
         edit as any version bump, no exceptions.
  1.2.14 (2026-07-05) FIX verify_qbraid_org(): read org + credits via qbraid_core
         (QbraidSessionV1.get_user_auth_metadata + QbraidClientV1.get_credits_balance) -- the SAME
         path check_org_info.py proved works -- so callers get the REAL org id + credit balance
         instead of None/None (the old CLI-scrape returned a dict with no name/credits keys). Also
         DEMOTE the QBRAID_ORGANIZATION_ID env pin to a no-op: an A/B probe proved the SDK ignores it
         (org is resolved from the API key), and the old comment falsely blamed it for job failures --
         a debugging trap that cost real time. QBRAID_ORG_ID kept as a plain constant.
  1.1.1  (2026-06-25) Initial consolidation. Absorbs config/data_config.py (paths+split),
         config/qrc_config.py (quantum/protocol params), config/baselines.py (ladder
         math + Li anchors), and the results registry (record/audit/check_paper). Seeds
         the registry with the 2026-06-25 VERIFIED wall (HAR/ESN/GARCH/LSTM/persistence/
         train-mean, all re-run, all reproduce) and its real per-model split.
  1.1.2  (2026-06-26) Add the LOGGING subsystem (all runs, local + cloud): logs/ dir,
         central logs_summary.csv (one row per run: device/start/end/status/counts/metric),
         per-script granular ledger logs/log_<script>.csv (one row per API job event:
         submitted/returned/failed/retry, with timestamp/job_id/wall_s/error). Thread-safe
         append (the cloud submit loop is multi-threaded). jobs_done() drives skip-if-returned
         resume. device_tag() canonicalises device ids (local/qbraidqir/ionqsim/...).
         migrate_cloud_runs_log() folds the old cloud_runs_log.csv in (and salvages ColDSB/
         vs-Li/vs-HAR from its notes so historical runs are chartable).
  1.1.3  (2026-06-26) Add CHECKPOINTS (logs/checkpoints/): save_checkpoint/load_checkpoints
         persist each finished item (e.g. a returned cloud circuit's counts) with an atomic
         tmp->os.replace write, so a long run resumes from where it stopped and only the
         FAILED items are re-run -- never a lost overnight run again.
  1.1.4  (2026-06-26) Add `check_paper` CLI: `python config/config_baseline_db.py check_paper`
         asserts PAPER_CLAIMS (the paper draft's wall numbers) against the live registry and
         prints PASS/FAIL with per-row drift -- so the paper-vs-registry check is one command,
         never eyeballed.
  1.1.5  (2026-06-26) Add the DATA CATALOG (every processed .npz documented in one place) + a
         `data` CLI (`python config/config_baseline_db.py data`) that prints it AND live-inspects
         each file on disk (real keys + date span) so the catalog can't drift from the files.
  1.2.7  (2026-07-03) PARALLEL-SAFE logging: _append_row + code_inventory retry on cross-process
                      file locks (Windows WinError 32); inventory writes via unique-tmp+atomic replace.
  1.2.6  (2026-07-03) add OBJECTIVE1_DEVICES cloud-first policy (sv1 > ionq-sim > qir-sv; all
                      free, reach Q25); LocalAer marked offline-fallback-only. Cloud is the deliverable.
  1.2.5  (2026-07-01) CLOUD_RETRY += coverage_retries/coverage_wait_s: after a full window pass,
                      cloud_refit_qlike resubmits still-missing months before the gate raises.
  1.2.4  (2026-06-30) add CLOUD_RETRY (max_tries=6 + exponential backoff) so transient qBraid
                      network blips retry instead of skipping a month (which tripped the gate).
  1.2.3  (2026-06-30) config now self-registers its OWN code_inventory row ON IMPORT (was only
                      under __main__, so the inventory went stale at 1.1.18) -- fixes the
                      single-source consistency for config itself.
  1.2.2  (2026-06-30) add REFIT_WINDOW (full-cloud-refit: n_train/n_test straddle split, K,
                      max_inflight=8, high_q_threshold=16, budget_h=12, sigma 3/5, smoke_q) +
                      module-level HIGH_Q_THRESHOLD for the decoder switch. Single source.
  1.2.0  (2026-06-29) Track C cloud-scaling config: SCALING_LADDER sizes->5..30, +eval_window
                      +inj_scale; add SHOTS_SWEEP (Exp1) + ENCODING_AT_SCALE (Exp3) blocks.
  1.1.14 (2026-06-26) SCALING_LADDER K 4000->2000 (Lever C: <= qir-sv cap, one job/circuit, no shard)
         + max_inflight=3 (Lever B async concurrency). Curve now at K=2000; anchor Q6=0.1763 was K=4000
         (shot-noise-level difference only).
  1.1.13 (2026-06-26) Add DEVICE_SHOT_CAP + device_shot_cap(): qir-sv rejects >2000 shots/job, so
         K>cap is sharded into <=cap sub-jobs and counts SUMMED (chunk-and-aggregate; exact for a sim).
  1.1.12 (2026-06-26) Add SCALING_LADDER (monthly daily-stream QLIKE vs Q on the free qir-sv sim;
         sizes 12/16/20/24/28, K=4000, anchor Q6=0.1763) -- the qubit-scaling result.
  1.1.11 (2026-06-26) Register the Rigetti QCS/Quil access path (rigetti:rigetti:qpu:cepheus-1-108q,
         tag rigetti_qcs) distinct from the AWS Braket path. KEY: the QCS/Quil path supports mid-circuit
         measurement + dynamic control flow + active reset (Braket does not), so the reset-based reservoir
         can target Cepheus via QCS. The QCS ISA (architecture edges + instructions + per-edge CZ
         characteristics) is the source of REAL connectivity + 2q error.
  1.1.10 (2026-06-26) Add PUBLISHED_2Q_ERR (vendor median 2q error, cited) + make device_2q_error
         three-tier (measured -> published -> assumed). Rigetti Cepheus published CZ error = 0.9%
         (99.1% median fidelity, Apr 2026), so the frontier uses a REAL number even before a live
         calibration. (Separately established this session: Braket dynamic circuits / mid-circuit reset
         are IQM-Garnet-only, NOT Rigetti -- the reset-based reservoir cannot run on Cepheus as-is.)
  1.1.9  (2026-06-26) Add RIGETTI_DISCOVERY["sweep"] (frontier-map params: sizes/L/trotter/coupling +
         fid_floor) so the local hardware-viable-frontier sweep reads every parameter from config.
  1.1.8  (2026-06-26) Add DEVICE CALIBRATION: save_calibration/load_calibration/device_2q_error +
         CALIBRATION_DIR. The D0 probe writes the MEASURED per-2q-gate error (and reset support) here;
         the Rigetti depth sweep reads it so its fidelity projection uses true device numbers, not a
         guess (returns (error, "measured"|"assumed") so honesty is explicit in the output).
  1.1.7  (2026-06-26) Add DEVICE_COSTS + device_cost() (USD per shot/task/min, from the annotated
         qbraid inventory -- the one place cost lives; every projection reads it) and the
         RIGETTI_DISCOVERY config block (Paper-1 scaling capstone: gate-model reservoir on the REAL
         107q Rigetti Cepheus; size ladder 20/30/40/50, 200 shots, 3 vol regimes, spatial-multiplex
         packing). Anchored to Yasuda et al. arXiv:2310.06706. No behaviour change to existing CLIs.
  1.1.6  (2026-06-26) Lock the catalog to the on-disk truth (ran `data`): v3/v4 store the daily
         stream as 'daily_ret'+'max_days'+'n_days'; v4 (WEEKLY, 3548 wks) ALREADY carries it, so
         load_daily(v4) IS the weekly daily-stream source -- the planned sp500_daily_weekend_indices
         file is NOT needed (marked not_needed). har_baseline_sp500.npz is HAR OUTPUTS (pred/y_true/
         beta, n=206), not input data.

RUN
  show the verified wall + comparability guards:   python config/config_baseline_db.py audit
  check a paper draft's numbers against it:         (programmatic) check_paper({...})
"""
from __future__ import annotations

__version__ = "1.2.18"

# -----------------------------------------------------------------------------
# qBraid organization: resolved from the API KEY, NOT from an env var.
# A controlled A/B probe (2026-07-05) proved the SDK IGNORES QBRAID_ORGANIZATION_ID:
# with the var set and unset, the key resolves to the SAME org (507f1f77bcf86cd799439011)
# and jobs complete identically. The earlier comment here blamed job failures on this
# pin -- that was WRONG (the real cause was a transient qBraid job-runner outage), and the
# false lead cost debugging time. We therefore do NOT set the env var anymore; we keep the
# id only as a plain constant for the read-only org diagnostic below.
# -----------------------------------------------------------------------------
QBRAID_ORG_ID = "507f1f77bcf86cd799439011"


_ORG_CHECK_CACHE = {"done": False, "result": None}


def verify_qbraid_org(quiet=False):
    """Best-effort diagnostic: print the org tied to THIS api key + its credit balance, so a routing
    or funding problem is VISIBLE before a run burns hours. Never raises -- on any failure it prints
    what it can and returns None, so it is safe at the top of any script. Caches its result for the
    process (a second call, e.g. auto-triggered inside load_device(), returns the cache silently).

    METHOD: qbraid_core -- QbraidSessionV1.get_user_auth_metadata() (GET /users/verify) for the org id,
    then QbraidClientV1.get_credits_balance() (GET /billing/credits/balance) for credits. This is the
    EXACT path check_org_info.py verified against the installed SDK, and it returns a dict with real
    'name'/'credits'/'org_id'/'user' keys (the old CLI-scrape returned raw text with none of those, so
    every caller printed org=None credits=None even when the CLI clearly showed the balance)."""
    if _ORG_CHECK_CACHE["done"]:
        return _ORG_CHECK_CACHE["result"]

    result = None
    try:
        from qbraid_core.sessions import QbraidSessionV1
        session = QbraidSessionV1()                        # reads api-key/url from ~/.qbraid/qbraidrc
        meta = session.get_user_auth_metadata()
        org_id = meta.get("organizationId")
        tier = meta.get("subscriptionTier")
        user = meta.get("userEmail") or meta.get("userName")
        credits = None
        try:
            from qbraid_core.client import QbraidClientV1
            bal = QbraidClientV1(session=session).get_credits_balance()
            credits = bal.get("qbraidCredits") if isinstance(bal, dict) else None
        except Exception as _e_bal:
            if not quiet:
                print(f"  [org-check] (credit balance unavailable: {type(_e_bal).__name__}: "
                      f"{str(_e_bal)[:100]})")
        result = {"org_id": org_id, "name": f"{tier} org {org_id}" if tier else str(org_id),
                  "credits": credits, "user": user, "tier": tier}
        if not quiet:
            print("  [org-check] " + "=" * 60)
            print(f"  [org-check] user    : {user}")
            print(f"  [org-check] org id  : {org_id}   (tier: {tier})")
            print(f"  [org-check] credits : {credits}")
            if credits is not None and credits <= 0:
                print("  [org-check] WARNING: 0 credits -- paid devices (e.g. SV1) will fail.")
            print("  [org-check] " + "=" * 60)
    except Exception as e:
        if not quiet:
            print(f"  [org-check] could not verify (non-fatal, continuing): {type(e).__name__}: "
                  f"{str(e)[:140]}")
        result = None

    _ORG_CHECK_CACHE["done"] = True
    _ORG_CHECK_CACHE["result"] = result
    return result

import csv
import json
import sys
import threading
from datetime import datetime, timezone
from math import comb
from pathlib import Path

# =============================================================================
# 1. FOLDER MAP + NAMING CONVENTION   (the agreed standard, as data)
# =============================================================================
# Purpose of every top-level folder and how files in it are named. Reference this
# (don't reinvent paths). "live" = current pipeline; "data" = artifacts; "archive"
# = kept for provenance but not on the active path.
FOLDERS = {
    "config":          {"role": "live", "purpose": "ALL configuration + this single source of truth"},
    "data/raw":        {"role": "data", "purpose": "untouched source data, as downloaded"},
    "data/processed":  {"role": "data", "purpose": "built artifacts (npz/json); figures/ for plots"},
    "encoding":        {"role": "live", "purpose": "input-encoding stages (angle, MNIST)"},
    "training":        {"role": "live", "purpose": "readout + HAR fit stages (NN_<name>.py)"},
    "reservoir":       {"role": "live", "purpose": "the QRC engine only"},
    "experiments":     {"role": "live", "purpose": "QRC experiment stages + shared *_lib.py"},
    "capacity":        {"role": "live", "purpose": "information-processing-capacity (IPC) probe"},
    "t1_financial":    {"role": "live", "purpose": "Track-1 regime-classification task (separate from RV)"},
    "cloud_runs":      {"role": "live", "purpose": "QPU/cloud campaigns + *_how_to_run.txt guides"},
    "runs":            {"role": "data", "purpose": "campaign outputs: runs/<cell_tag>/ledger.jsonl"},
    "d1_checkpoints":  {"role": "data", "purpose": "d1 qudit campaign checkpoints/ledgers"},
    "tools":           {"role": "live", "purpose": "derived read-only views over runs (results_db.py)"},
    "skill":           {"role": "live", "purpose": "packaged QRC skill (SKILL.md + driver)"},
    "docs":            {"role": "data", "purpose": "papers + writeups (NeuroAgent_QRC_Finance_v*.docx)"},
}
NAMING = {
    "baseline_script":   "<model>_baseline.py            (repo root; run individually)",
    "training_stage":    "training/NN_<name>.py",
    "experiment_stage":  "experiments/qrc_NN_<name>.py",
    "shared_lib":        "experiments/<name>_lib.py",
    "cloud_script":      "cloud_runs/qbraidqir_<name>.py",
    "how_to_run":        "cloud_runs/<track>_how_to_run.txt",
    "xai_companion":     "<script_stem>_xai.txt          (auto-written on completion)",
    "processed_artifact":"data/processed/<model>_baseline_sp500.json / *.npz",
    "campaign_ledger":   "runs/<engine>_d<d>_Q<Q>_g<g>_tau<tau>_K<K>_<scheme>/ledger.jsonl",
    "version":           "internal __version__ starting 1.1.1; PATCH bump per change; changelog in header",
}

# =============================================================================
# 2. PATHS   (repo-relative; this file lives in <repo>/config/)
# =============================================================================
REPO_ROOT     = Path(__file__).resolve().parent.parent
DATA_DIR      = REPO_ROOT / "data"
RAW_DIR       = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
FIGURES_DIR   = PROCESSED_DIR / "figures"
RUNS_DIR      = REPO_ROOT / "runs"
DOCS_DIR      = REPO_ROOT / "docs"
MANIFEST      = DATA_DIR / "manifest.json"
LOGS_DIR      = REPO_ROOT / "logs"            # ALL run logs live here (local + cloud)
LOGS_SUMMARY_CSV = LOGS_DIR / "logs_summary.csv"   # one row per RUN (the central summary)
CHECKPOINTS_DIR  = LOGS_DIR / "checkpoints"        # per-item run state, so long runs resume

# =============================================================================
# DATA CATALOG  --  what each processed .npz is, where it lives, what is inside.
# The ONE place to answer "which file do I load for X, and what's in it?".
#   Run:  python config/config_baseline_db.py data
#   -> prints this catalog AND live-inspects each file on disk (real keys + date span),
#      so the catalog can never silently drift from the actual files.
#   status: "confirmed" = keys verified against the file by inspection;
#           "inferred"  = deduced from the scripts that load it (run `data` to verify, then lock);
#           "to_build"  = planned, does not exist yet.
# All files live under PROCESSED_DIR (data/processed/).
# =============================================================================
DATA_CATALOG = {
    "sp500_clean_v2.npz": {
        "status": "confirmed", "freq": "monthly", "n": 816, "span": "1950-01-31 .. 2017-12-31",
        "desc": "Core MONTHLY S&P 500 realized-variance dataset. 816 contiguous months (68y x 12). No daily stream.",
        "keys": ["dates", "rv_var", "rv_vol", "log_rv_var", "log_rv_vol", "rvq", "rva", "ret",
                 "absret", "rs_plus", "rs_minus", "bv", "cont", "jump", "signed_jump", "n_days", "rv_per_day"],
        "used_by": "monthly RV arrays; the monthly HAR/ESN/GARCH/LSTM baselines read these columns",
    },
    "sp500_clean_v3.npz": {
        "status": "confirmed", "freq": "monthly + DAILY stream", "n": 816, "span": "1950-01-31 .. 2017-12-31",
        "desc": "v2 monthly arrays PLUS the daily-return stream (key 'daily_ret' = per-month returns padded "
                "to 'max_days'; 'n_days' gives the valid count per month). The DAILY-STREAM reservoir input "
                "behind the 0.176 monthly headline. load_daily(v3) flattens it -> flat daily series + month_end.",
        "keys": ["...v2 17 keys...", "daily_ret", "max_days"],
        "used_by": "cloud_qrc.daily_qlike, qrc_bestprep_05_daily, dirac3_export_features (monthly daily-stream)",
    },
    "sp500_clean_v4.npz": {
        "status": "confirmed", "freq": "WEEKLY (+ daily stream)", "n": 3548, "span": "1950-01-07 .. 2017-12-29",
        "n_train": 2570, "n_test": 927,
        "desc": "WEEKLY realized-variance dataset (the weekly track), 3548 weeks. Per-week rv_var, rvq, rva, "
                "ret, log_rv_var -- AND it ALREADY carries the daily stream per week ('daily_ret' padded to "
                "'max_days', 'n_days' valid/week; 'cadence' marks it weekly). So load_daily(v4) yields the "
                "flat daily series + WEEK_END indices directly -- this file IS the weekly daily-stream source "
                "for QRC S3 (no separate file needed).",
        "keys": ["...v2 17 keys...", "cadence", "daily_ret", "max_days"],
        "used_by": "weekly_baselines_v4 / weekly_esn_v4 / weekly_garch_v4 / weekly_lstm_v4 / weekly_split_v4; "
                   "AND weekly QRC S3 via load_daily(v4)",
    },
    "har_baseline_sp500.npz": {
        "status": "confirmed", "freq": "monthly (RESULTS, not input)", "n": 206,
        "desc": "The monthly HAR baseline's saved OUTPUTS on the 206-month test set: 'pred' (HAR forecasts), "
                "'y_true' (realized), 'beta' (fitted HAR coefficients). NOT an input dataset.",
        "keys": ["pred", "y_true", "beta"],
        "used_by": "training/02_har_baseline.py (writes it); downstream HAR result reporting",
    },
    "sp500_clean.npz": {
        "status": "confirmed", "freq": "monthly (legacy)", "n": 816, "span": "1950-01-31 .. 2017-12-31",
        "desc": "Original pre-versioning monthly clean dataset (9 cols, no realized-measure extras). "
                "Superseded by sp500_clean_v2.npz; kept for provenance only.",
        "keys": ["dates", "rv_var", "rv_vol", "log_rv_var", "log_rv_vol", "rvq", "rva", "ret", "absret"],
        "used_by": "(legacy / superseded -- do not use for new work)",
    },
    "sp500_daily_weekend_indices_v4.npz": {
        "status": "not_needed", "freq": "(was: daily stream + week_end)",
        "desc": "NOT BUILT -- discovery showed sp500_clean_v4.npz ALREADY carries 'daily_ret'/'n_days', so "
                "load_daily(sp500_clean_v4.npz) produces the flat daily series + week_end directly. This "
                "planned file is redundant; use v4. (Kept here to document the decision.)",
        "used_by": "(none -- superseded by sp500_clean_v4.npz)",
    },
}
# =============================================================================
# 3. GLOBAL REPRODUCIBILITY
# =============================================================================
SEED       = 42                       # fix everywhere
SEEDS      = list(range(42, 50))       # standard 8-seed block 42..49 (16 -> range(42,58))
CLIP_SIGMA = 5.0                       # winsorise normalised series at +/- this many sigma

# =============================================================================
# 4. DATASET SPLITS   (the ONE split definition; date-based)
# =============================================================================
# SP500 split is by DATE (train_end). load_task() returns the RAW masks (609/207);
# after each model's warmup the EVALUATED test set is a shared 206 months (train
# differs: HAR 598 via 12-mo lookback; ESN/GARCH/LSTM/QRC 569/606 via 40-step washout).
SP500 = {
    "raw_npz":   DATA_DIR / "sp500_logRV.npz",
    "proc_npz":  PROCESSED_DIR / "sp500_processed.npz",
    "start":     "1950-01-01",
    "end":       "2017-12-31",
    "train_end": "2000-09",            # last TRAIN month (inclusive)
    "horizon":   1,                    # forecast 1 month ahead (next logRV)
    "raw_split": (609, 207),           # load_task() raw masks (pre-warmup); never an evaluated number
    "test_shared": 206,                # the held-out months EVERY model forecasts (apples-to-apples)
}
NOAA = {
    "raw_npz":     DATA_DIR / "noaa_temp.npz",
    "proc_npz":    PROCESSED_DIR / "noaa_processed.npz",
    "stations":    ["singapore", "london", "chicago"],
    "train_years": (2000, 2018),
    "test_years":  (2019, 2023),
    "horizon":     7,
}
MNIST = {"seq_npz": DATA_DIR / "mnist_seq.npz", "steps": 28}

# =============================================================================
# 5. PROTOCOL + QUANTUM PARAMETERS   (was qrc_config.py)
# =============================================================================
QLIKE_DEF = "variance"                 # loss is variance-QLIKE: mean(RV/h - log(RV/h) - 1)

# reservoir size
N_INPUT   = 2
N_MEMORY  = 4
N_QUBITS  = N_INPUT + N_MEMORY
QUBIT_SWEEP = [4, 6, 8, 10, 12]
SIM_MODE   = "density"

# multi-timescale Trotter evolution
TAUS          = [0.25, 0.30, 0.35, 0.40]
TAU_BASELINE  = 0.35
TROTTER_STEPS = 0

# Hamiltonians
TOPOLOGY    = "ring"
ISING       = {"J": 1.0, "h": 1.0}
HEISENBERG  = {"J": 1.0}
GROVER_INIT = False
# transverse-field ratio g=h/J is a first-class ESP/forecast lever; sweet spot g~1.5-2
# (Step-0 finding). Daily-stream + scaling runs use G_DEFAULT below unless swept.
G_DEFAULT   = 1.5

# input injection + readout
RESET_INPUT = True
FEEDBACK    = False
LAGS        = 3                        # shared by QRC (d2) AND the ESN baseline -> apples-to-apples
WASHOUT     = 40                       # burn-in steps discarded (ESP convergence)
POLY_DEGREE = 2
RIDGE_ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]

# backend
SHOTS   = None
BACKEND = "statevector"


def n_poly_features(n_qubits: int = N_QUBITS, degree: int = POLY_DEGREE) -> int:
    """Number of readout features after polynomial expansion."""
    return n_qubits + comb(n_qubits, 2) if degree == 2 else n_qubits


# =============================================================================
# 6. LITERATURE ANCHORS   (Li et al. 2026, PRR 8 023028, Table II, S=1; was baselines.py)
# =============================================================================
# QR2 ensemble vs HAR: QLIKE 1.4004 vs 2.0431 -> 31.5% better (THEIR metric; compare
# relative-to-HAR, their QLIKE def differs from ours). The published target QRC must BEAT.
LI_ET_AL_EDGE_OVER_HAR = 0.315
LI_ET_AL_QLIKE_VS_HAR = {"RC": +0.028, "RCX": -0.193, "QR1": -0.294, "QR2": -0.315}
LI_ET_AL_MSE_VS_HAR   = {"RC": -0.024, "RCX": -0.262, "QR1": -0.289, "QR2": -0.302}

REFERENCES = [
    "Corsi, F. (2009). J. Financial Econometrics 7(2), 174-196.  [HAR-RV benchmark]",
    "Bucci, A. (2020). J. Financial Econometrics 18(3), 502-531.  [monthly S&P log-RV setup]",
    "Li, Q. et al. (2026). Phys. Rev. Research 8, 023028.  [QRC + RC/RCX baselines]",
    "Patton, A.J. (2011). J. Econometrics 160, 246-256.  [QLIKE robustness]",
    "Hansen, P.R. et al. (2011). Econometrica 79(2), 453-497.  [model confidence set]",
    "Bollerslev, T. (1986). J. Econometrics 31, 307-327.  [GARCH(1,1)]",
    "Hochreiter & Schmidhuber (1997). Neural Comput. 9, 1735-1780.  [LSTM]",
]

# =============================================================================
# 7. RESULTS REGISTRY   (verified wall numbers + their split + provenance)
# =============================================================================
# DEFAULT_WALL is the 2026-06-25 re-verified classical wall (all models re-run, all
# reproduce). It is the fallback the paper/results_db read if the live JSON is absent.
# Baseline scripts call record(...) to refresh a row from a real run (overwrites here
# via the JSON store). qlike_def='variance', target='rv_var', split_id=train_end for all.
REGISTRY_JSON = REPO_ROOT / "config" / "results_registry.json"
SPLIT_ID = SP500["train_end"]

DEFAULT_WALL = {
    # model:        (qlike,  ci,     n_train, n_test, role,                 notes)
    "train-mean":   (0.9034, 0.0,    569, 206, "trivial floor",      "arithmetic mean of variance (scaling_lib.load_task def)"),
    "GARCH(1,1)":   (0.6323, 0.0,    609, 206, "classical floor",    "Hansen-Lunde; arch MLE; alpha+beta=0.941"),
    "persistence":  (0.3750, 0.0,    569, 206, "naive",              "random walk h_t=RV_{t-1}"),
    "LSTM-fixed":   (0.3694, 0.0144, 606, 206, "trained network",    "Li et al. spec, fixed split, 8 seeds"),
    "HAR-RV":       (0.3209, 0.0,    598, 206, "BENCHMARK",          "Corsi 2009; OLS log-RV; 12-mo lookback"),
    "ESN":          (0.3080, 0.0023, 569, 206, "best classical",     "Li et al. RC; 8 seeds; QRC must beat this"),
    "Li-QR2":       (0.2198, 0.0,    0,   0,   "literature target",  "Li et al. QR2; ~31.5% over HAR (their metric)"),
}


def _registry_store() -> dict:
    """Live JSON store if present, else the DEFAULT_WALL seeded above."""
    if REGISTRY_JSON.exists():
        try:
            return json.loads(REGISTRY_JSON.read_text())
        except Exception:                                    # noqa: BLE001
            pass
    out = {}
    for m, (q, ci, ntr, nte, role, notes) in DEFAULT_WALL.items():
        out[m] = {"model": m, "qlike": q, "ci95": ci, "n_train": ntr, "n_test": nte,
                  "target": "rv_var", "qlike_def": QLIKE_DEF, "split_id": SPLIT_ID,
                  "role": role, "source_script": "(seeded default)",
                  "date_verified_utc": "2026-06-25", "notes": notes}
    return out


def wall() -> dict:
    """{model: qlike} convenience view for ladders/summaries (reads the registry)."""
    return {m: r["qlike"] for m, r in _registry_store().items()}


def record(model: str, qlike: float, n_train: int, n_test: int, ci95: float = 0.0,
           role: str = "", source: str = "", notes: str = "",
           target: str = "rv_var", qlike_def: str = QLIKE_DEF) -> dict:
    """Upsert one verified result into the registry JSON (atomic). Call this from a
    baseline/QRC script right after it computes its test QLIKE + knows its split."""
    db = _registry_store()
    db[model] = {"model": model, "qlike": round(float(qlike), 6), "ci95": round(float(ci95), 6),
                 "n_train": int(n_train), "n_test": int(n_test), "target": target,
                 "qlike_def": qlike_def, "split_id": SPLIT_ID, "role": role,
                 "source_script": Path(source).name if source else "",
                 "date_verified_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
                 "notes": notes}
    tmp = REGISTRY_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(db, indent=2, sort_keys=True))
    tmp.replace(REGISTRY_JSON)
    return db[model]


def audit() -> int:
    """Print the verified wall + comparability guards (same test set / loss / split)."""
    db = _registry_store()
    rows = sorted(db.values(), key=lambda r: r["qlike"])
    print("=" * 104)
    print(f"RESULTS REGISTRY  (split_id/train_end={SPLIT_ID}; raw {SP500['raw_split']}; "
          f"shared test {SP500['test_shared']})")
    print("=" * 104)
    print(f"  {'model':<13}{'QLIKE':>8} {'95%CI':>8}  {'n_tr':>5} {'n_te':>5}  "
          f"{'role':<17}{'source':<22}{'verified':<11}")
    print("  " + "-" * 100)
    for r in rows:
        ci = f"+/-{r['ci95']:.4f}" if r.get("ci95") else ""
        print(f"  {r['model']:<13}{r['qlike']:>8.4f} {ci:>8}  {r['n_train']:>5} {r['n_test']:>5}  "
              f"{r.get('role',''):<17}{r.get('source_script',''):<22}{r.get('date_verified_utc',''):<11}")
    print("  " + "-" * 100)
    # GUARD: every NON-literature model must share the same test set (apples-to-apples).
    te = {r["n_test"] for r in rows if r["n_test"] > 0}
    print(f"  GUARD test-set : {'OK -- all on n_test=' + str(te.pop()) if len(te)==1 else '*** FAIL *** ' + str(sorted(te))}")
    df = {(r["qlike_def"], r["target"]) for r in rows if r["n_test"] > 0}
    print(f"  GUARD loss     : {'OK -- ' + str(df.pop()) if len(df)==1 else '*** FAIL *** mixed ' + str(sorted(df))}")
    print("=" * 104)
    return 0


def check_paper(claims: dict) -> int:
    """claims: {model: (qlike, n_test)}. Flags any drift between a paper draft and the
    registry so a paper number can never silently disagree with a verified one."""
    db = _registry_store()
    print("PAPER vs REGISTRY drift check:")
    ok = True
    for model, (pq, pt) in claims.items():
        r = db.get(model)
        if r is None:
            print(f"  {model:<13} paper {pq:.4f}/n_test={pt}  -- NOT in registry"); ok = False; continue
        drift = abs(r["qlike"] - pq) >= 5e-4 or r["n_test"] != pt
        if drift:
            ok = False
        print(f"  {model:<13} paper {pq:.4f}/{pt}   registry {r['qlike']:.4f}/{r['n_test']}   "
              f"{'*** DRIFT ***' if drift else 'OK'}")
    print("  => " + ("all match." if ok else "fix the flagged numbers before shipping."))
    return 0 if ok else 1


# the numbers the CURRENT paper draft asserts (the "paper side" of the drift check; the registry above
# is the authority -- this is only what we compare against it). Update when the paper's wall changes.
PAPER_CLAIMS = {
    "train-mean":  (0.9034, 206),
    "GARCH(1,1)":  (0.6323, 206),
    "persistence": (0.3750, 206),
    "LSTM-fixed":  (0.3694, 206),
    "HAR-RV":      (0.3209, 206),
    "ESN":         (0.3080, 206),
    "Li-QR2":      (0.2198, 0),
}


# =============================================================================
# 8. LADDER HELPERS   (was baselines.py)
# =============================================================================
def vs_pct(model_qlike: float, ref_qlike: float) -> float:
    """Percent the model is BETTER than ref (positive = better, lower QLIKE)."""
    return 100.0 * (ref_qlike - model_qlike) / ref_qlike


def li_target(har_qlike: float) -> float:
    """QLIKE to MATCH Li et al.'s best (QR2, ~31.5% over HAR)."""
    return har_qlike * (1.0 - LI_ET_AL_EDGE_OVER_HAR)


def standing(model_qlike: float, har_qlike: float, persistence=None, train_mean=None) -> dict:
    lit = li_target(har_qlike); vh = vs_pct(model_qlike, har_qlike); vl = vs_pct(model_qlike, lit)
    if model_qlike <= lit:          status = "AT/AHEAD of Li et al. target"
    elif vh >= 5.0:                 status = "beats HAR, closing on Li et al."
    elif vh > 1.0:                  status = "beats HAR"
    elif vh >= -1.0:                status = "HAR parity"
    elif vh >= -10.0:               status = "below HAR"
    else:                           status = "well below HAR"
    d = {"qlike": model_qlike, "har_qlike": har_qlike, "li_target": lit,
         "vs_har_pct": vh, "vs_li_pct": vl,
         "gap_to_li_pct": max(0.0, 100.0 * (model_qlike - lit) / lit), "status": status}
    if persistence is not None: d["vs_persistence_pct"] = vs_pct(model_qlike, persistence)
    if train_mean is not None:  d["vs_train_mean_pct"] = vs_pct(model_qlike, train_mean)
    return d


def render_ladder(model_qlike: float, ladder: dict) -> str:
    lines = [f"  our QLIKE = {model_qlike:.4f}   (lower is better)",
             "  ---------------------------------------------------------------",
             f"  {'baseline':<22}{'QLIKE':>9}{'we are':>14}   verdict"]
    for name, ref in ladder.items():
        v = vs_pct(model_qlike, ref)
        verdict = "BETTER" if v > 0.5 else ("WORSE" if v < -0.5 else "tied")
        lines.append(f"  {name:<22}{ref:>9.4f}{v:>+12.1f}%   {verdict}")
    return "\n".join(lines)


def ordered_ladder(har_qlike: float, persistence=None, train_mean=None) -> dict:
    lad = {}
    if train_mean is not None: lad["train-mean"] = train_mean
    if persistence is not None: lad["persistence"] = persistence
    lad["HAR-RV"] = har_qlike
    lad["Li et al. target"] = li_target(har_qlike)
    return lad


# =============================================================================
# 9. LOGGING   (all runs, local + cloud -- the single place that defines log layout)
# =============================================================================
# Two levels:
#   logs/logs_summary.csv        one row per RUN  (the central summary)
#   logs/log_<script>.csv        one row per JOB EVENT (the granular, resumable ledger)
# Every script imports these helpers; nothing hardcodes a log path or column set.

# canonical short device tags (used in the `device` column everywhere)
DEVICE_TAGS = {
    "":                                  "local",
    "local":                             "local",
    "qbraid:qbraid:sim:qir-sv":          "qbraidqir",
    "ionq:ionq:sim:simulator":           "ionqsim",
    "azure:ionq:sim:simulator":          "ionqsim_azure",
    "aws:ionq:qpu:forte-1":              "ionqforte",
    "aws:ionq:qpu:forte-enterprise-1":   "ionqforte_ent",
    "aws:rigetti:qpu:cepheus-1-108q":    "rigetti",       # AWS Braket path (NO dynamic circuits/reset)
    "rigetti:rigetti:qpu:cepheus-1-108q":"rigetti_qcs",   # Rigetti QCS/Quil path (mid-circuit meas + reset)
    "aws:iqm:qpu:emerald":               "iqm",
}

def device_tag(device_id: str | None) -> str:
    """Short canonical name for the `device` column: local / qbraidqir / ionqsim / ..."""
    if not device_id:
        return "local"
    if device_id in DEVICE_TAGS:
        return DEVICE_TAGS[device_id]
    parts = [p for p in str(device_id).replace(":", " ").split() if p]
    return ("".join(parts[-2:])[:16] if parts else "unknown")

# -----------------------------------------------------------------------------
# DEVICE COSTS  (from qbraid_inventory_annotated.csv; USD). The ONE place cost lives.
# Update here when the inventory/pricing changes -- every projection reads device_cost().
# -----------------------------------------------------------------------------
DEVICE_COSTS = {
    "aws:rigetti:qpu:cepheus-1-108q": {"per_shot": 0.0425, "per_task": 30.0, "per_min": 0.0},  # 107q gate REAL -- Braket path, NO reset support, CANNOT run our circuit (see device_tag comment above)
    "rigetti:rigetti:qpu:cepheus-1-108q": {"per_shot": None, "per_task": None, "per_min": None},
        # QCS/Quil path -- the ONLY Rigetti path with mid-circuit reset, so THIS is the one our actual
        # reservoir circuit must use, not the Braket row above. Billed PER-QPU-MINUTE in qBraid CREDITS
        # (12,000 credits/min per live QCS probe pricing dump, run 20260713T073008_6b99Z) -- a different
        # unit AND a different billing model (per-minute, not per-shot/task) from every other row here.
        # Credit-to-USD conversion not yet confirmed -- check the qBraid billing dashboard before relying
        # on a dollar figure. Deliberately None, not 0.0: a zero here would make device_cost() silently
        # report this device as FREE, which it is very much not (12,000 credits was ~64% of the account's
        # ~18,817-credit balance as of 2026-07-13, for ONE QPU-minute) -- None forces a loud crash instead
        # of a silently wrong number if anything calls device_cost() on this id before spend is approved.
    "aws:rigetti:qpu:ankaa-3":         {"per_shot": 0.09,   "per_task": 30.0, "per_min": 0.0},   # 84q gate REAL
    "aws:ionq:qpu:aria-1":             {"per_shot": 3.0,    "per_task": 30.0, "per_min": 0.0},   # 25q trapped-ion REAL
    "aws:ionq:qpu:forte-1":            {"per_shot": 8.0,    "per_task": 30.0, "per_min": 0.0},   # 36q trapped-ion REAL
    "aws:quera:qpu:aquila":           {"per_shot": 1.0,    "per_task": 30.0, "per_min": 0.0},   # 256q analog REAL
    "aws:iqm:qpu:emerald":            {"per_shot": 0.16,   "per_task": 30.0, "per_min": 0.0},   # 54q gate REAL -- supports dynamic circuits/reset (AWS GA blog, 2025-07-21); standard per-shot/task Braket billing, not per-minute
    "aws:iqm:qpu:garnet":             {"per_shot": 0.145,  "per_task": 30.0, "per_min": 0.0},   # 20q gate REAL
    "aws:aws:sim:tn1":                {"per_shot": 0.0,    "per_task": 0.0,  "per_min": 27.5},  # 50q tensor-net SIM
    "aws:aws:sim:sv1":                {"per_shot": 0.0,    "per_task": 0.0,  "per_min": 7.5},   # 34q statevector SIM
    "qbraid:qbraid:sim:qir-sv":       {"per_shot": 0.0,    "per_task": 0.0,  "per_min": 0.0},   # 30q FREE
    "ionq:ionq:sim:simulator":        {"per_shot": 0.0,    "per_task": 0.0,  "per_min": 0.0},   # 29q FREE
}

def device_cost(device_id: str, shots: int = 0, tasks: int = 1, minutes: float = 0.0) -> float:
    """USD for `tasks` tasks, each running `shots` shots (+ optional total device minutes).
    `shots` is PER TASK, so shot cost = tasks*shots*per_shot. Returns 0.0 for unknown/free
    devices. Single source for every cost projection."""
    c = DEVICE_COSTS.get(device_id, {})
    return tasks * c.get("per_task", 0.0) + tasks * shots * c.get("per_shot", 0.0) + minutes * c.get("per_min", 0.0)

# -----------------------------------------------------------------------------
# DEVICE CALIBRATION  (MEASURED per-device params, written by the D0 capability probe).
# The Rigetti depth sweep's fidelity model must use the REAL 2-qubit error, not a guess;
# D0 captures it from device metadata and persists it here, the sweep reads it back.
# -----------------------------------------------------------------------------
CALIBRATION_DIR = LOGS_DIR / "calibration"
DEFAULT_2Q_ERR  = 0.005   # last-resort placeholder when nothing better is known
# PUBLISHED per-device 2q error (1 - vendor median 2q fidelity), with citation. Real numbers, not
# guesses -- used when the live device metadata does not expose a value (qBraid's profile does not).
PUBLISHED_2Q_ERR = {
    # Rigetti Cepheus-1-108Q: median CZ fidelity 99.1% at launch (Apr 2026), targeting 99.5% later 2026.
    # Source: Rigetti GA announcement / AWS Braket launch blog. Native gate = CZ.
    "aws:rigetti:qpu:cepheus-1-108q":     0.009,
    "rigetti:rigetti:qpu:cepheus-1-108q": 0.009,   # same Cepheus device, QCS access path
    # IQM Emerald: 99.5% two-qubit (CZ) gate fidelity at GA (AWS Braket / DCD launch coverage, 2025-07-21).
    # 54-qubit square-lattice (Crystal 54), native 1q = arbitrary X/Y rotation, native 2q = CZ.
    # Supports dynamic circuits (AWS GA blog) -- unlike the Rigetti Braket path, this one CAN run our
    # reset-based reservoir circuit, on standard per-shot/per-task Braket billing (see DEVICE_COSTS).
    "aws:iqm:qpu:emerald":                0.005,
}

def calibration_path(device_id: str) -> Path:
    return CALIBRATION_DIR / f"{device_tag(device_id)}.json"

def save_calibration(device_id: str, **fields) -> Path:
    """Atomically persist measured device params (e.g. per_2q_error, reset_support). D0 calls this."""
    p = calibration_path(device_id); p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"device_id": device_id, "saved": _utcnow(), **fields}
    tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(payload, indent=2)); tmp.replace(p)
    return p

def load_calibration(device_id: str) -> dict:
    p = calibration_path(device_id)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}

def device_2q_error(device_id: str, default: float = DEFAULT_2Q_ERR):
    """(error, source) for the survival-fidelity model. Three honesty tiers, best first:
       measured  -> a D0 run captured the LIVE device value (calibration file),
       published -> the vendor's published median 2q error (PUBLISHED_2Q_ERR, cited in config),
       assumed   -> the last-resort placeholder default."""
    v = load_calibration(device_id).get("per_2q_error")
    if v is not None:
        return (float(v), "measured")
    if device_id in PUBLISHED_2Q_ERR:
        return (float(PUBLISHED_2Q_ERR[device_id]), "published")
    return (float(default), "assumed")

# -----------------------------------------------------------------------------
# RIGETTI DISCOVERY  (Paper-1 scaling capstone: gate-model reservoir on REAL 107q hardware).
# Stage plan (see cloud_runs/rigetti_discovery_*.py): D0 capability + D1 layout/readout
# (free) -> D2 faithfulness baseline on free sims -> D3 paid hardware run -> D4 analysis.
# Anchor: closest prior art is Yasuda et al. arXiv:2310.06706 (gate QRC on superconducting
# hardware; their depth-40 >100q run executed but the forecast collapsed -> the discovery
# measures faithfulness/richness/discrimination vs SIZE, not merely "does it run").
# -----------------------------------------------------------------------------
RIGETTI_DISCOVERY = {
    "device_id":   "aws:rigetti:qpu:cepheus-1-108q",
    "size_ladder": [20, 30, 40, 50],   # reservoir sizes Q (d=2 -> Q physical qubits) to probe
    "shots":       200,                # shots/task for discovery (low: feature precision, not forecast)
    "n_windows":   3,                  # 3 input regimes: high-vol / low-vol / typical (discrimination test)
    "max_qubits":  107,                # device ceiling; any multiplexed packing must fit within this
    "mux_packing": [[20, 30, 50], [40]],  # spatial multiplexing: disjoint sub-reservoirs per task.
                                           # {20,30,50}=100<=107 in ONE task; {40} in a 2nd -> 2 tasks/window.
                                           # (Yasuda: queue dominates total time -> minimise task count.)
    # FRONTIER SWEEP (local, free, transpile-only): map the hardware-viable envelope across the levers
    # that cut circuit depth -- coupling topology, window length L, and Trotter order -- to find the
    # largest reservoir whose projected fidelity clears fid_floor. Run AFTER D0 so the 2q error is real.
    "sweep": {
        "sizes":     [6, 8, 10, 12, 16, 20, 30, 40, 50, 60, 80, 100, 102],   # extended -- Q=30 nn/ring cleared the floor comfortably (7.3%/6.6% vs 1%), true ceiling unmapped; pushed to 102 to find it
        "L":         [5, 11, 22],                   # daily window lengths (22 = locked winner)
        "trotter":   [1, 2],                        # Trotter order
        "coupling":  ["all", "ring", "nn"],         # interaction graph (all-to-all vs sparse)
        "fid_floor": 1e-2,                          # survival threshold for "hardware-viable"
    },
}

# -----------------------------------------------------------------------------
# IQM EMERALD DISCOVERY (added 2026-07-13): candidate alternative to Rigetti Cepheus. Same
# free/no-spend D0+frontier pattern as RIGETTI_DISCOVERY above. Two things make Emerald worth
# probing before committing further real spend to Rigetti:
#   (1) Emerald supports dynamic circuits (AWS GA blog, 2025-07-21) via the STANDARD Braket path,
#       on ordinary per-shot/per-task USD billing (DEVICE_COSTS) -- unlike Rigetti, whose Braket
#       path CANNOT run our reset-based circuit at all (see device_tag comment), forcing the QCS
#       path's per-QPU-MINUTE credit billing, not yet cost-confirmed (see DEVICE_COSTS gap note).
#   (2) Emerald's published 2q error (0.005) is roughly HALF Rigetti's (0.009), which roughly
#       DOUBLES the 2q-gate budget for the same 1% survival floor -- worth checking whether a
#       single connected reservoir survives well past the chip's own 54-qubit ceiling before ever
#       reaching for a modular multi-task packing scheme.
# HARD CAP: max_qubits=54 (real, GA-confirmed). A single task cannot exceed this -- there is no
# "pack 102 qubits in one task" option on this device; reaching 102 total would mean multiple
# sequential single-task submissions on the same chip, not one multiplexed task as on Cepheus.
# -----------------------------------------------------------------------------
IQM_EMERALD_DISCOVERY = {
    "device_id":   "aws:iqm:qpu:emerald",
    "size_ladder": [20, 30, 34, 40, 50, 54],   # up to the real chip ceiling
    "shots":       200,
    "n_windows":   3,
    "max_qubits":  53,   # CORRECTED 2026-07-13: GA spec / device metadata says 54, but a real
                          # submission at Q=54 was rejected -- "used 54 qubits which is more than
                          # device count 53". Live allocator is authoritative; likely one qubit
                          # disabled by calibration since GA. iqm_emerald_submit.py now also checks
                          # the LIVE count at runtime rather than trusting this static value alone.
    "mux_packing": [[53]],   # was [[54]] -- corrected to match the real usable cap above
    "sweep": {
        "sizes":     [6, 8, 10, 12, 16, 20, 30, 34, 40, 50, 54],   # capped at the real chip ceiling
        "L":         [5, 11, 22],
        "trotter":   [1, 2],
        "coupling":  ["all", "ring", "nn"],     # NOTE: transpile is basis-only (no coupling_map routing
                                                 # constraint yet, same caveat as the Rigetti sweep) -- this
                                                 # tests the RESERVOIR's own logical interaction graph, not
                                                 # physical adjacency on Emerald's real square lattice.
        "fid_floor": 1e-2,
    },
}

# -----------------------------------------------------------------------------
# QUBIT SCALING LADDER  (the core scaling result: monthly daily-stream QLIKE vs reservoir size Q,
# on the FREE 30-qubit qBraid statevector sim). Same locked cell (d2, g1.5, tau0.3, L22), scale Q only.
# Anchor point Q6 = 0.1763 (8-seed) / 0.1799 (qir-sv full). Lower QLIKE = better; bars: HAR 0.3209, ESN 0.3080.
# -----------------------------------------------------------------------------
# Per-device hard shot cap (jobs exceeding it are rejected). qir-sv caps at 2000 shots/job, so a
# K>2000 request must be SHARDED into <=cap sub-jobs whose counts are SUMMED (statistically identical
# to one K-shot run for a noiseless statevector sim). This is the chunk-and-aggregate pattern.
DEVICE_SHOT_CAP = {
    "qbraid:qbraid:sim:qir-sv": 2000,
}


def device_shot_cap(device_id: str):
    """Max shots/job for a device, or None if unknown/uncapped. Single source for shot-sharding."""
    return DEVICE_SHOT_CAP.get(device_id)


SCALING_LADDER = {
    "device_id": "qbraid:qbraid:sim:qir-sv",   # FREE, 30q statevector (all rungs <= 30 qubits)
    "sizes":     [5, 10, 15, 20, 25, 30],       # Track C cloud rungs (X1: 5/10/15/20/25/30), all <= 30q
    "d":         2,
    "K":         2000,                          # Lever C: <= qir-sv 2000-shot cap -> ONE job/circuit (no shard)
    "max_inflight": 3,                          # Lever B: jobs kept in flight (= free-tier concurrency)
    "eval_window": 60,                          # reduced TEST months for the cloud demonstration (None = full 816)
    "inj_scale": 0.44,                          # reset-free injection (validation-selected headline)
    "anchor":    {"Q": 6, "qlike": 0.1763},     # known reference point (was measured at K=4000; ~shot-noise diff)
}

# Track C, Exp 1 -- MINIMUM SHOTS: how few shots reproduce the exact QLIKE on the cloud.
# Readout is fit on EXACT train features (the deployed model); only the eval-window TEST months are
# re-built from cloud counts at each K, so the cloud-vs-exact QLIKE gap isolates shot noise at inference.
SHOTS_SWEEP = {
    "device_id": "qbraid:qbraid:sim:qir-sv",
    "d": 4, "Q": 4, "inj_scale": 0.44,
    "K_list":      [256, 512, 1024, 2000],      # qir-sv caps at 2000; IonQ sim can extend beyond if needed
    "eval_window": 40,                          # reduced test months for the cheap probe
}

# Track C, full-cloud-refit -- FIT *AND* SCORE on cloud features over a REDUCED WINDOW that straddles the
# train/test boundary, so the qubit ladder reaches Q=20/25/30 (no exact base, no 2^Q). The window is a
# contiguous block: the most recent `n_train` train months + the earliest `n_test` test months, scored by
# the SAME score_daily_columns readout (colDSB) -> directly comparable to the exact ladder, just fewer
# months (chosen for wall-time; the paper states this explicitly). High Q (>= high_q_threshold) decodes
# features from shot bitstrings (track_c_common.shot_correlators -- no 2^Q).
REFIT_WINDOW = {
    "device_id":        "qbraid:qbraid:sim:qir-sv",  # FREE, noiseless, 30q statevector
    "d":                2,
    "K":                2000,                         # qir-sv 2000-shot cap -> one job/circuit (no shard)
    "max_inflight":     8,                            # concurrency (Hilmax 2026-06-30: faster than the old 3)
    "n_train":          160,                          # train-region months (readout val-selects within)
    "n_test":           60,                           # test months (the reduced TEST set)
    "high_q_threshold": 16,                           # Q >= this -> shot-correlator decode (no 2^Q)
    "budget_h":         12,                           # abort-gate wall budget (Hilmax 2026-06-30)
    "sigma_pass":       3,                            # smoke verdict: |refit-exact| < 3 sigma -> PASS
    "sigma_marginal":   5,                            #                < 5 sigma -> MARGINAL, else REVIEW
    "smoke_q":          [6, 10],                      # STAGE-B smoke rungs (exact feasible -> compare)
    "inj_scale":        0.44,                         # reset-free injection (validation-selected headline)
    "g":                None,                         # None -> use G_DEFAULT
    "tau":              0.30,
    "L":                22,
}
HIGH_Q_THRESHOLD = REFIT_WINDOW["high_q_threshold"]   # track_c_common reads this for the decoder switch

# Gate-angle significant figures in the submitted QASM. qiskit writes angles at full 17-digit float
# precision, which makes large circuits (Q20 ~2.1 MB, Q25 ~3.3 MB) exceed Braket's ~3 MB request-size
# limit (UnprocessableContentException). Rounding to 6 sig figs shrinks the payload ~23% (Q25 -> ~2.55 MB)
# and is PHYSICS-SAFE: 6 sig figs is ~1e-6 rad, far below the 1/sqrt(K) shot-noise floor (~0.022 at K=2000).
QASM_ANGLE_SIGFIGS = 6

# Batched execution size for local batch-capable backends (LocalAerDevice / GPU). qBraid's guidance: on a
# single GPU, do NOT use many concurrent processes (CUDA context thrash / OOM); instead hand a LIST of
# circuits to one aer.run(...) call and let Aer chunk them into CUDA streams. 10-50 is the sweet spot.
BATCH_SIZE = 25

# CLOUD-FIRST policy for Objective 1 (the competition REQUIRES a cloud/qBraid workflow that judges re-run
# unmodified). The qubit ladder 5/10/15/20/25 must be produced on a CLOUD device. Ranked by observed
# reliability + speed + cost (all three sims are free / 0 credits, up to ~30-34 qubits, so they reach Q25):
#   1. aws:aws:sim:sv1          AWS Braket statevector -- clean (rel-err 0.031), fast, reliable, free
#   2. ionq:ionq:sim:simulator  IonQ statevector -- free, reliable for Q5-15 (occasional outages)
#   3. qbraid:qbraid:sim:qir-sv qBraid statevector -- free but congested + 2000-shot cap (shards)
# LocalAerDevice (local:aer:sim:*) is an OFFLINE DEV FALLBACK ONLY -- use it to keep building when every
# cloud backend is down; it is NOT the competition deliverable. Always produce the shipped ladder on cloud.
OBJECTIVE1_DEVICES = [
    "aws:aws:sim:sv1",
    "ionq:ionq:sim:simulator",
    "qbraid:qbraid:sim:qir-sv",
]
OBJECTIVE1_PRIMARY = OBJECTIVE1_DEVICES[0]

# Transient cloud failures (HTTPSConnectionPool / 'Failed to create job' / queue blips) are network, not
# science. Retry with EXPONENTIAL BACKOFF so a brief outage doesn't permanently skip a month (which would
# then trip the coverage gate). Used by track_c_common._one's submission loop.
CLOUD_RETRY = {
    "max_tries":      6,      # was 2 -> a 24h run shouldn't die on a momentary blip
    "backoff_base_s": 2.0,    # sleep = base * 2**(attempt-1), capped
    "backoff_cap_s":  60.0,
    "coverage_retries": 3,    # after a full window pass, re-run to resubmit any still-missing months
    "coverage_wait_s":  30.0, # wait between coverage retries (lets a short outage clear)
    "outage_consec_fail": 5, # N consecutive backend-FAILED results (no intervening success) -> treat as
                              # a SUSTAINED outage, not transient flakiness: stop submitting NEW work
                              # immediately instead of grinding through hours of retries on a dead backend
                              # (this matters doubly on paid QPUs, where every retry attempt may cost real
                              # money even when it ultimately fails). Partials already written are safe;
                              # re-run the SAME command later to resume.
}

# Track C, Exp 3 -- ENCODING AT A FIXED 30-QUBIT BUDGET (cloud-only; d8 is impossible locally).
ENCODING_AT_SCALE = {
    "device_id": "qbraid:qbraid:sim:qir-sv",
    "cells":       [(2, 30), (4, 15), (8, 10)], # (d, Q): each = 30 physical qubits
    "K": 2000, "inj_scale": 0.44, "eval_window": 60,
}

# one row per RUN  (superset: old cloud_runs_log columns + start/end/status/counts/metric)
SUMMARY_COLUMNS = [
    "run_id", "start_time", "end_time", "duration_s", "script",
    "device", "device_id", "provider", "backend", "num_qubits",
    "d", "Q", "g", "tau", "L", "K",
    "n_submitted", "n_returned", "n_failed",
    "metric_name", "metric_value", "vs_li_pct", "vs_har_pct",
    "feature_agreement", "shot_floor", "verdict", "status",
    "proj_usd", "actual_usd", "marginal_per_shot", "full_inspect_usd", "full_campaign_usd",
    "notes",
]

# one row per JOB EVENT  (the granular, append-only, resumable ledger)
JOB_LOG_COLUMNS = [
    "timestamp", "run_id", "script", "device", "device_id",
    "item", "job_id", "event", "attempt", "wall_s", "shots", "error",
]

_LOG_LOCK = threading.Lock()            # the cloud submit loop is multi-threaded

def job_log_csv(script_file) -> Path:
    """logs/log_<scriptstem>.csv for a given script (e.g. qrc_ionqsim_bestprep_05_daily)."""
    return LOGS_DIR / f"log_{Path(script_file).stem}.csv"

def new_run_id() -> str:
    """A unique run id = UTC start timestamp + a short random suffix, e.g. 20260626T085044_a3f1Z
    (the suffix guarantees uniqueness even if two runs start in the same second)."""
    import uuid
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:4] + "Z"

def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def _write_with_retry(do_write, tries: int = 12, base_s: float = 0.05):
    """Windows locks a file while another PROCESS holds it -> PermissionError/OSError. Retry the write a
    few times with backoff so parallel runs (two ladders at once) append safely instead of crashing."""
    import time as _t
    for attempt in range(tries):
        try:
            return do_write()
        except (PermissionError, OSError):
            if attempt == tries - 1:
                raise
            _t.sleep(base_s * (attempt + 1))

def _append_row(path: Path, columns, row: dict) -> None:
    """Thread- AND process-safe, header-aware CSV append. Creates the dir + header on first write;
    retries on a cross-process file lock (Windows) instead of crashing a parallel run."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    def _do():
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow({c: row.get(c, "") for c in columns})
    with _LOG_LOCK:
        _write_with_retry(_do)

# -----------------------------------------------------------------------------
# QUBIT-SCALING REGISTRY  (File 1)  --  the single authoritative QLIKE-vs-Q table.
# One row per completed rung. The runner calls log_ladder_row(); the paper cites this file.
# Append-only, skip-if-duplicate on (device, d, Q, K) unless force=True. Bars come from DEFAULT_WALL
# so vs-HAR / vs-ESN are never hand-typed.
# -----------------------------------------------------------------------------
LADDER_CSV = LOGS_DIR / "scaling_ladder.csv"
LADDER_COLUMNS = ["timestamp", "device", "d", "Q", "qubits", "K", "inflight", "n_months",
                  "qlike", "vs_HAR_pct", "vs_ESN_pct", "wall_s", "status", "tag"]


def qubits_for(d: int, Q: int) -> int:
    """Total physical qubits for Q qudits of dimension d:  Q * ceil(log2(d))."""
    import math
    return int(Q) * int(math.ceil(math.log2(int(d))))


def read_ladder() -> list[dict]:
    """Return the registry rows (list of dicts), newest-last. Empty if the file does not exist."""
    if not LADDER_CSV.exists():
        return []
    with open(LADDER_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def log_ladder_row(device_id, d, Q, K, n_months, qlike, wall_s, status="ran", tag="",
                   inflight="", force=False) -> dict:
    """Append ONE rung to logs/scaling_ladder.csv (the QLIKE-vs-Q registry) and return the row.
    Computes qubits + vs-HAR/vs-ESN from DEFAULT_WALL. Skips a duplicate (same device+d+Q+K with a
    real qlike) unless force=True, so a re-run does not double-write. status='ran'|'partial'|'failed'."""
    har = DEFAULT_WALL["HAR-RV"][0]
    esn = DEFAULT_WALL["ESN"][0]
    dev = device_tag(device_id)
    ql = (None if qlike in (None, "") else float(qlike))
    if not force:
        for r in read_ladder():
            same = (r.get("device") == dev and str(r.get("d")) == str(d)
                    and str(r.get("Q")) == str(Q) and str(r.get("K")) == str(K))
            if same and r.get("qlike") not in (None, "", "None"):
                return r          # already recorded; do not double-write
    row = {
        "timestamp": _utcnow(), "device": dev, "d": int(d), "Q": int(Q),
        "qubits": qubits_for(d, Q), "K": int(K), "inflight": inflight, "n_months": n_months,
        "qlike": ("" if ql is None else round(ql, 4)),
        "vs_HAR_pct": ("" if ql is None else round((ql - har) / har * 100, 1)),
        "vs_ESN_pct": ("" if ql is None else round((ql - esn) / esn * 100, 1)),
        "wall_s": ("" if wall_s in (None, "") else round(float(wall_s), 1)),
        "status": status, "tag": tag,
    }
    _append_row(LADDER_CSV, LADDER_COLUMNS, row)
    return row


# Probe-timing table (written by the --probe runner). Keeps ALL probe measurements (not deduped) so
# both-sims comparisons + repeat measurements are preserved for a data-driven device choice.
PROBE_CSV = LOGS_DIR / "ladder_probe.csv"
PROBE_COLUMNS = ["timestamp", "device", "d", "Q", "qubits", "n_probe", "K", "inflight",
                 "s_per_forecast", "proj_full_min", "proj_full_h"]


def read_probe() -> list[dict]:
    if not PROBE_CSV.exists():
        return []
    with open(PROBE_CSV, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def log_probe_row(device_id, d, Q, n_probe, K, inflight, s_per_forecast, proj_full_min) -> dict:
    """Append ONE timing measurement to logs/ladder_probe.csv and return the row. Never deduped."""
    row = {
        "timestamp": _utcnow(), "device": device_tag(device_id), "d": int(d), "Q": int(Q),
        "qubits": qubits_for(d, Q), "n_probe": int(n_probe), "K": int(K), "inflight": inflight,
        "s_per_forecast": round(float(s_per_forecast), 2),
        "proj_full_min": round(float(proj_full_min), 1),
        "proj_full_h": round(float(proj_full_min) / 60.0, 2),
    }
    _append_row(PROBE_CSV, PROBE_COLUMNS, row)
    return row


# Code inventory (mandate): one row per .py file, filename = unique key. Scripts call
# update_code_inventory(filename, version, comment) on completion so config/code_inventory.csv always
# shows the latest version of every file. UPSERT semantics: existing filename -> update version+time+
# comment; else append.
CODE_INVENTORY_CSV = Path(__file__).resolve().parent / "code_inventory.csv"   # lives beside this config
CODE_INVENTORY_COLUMNS = ["filename", "version", "datetime", "comments"]


def read_code_inventory() -> list[dict]:
    p = Path(CODE_INVENTORY_CSV)
    if not p.exists():
        return []
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def update_code_inventory(filename: str, version: str, comments: str = "") -> str:
    """UPSERT a file's record into config/code_inventory.csv (filename = unique key).
    SMART: if the filename already exists at the SAME version, do nothing (no datetime churn).
    If the version differs, update version+datetime+comments. If new, append. Returns the action
    taken: 'unchanged' | 'updated' | 'added'. Safe to call at the end of every script's run."""
    p = Path(CODE_INVENTORY_CSV); p.parent.mkdir(parents=True, exist_ok=True)
    rows = read_code_inventory()
    action = "added"
    for r in rows:
        if r.get("filename") == filename:
            if str(r.get("version")) == str(version):
                return "unchanged"                      # same version -> leave the record alone
            r["version"], r["datetime"], r["comments"] = version, _utcnow(), comments
            action = "updated"
            break
    else:
        rows.append({"filename": filename, "version": version, "datetime": _utcnow(),
                     "comments": comments})
    def _do():
        tmp = p.with_suffix(f".{_os.getpid()}.tmp")           # unique tmp per process, then atomic replace
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=CODE_INVENTORY_COLUMNS, extrasaction="ignore")
            w.writeheader()
            for r in sorted(rows, key=lambda x: x.get("filename", "")):
                w.writerow(r)
        _os.replace(tmp, p)
    with _LOG_LOCK:
        _write_with_retry(_do)
    return action


def register(script_file, version, comments: str = "") -> str:
    """Standard one-liner for the END of every .py: CB.register(__file__, __version__, "what changed").
    Extracts the filename and UPSERTs the code-inventory record (skip-if-same-version)."""
    return update_code_inventory(Path(script_file).name, str(version), comments)


def log_job(script_file, run_id, device_id, item, event, *,
            job_id="", attempt=1, wall_s="", shots="", error="") -> None:
    """Append one job-event row to logs/log_<script>.csv. Call at submit AND at each outcome.
    event in {submitted, returned, failed, timeout, retry}."""
    _append_row(job_log_csv(script_file), JOB_LOG_COLUMNS, {
        "timestamp": _utcnow(), "run_id": run_id, "script": Path(script_file).stem,
        "device": device_tag(device_id), "device_id": device_id or "local",
        "item": item, "job_id": job_id, "event": event, "attempt": attempt,
        "wall_s": wall_s, "shots": shots, "error": str(error)[:300],
    })

def log_run_summary(**fields) -> None:
    """Append one run-summary row to logs/logs_summary.csv. `device` auto-derives from device_id."""
    if "device" not in fields and fields.get("device_id"):
        fields["device"] = device_tag(fields["device_id"])
    _append_row(LOGS_SUMMARY_CSV, SUMMARY_COLUMNS, fields)

def jobs_done(script_file, run_id=None) -> set:
    """Items already marked `returned` in the ledger -- skip-if-returned RESUME source.
    Pass run_id to scope to one run, or None to treat any prior success as done."""
    path = job_log_csv(script_file)
    if not path.exists():
        return set()
    done = set()
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("event") == "returned" and (run_id is None or r.get("run_id") == run_id):
                done.add(r.get("item"))
    return done

def migrate_cloud_runs_log(old_csv, summary_csv=None) -> int:
    """Fold an old cloud_runs_log.csv into logs_summary.csv under the new schema. Salvages
    ColDSB / vs-Li / vs-HAR out of the free-text notes so historical runs stay chartable.
    New-only fields (end_time, counts, ...) are left empty for legacy rows."""
    import re
    old_csv = Path(old_csv); summary_csv = Path(summary_csv or LOGS_SUMMARY_CSV)
    if not old_csv.exists():
        return 0
    n = 0
    with open(old_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            notes = r.get("notes", "") or ""
            mv = re.search(r"ColDSB=([0-9.]+)", notes)
            li = re.search(r"Li[0-9.]+\s*([+-][0-9.]+)%", notes)
            har = re.search(r"HAR[0-9.]+\s*([+-][0-9.]+)%", notes)
            _append_row(summary_csv, SUMMARY_COLUMNS, {
                "run_id": f"legacy-{r.get('date','')}-{device_tag(r.get('device_id',''))}",
                "start_time": r.get("date", ""), "script": "",
                "device": device_tag(r.get("device_id", "")), "device_id": r.get("device_id", ""),
                "provider": r.get("provider", ""), "backend": r.get("backend", ""),
                "num_qubits": r.get("num_qubits", ""), "d": r.get("d", ""), "Q": r.get("Q", ""),
                "g": r.get("g", ""), "tau": r.get("tau", ""), "n_submitted": r.get("n_forecasts", ""),
                "metric_name": "ColDSB" if mv else "", "metric_value": mv.group(1) if mv else "",
                "vs_li_pct": li.group(1) if li else "", "vs_har_pct": har.group(1) if har else "",
                "feature_agreement": r.get("feature_agreement", ""), "shot_floor": r.get("shot_floor", ""),
                "verdict": r.get("verdict", ""), "status": r.get("status", ""),
                "proj_usd": r.get("proj_usd", ""), "actual_usd": r.get("actual_usd", ""),
                "marginal_per_shot": r.get("marginal_per_shot", ""),
                "full_inspect_usd": r.get("full_inspect_usd", ""),
                "full_campaign_usd": r.get("full_campaign_usd", ""), "notes": notes,
            })
            n += 1
    return n


# -- checkpoints: persist each finished item so a long run resumes (only failures re-run) ----
import os as _os

def checkpoint_dir(tag: str) -> Path:
    """logs/checkpoints/<tag>/ -- one folder per (device, config, mode) so re-runs of the SAME
    job resume, while a different config starts clean."""
    return CHECKPOINTS_DIR / tag

def save_checkpoint(tag: str, item, obj) -> None:
    """Atomically write one finished item as JSON (tmp -> os.replace, so 'file exists' == 'complete').
    Thread-safe-by-design: each item is its own file, no shared handle."""
    d = checkpoint_dir(tag); d.mkdir(parents=True, exist_ok=True)
    final = d / f"{item}.json"
    tmp = d / f".{item}.json.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    _os.replace(tmp, final)

def load_checkpoints(tag: str) -> dict:
    """Load every saved item for a tag -> {item_str: obj}. Empty dict if none."""
    d = checkpoint_dir(tag)
    out = {}
    if not d.exists():
        return out
    for fp in d.glob("*.json"):
        try:
            out[fp.stem] = json.load(open(fp, encoding="utf-8"))
        except Exception:                                       # noqa: BLE001
            pass                                                # skip a half-written/corrupt file
    return out


def ensure_dirs() -> None:
    for d in (DATA_DIR, RAW_DIR, PROCESSED_DIR, FIGURES_DIR, LOGS_DIR, CHECKPOINTS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def data_catalog(verify: bool = True) -> int:
    """Print the DATA_CATALOG and cross-check each entry against the file on disk (actual keys + span)."""
    print(f"DATA CATALOG   (processed dir: {PROCESSED_DIR})")
    print("=" * 92)
    for fn, info in DATA_CATALOG.items():
        path = PROCESSED_DIR / fn
        on_disk = path.exists()
        flag = "FOUND" if on_disk else ("TO BUILD" if info.get("status") == "to_build" else "MISSING")
        print(f"\n  {fn}")
        print(f"    status: {info.get('status','?'):9s} on-disk: {flag}")
        print(f"    freq  : {info.get('freq','?')}")
        print(f"    desc  : {info.get('desc','')}")
        if info.get("used_by"):
            print(f"    usedby: {info['used_by']}")
        if verify and on_disk:
            try:
                import numpy as np
                z = np.load(path, allow_pickle=True)
                ks = list(z.keys())
                print(f"    DISK  : {len(ks)} keys -> {', '.join(ks)}")
                if "dates" in ks:
                    d = z["dates"]; print(f"    SPAN  : {d[0]} .. {d[-1]}  (n={len(d)})")
                elif ks:
                    print(f"    SHAPE : {ks[0]} -> {getattr(z[ks[0]], 'shape', None)}")
            except Exception as e:                                # noqa: BLE001
                print(f"    [could not read: {e}]")
    print("\n" + "=" * 92)
    print("  Paste this output to lock any 'inferred' entry -> 'confirmed' (and to size the S3 builder).")
    return 0


# Keep config's OWN code_inventory record current on EVERY import (not only when run directly),
# so the single-source inventory never goes stale (upsert is skip-if-same-version, so this is cheap).
try:
    update_code_inventory(Path(__file__).name, __version__,
                          "single source of truth: results_registry, scaling_ladder, logs_summary + job "
                          "ledger, code_inventory, device costs, REFIT_WINDOW / SCALING_LADDER / wall")
except Exception:
    pass


if __name__ == "__main__":
    register(__file__, __version__, "single source of truth: registry, probe logger, code-inventory "
             "procedure (register/update_code_inventory, skip-if-same-version), bars")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "audit"
    if cmd == "audit":
        sys.exit(audit())
    elif cmd == "check_paper":
        sys.exit(check_paper(PAPER_CLAIMS))
    elif cmd == "data":
        sys.exit(data_catalog())
    else:
        print(f"usage: python {Path(__file__).name} [audit|check_paper|data]"); sys.exit(2)
