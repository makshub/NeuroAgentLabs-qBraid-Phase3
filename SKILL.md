---
name: neuroagent-qrc-skill
description: Unified, agent-executable skill for the NeuroAgent Labs modular quantum reservoir volatility forecaster. Three capabilities in one package, ordered by cost. (A) Verify every headline result of the competition paper in one command with machine-checkable PASS/FAIL exit codes, from the bundle's own shipped evidence and with zero hardware spend. (B) Run a one-minute end-to-end demonstration of the reservoir forecasting capability, optionally validating features on the free qBraid QIR device. (C) Reproduce the cloud qubit-count scaling ladder on the free simulator. Use when asked to verify, reproduce, demonstrate, or extend the paper's results.
version: "2.0.0"
metadata:
  owner: "NeuroAgent Labs"
  reviewed_at: "2026-07-18"
  paper: "A Modular Quantum Reservoir for Volatility Forecasting v1_33.docx (competition paper); NeuroAgent_QRC_Finance_v1_28.docx (master manuscript)"
  companion_docs: "README_REPRODUCTION.md (full pipeline, expected values per command)"
compatibility:
  requires_network: "only for Part B --device-check and Part C (free qir-sv simulator); Part A is fully offline"
  requires_credentials: "qBraid account, free tier sufficient; no paid credits needed for anything in this skill"
  python: ">=3.10"
---

# NeuroAgent QRC: Verify, Demonstrate, Reproduce (Unified Skill)

**Purpose.** One package a judge or agent runs without modification. Part A verifies the
paper's headline claims from shipped evidence (seconds to minutes, no spend). Part B
demonstrates the reservoir mechanism end to end (under a minute). Part C reproduces the
cloud scaling ladder on the free simulator (hours). Every result any part touches is
written by the scripts to the single source of truth (`config/config_baseline_db.py`
registries), never hand-typed; this skill is read-only on the science.

**Headline claims this skill verifies (Part A):**

| Claim | Value | Evidence source (shipped in bundle) |
|---|---|---|
| Local exact engine, d=4 Q=4, 8-seed | QLIKE 0.1719 [0.1701, 0.1738] | `logs/d_ladder_run.jsonl` |
| Local exact engine, d=2 Q=6 / Q=8, 8-seed | 0.1753 / 0.1774 | `logs/d_ladder_run.jsonl` |
| Modular reservoir Q20/Q25/Q30, 2-seed means | 0.1343 / 0.1340 / 0.1345 | `logs/scaling_ladder.csv` |
| Real-hardware pilot, n=80 weeks, nested CV | 0.4138 vs HAR 0.5852 (-29.3%) | re-scored from included shot `.npz` files |

Classical bars for context (monthly): HAR-RV 0.3209 (benchmark), ESN 0.3080 (baseline).

---

## 0. Environment (pinned)

```
conda create -n qnn_env python=3.11
conda activate qnn_env
pip install -r requirements_lock.txt
```

`requirements_lock.txt` is the frozen, exact-version environment shipped with the bundle.
To regenerate it from the development machine (one line, Windows PowerShell):

```
pip freeze | Select-String -Pattern "numpy|scipy|pandas|matplotlib|scikit|arch|torch|qiskit|qbraid" > requirements_lock.txt
```

Minimum constraints if installing loose instead of pinned: `qbraid>=0.11`, `qiskit`,
`qiskit-aer`, `numpy`, `scipy`, `matplotlib`. All commands below run from the repo root.

---

## Part A: Headline Verification (seconds to minutes, zero spend, fully offline)

One command, machine-checkable:

```
python skill/verify_headlines.py
```

Prints one PASS/FAIL/SKIP line per claim and exits **0 only if nothing failed** (agents
should check the exit code, not parse prose). Options:

```
python skill/verify_headlines.py --check trackd            # only the local exact engine cells
python skill/verify_headlines.py --check modular,emerald   # any comma subset
python skill/verify_headlines.py --strict                  # missing evidence counts as failure
python skill/verify_headlines.py --tolerance 0.001         # widen the default 0.0005 QLIKE tolerance
```

What each check does, and why it is trustworthy:

- **trackd**: reads the shipped run ledger `logs/d_ladder_run.jsonl` and compares the
  latest 8-seed record per cell against the paper's values. This ledger contains TWO
  independent full 8-seed runs of d=2 Q=8 producing identical results (0.1774,
  CI [0.1759, 0.1788]), a reproducibility check that already passed once for free.
- **modular**: recomputes the 2-seed mean per width from the authoritative
  `logs/scaling_ladder.csv` rows (tags starting `modular_blocks=...`, including the
  checkpoint-reconstructed rows whose provenance is in
  `logs/reconstructed_modular_runs.jsonl`).
- **emerald**: re-runs `cloud_runs/iqm_emerald_pilot_nested_cv.py` against the raw
  hardware shot `.npz` files included in the bundle. The nested cross validation is
  deterministic given the shots, so this re-derives the paper's most consequential
  number (0.4138 at n=80, entire 95% bootstrap CI [0.2866, 0.5563] below both bars)
  with **zero new hardware spend**.

Golden output (expected console shape on an intact bundle):

```
HEADLINE VERIFICATION  (PASS/FAIL/SKIP; exit 0 only if nothing FAILED)
  trackd d=2 Q=6              [PASS]  got 0.1753, expected 0.1753 (tol 0.0005)
  trackd d=2 Q=8              [PASS]  got 0.1774, expected 0.1774 (tol 0.0005)
  trackd d=4 Q=4              [PASS]  got 0.1719, expected 0.1719 (tol 0.0005)
  modular Q=20 (2-seed mean)  [PASS]  2 row(s), mean 0.1343, expected 0.1343 (tol 0.0005)
  modular Q=25 (2-seed mean)  [PASS]  2 row(s), mean 0.1340, expected 0.1340 (tol 0.0005)
  modular Q=30 (2-seed mean)  [PASS]  2 row(s), mean 0.1345, expected 0.1345 (tol 0.0005)
  emerald n=80 nested CV      [PASS]  got 0.4138, expected 0.4138 (tol 0.0005); ...
  7 PASS, 0 FAIL, 0 SKIP  ->  VERIFIED
```

Optional live recompute (not required for verification): any Track D cell can be re-run
from scratch, deterministically, with the full pipeline command documented in
`README_REPRODUCTION.md` Section 3 (roughly 7 to 8 hours per 8-seed Q=8 rung on 8 workers;
calibrate with a single-seed run first).

---

## Part B: One-Minute Demonstration (the reservoir mechanism end to end)

```
python skill/qrc_skill.py                 # simulator forecast + baseline (QLIKE)
python skill/qrc_skill.py --device-check  # also validate one window on qbraid:qbraid:sim:qir-sv (free)
```

Builds a transverse-field Ising reset-and-write reservoir (N=9 default: 3 input plus 6
memory qubits, g=1.4), angle-encodes three channels (log realized volatility, returns,
downside semivariance, train-only scaling), reads out linear `<Zi>`/`<ZiZj>` correlator
features, trains a ridge readout on TRAIN months only, and forecasts next-month log
realized volatility against a persistence baseline. Writes `qrc_skill_xai.txt`, a
plain-language explanation with the actual numbers.

Golden output (recorded reference run, 2026-06-12):

```
qBraid Skill: Quantum Reservoir Volatility Forecaster
  N=9 (3 inputs + 6 memory), g=1.4, reset-and-write Ising QRC
  test QLIKE   QRC=0.3583   persistence=0.3732   (QRC better)
  qBraid device check: device-vs-sim feature corr at month 609: 0.978
```

Machine check: the run passes if the printed QRC QLIKE is below the printed persistence
QLIKE, and (with `--device-check`) the device-vs-simulator feature correlation exceeds
0.95. The 0.978 correlation above is a real, recorded sim-to-device agreement result.

**Demo input data provenance** (both files ship in the bundle; to rebuild from public
sources, the commands are):

```
python experiments/prep_data.py --daily-csv <public OHLCV csv> --write --v3
python experiments/prep_data.py --demo-npz
```

The first builds `data/processed/sp500_clean_v3.npz` (the full pipeline's input, from
public Yahoo Finance / Oxford-Man realized volatility data); the second derives the
demo's `data/sp500_logRV.npz` and `data/processed/sp500_exog.npz` from it. If the
`--demo-npz` flag is not present in your bundle's `prep_data.py` version, the two demo
files are included pre-built and no rebuild is needed.

**Noise engines**: `reservoir/noise_engine.py` (depolarizing plus amplitude damping) ships
with the bundle and backs the manuscript's noise studies. A `--noise-demo` flag on the
demo driver is a planned next increment of this skill, not yet implemented; until then,
noise results are reproduced via the full pipeline (README Section 5 and the manuscript's
noise sections).

---

## Part C: Cloud Scaling Ladder (hours, free simulator, no credits)

Reproduces the cloud qubit-count scaling study on the free `qbraid:qbraid:sim:qir-sv`
statevector simulator (30-qubit cap, 2000-shot cap, async). Resume-safe and idempotent:
an already-recorded (device, d, Q, K) rung is skipped on re-run.

```
python cloud_scaling/f_qlike_vs_shots.py --exact-only                      # step 0: offline structure check, no cloud
python cloud_scaling/f_qlike_vs_shots.py --K 256,512,1024,2000 --eval-window 40   # step 1: minimum-shot curve
python cloud_scaling/f_qir_ladder.py --q 5,10                              # step 2a: ladder, first stage
python cloud_scaling/f_qir_ladder.py --q 15,20                             # step 2b: ladder, second stage
python cloud_scaling/f_ladder_report.py                                    # step 3: combined table + figure
```

Outputs: `logs/scaling_ladder.csv` (authoritative QLIKE-vs-Q rows),
`logs/f_qlike_vs_shots.jsonl` (shots curve plus suggested K_min),
`logs/track_c_ladder_summary.txt` and `logs/track_c_ladder.png`, plus per-script
`_xai.txt` companions. Each rung prints `cloud colDSB (QLIKE) = ...  vs HAR ...%  vs
ESN ...%`; the percentages are recomputable from `config_baseline_db.DEFAULT_WALL`
(HAR-RV 0.3209, ESN 0.3080). Machine check: after step 3, re-running
`python skill/verify_headlines.py --check modular` confirms the modular rows still match.

Q25/Q30 and the 30-qubit encoding cells require the full-cloud refit path
(`cloud_scaling/f_modular_ladder.py`, README Section 4); the ladder script flags them
`needs_full_cloud` rather than printing an unverified number. The cloud features are
decoded under an auto-detected 4-way measurement bit-order; the script prints which
convention it used. The reset-free injection scale 0.44 is validation-selected, not
test-tuned (manuscript Section 13.2).

---

## Runtime, cost, and fallback summary

| Step | Wall time | Cost | If blocked |
|---|---|---|---|
| Part A (all checks) | seconds; emerald re-score up to a few minutes | $0, offline | `--check` subsets still run; `--strict` distinguishes missing evidence from mismatches |
| Part B demo | under 1 minute; `--device-check` adds one async free job | $0 | run without `--device-check`; the recorded 0.978 correlation stands as the reference |
| Part C ladder | minutes (step 0-1) to hours (step 2) | $0, free simulator | stages are resume-safe; re-run the same command after any outage, finished rungs skip |
| Full pipeline recompute | see README_REPRODUCTION.md per-section estimates | $0 to quoted USD | every real-hardware claim remains verifiable offline via Part A |

Wall times assume an 8-logical-core machine; calibrate with one cheap run before a long
one (project convention: wall-time underestimates of 3x have happened repeatedly).

---

## Deployment and housekeeping (bundle maintainer checklist)

1. This file lives at `skill/SKILL.md` and supersedes the two previous per-track skills
   (`skill/track_c/SKILL.md` v1.1.0 and `skill/qrc_skill/SKILL.md` v1.1.0); keep those
   folders for provenance or remove them, but this file is the submission-facing skill.
2. `skill/verify_headlines.py` (v1.1.1) must ship alongside it; it self-registers in
   `config/code_inventory.csv` via `CB.register()` on first run.
3. The bundle must include the evidence Part A reads: `logs/d_ladder_run.jsonl`,
   `logs/scaling_ladder.csv`, `logs/reconstructed_modular_runs.jsonl`, the Emerald shot
   `.npz` files, and `cloud_runs/iqm_emerald_pilot_nested_cv.py`.
4. Cross-references: full pipeline commands and expected values per command are in
   `README_REPRODUCTION.md`; this skill intentionally does not duplicate them.
5. Before submission, confirm this folder against qBraid's current Skill packaging
   specification (open action; the YAML frontmatter follows the agentskills.io SKILL.md
   open standard, but qBraid's own spec has not been re-confirmed).

## CHANGELOG

- 2.0.0 (2026-07-18): MAJOR consolidation into one integrated skill. Adds Part A
  (headline verification with machine-checkable exit codes, zero-spend Emerald
  re-scoring, new entry point `skill/verify_headlines.py` v1.1.1); adds golden expected
  outputs and machine pass/fail criteria to the demo and ladder parts; adds the pinned
  environment (`requirements_lock.txt`) with its regeneration command; adds demo data
  provenance build commands; adds the runtime/cost/fallback table; adds the deployment
  checklist and cross-links to README_REPRODUCTION.md; documents the noise engines and
  marks `--noise-demo` as planned, not implemented. Supersedes SKILL_track_c.md 1.1.0
  and SKILL_qrc_skill.md 1.1.0 without changing any underlying science or driver.
- 1.1.0 (2026-07-14): per-track skills gained YAML frontmatter (agentskills.io standard).
- 1.0.0: initial per-track skill packages.
