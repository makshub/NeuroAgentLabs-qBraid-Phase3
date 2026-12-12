# NeuroAgent QRC - Reproduction Bundle README

**Project:** Modular Quantum Reservoir for S&P 500 Realized-Volatility Forecasting
**Team:** Neuro Agent Labs (Milan Maksimovic, Hilda Youkhanna)
**Competition:** qBraid × MITRE × JonesTrading Global Industry Challenge 2026 - Phase 3, Track A
**Companion papers:** `NeuroAgent_QRC_Finance_v1_28.docx` (master manuscript), `A Modular Quantum Reservoir for Volatility Forecasting v1_33.docx` (competition paper)

This README gives a third-party reviewer everything needed to verify every headline
number in both papers: environment setup, the exact one-line command for each locked
result, the file each command writes, and the value the reviewer should see there.
Metric throughout: QLIKE on realized variance (colDSB), lower is better.
Bars: HAR-RV 0.3209 (benchmark), ESN 0.3080 (best classical baseline), both on the
identical 206-month test split.

---

## 1. Environment

```
conda create -n qnn_env python=3.11
conda activate qnn_env
pip install numpy scipy pandas matplotlib scikit-learn arch torch qiskit qiskit-aer "qbraid>=0.11"
```

- All classical-simulation results run on the qBraid free tier or fully locally.
- Real-hardware steps (Section 6 below) additionally require Braket-routed credits;
  per-task costs are quoted inline and in Table 6 of the competition paper.
- Repository root is assumed as working directory for every command
  (`C:/Users/milan/code/neuroagent_qrc` in the original runs; any clone location works).
- Data file: `data/processed/sp500_clean_v3.npz` (T = 816 months, daily stream,
  built by the data pipeline in step 2). All scripts read paths and parameters from
  `config_baseline_db.py` - the single source of truth. No script hardcodes results.

**Verification files (where every locked number lives):**

| File | Contents |
|---|---|
| `logs/scaling_ladder.csv` | one row per (device, d, Q, K) rung: QLIKE, split, provenance tag |
| `logs/d_ladder_run.jsonl` | one JSON record per Track D run incl. per-seed values and 95% CI |
| `logs/reconstructed_modular_runs.jsonl` | full provenance for checkpoint-reconstructed modular rows |
| `logs/logs_summary.csv` | one row per script execution (audit trail) |
| `results_registry.json` | verified headline results with split + provenance |
| `config/code_inventory.csv` | version index of every `.py` in the project |

Every pipeline script also writes a plain-language `*_xai.txt` companion next to
itself explaining inputs, method, outputs, and the actual numbers of that run.

---

## 2. Classical wall (baselines + benchmark)

```
python experiments/02_har_baseline.py
python experiments/baselines.py
```

Expected (registry + console): train-mean 0.9034, GARCH(1,1) 0.6323, persistence
0.3750, LSTM-fixed 0.3694, **HAR-RV 0.3209**, **ESN 0.3080** - the two bars used by
every quantum result. Any quantum run below prints its own number against both bars
live, so a broken environment is visible immediately.

---

## 3. Track D - local exact-engine qudit ladder  *(previously undocumented - now closed)*

Local, exact, batched QuditReservoir engine. No cloud, no queue, no spend.
One rung at a time (per the project's one-heavy-job rule); each 8-seed Q=8 rung is
roughly 7–8 h wall on 8 workers - calibrate with a single-seed run first if unsure.

**8-seed confirmed rungs (the locked Table 2 / Figure 2 values):**

```
python experiments/d_ladder_run.py --d 2 --q 6 --seeds 8 --workers 8
python experiments/d_ladder_run.py --d 2 --q 8 --seeds 8 --workers 8
python experiments/d_ladder_run.py --d 4 --q 4 --seeds 8 --workers 8
```

Expected (in `logs/d_ladder_run.jsonl`, and `logs/scaling_ladder.csv` tag suffix `_n8`):

| Config | QLIKE (8-seed mean) | 95% CI | vs HAR |
|---|---|---|---|
| d=2, Q=6 | 0.1753 | [0.1740, 0.1766] | −45.4% |
| d=2, Q=8 | 0.1774 | [0.1759, 0.1788] | −44.7% |
| d=4, Q=4 | **0.1719** | [0.1701, 0.1738] | −46.4% |

**Single-seed rungs (remaining Table 2 cells):**

```
python experiments/d_ladder_run.py --d 2 --q 3 --workers 8
python experiments/d_ladder_run.py --d 3 --q 3 --workers 8
python experiments/d_ladder_run.py --d 4 --q 3 --workers 8
```

Expected: 0.2008 / 0.1780 / 0.2014 respectively.

Notes a reviewer should know:
- `--q` accepts a comma list (`--q 6,8,10,12`) and builds the registry row by row.
- `--seeds 8` uses the fixed contiguous block 42–49 and reports mean ± 95% CI
  (Student's t). `--seed` changes the anchor only for diagnostic runs.
- The script is deterministic per seed: two independent full 8-seed runs of d=2 Q=8
  reproduced 0.1774 [0.1759, 0.1788] identically (both records are in the jsonl).
- **This script has no mid-run checkpointing.** A rung writes its outputs only after
  all seeds finish; if interrupted, re-run the same command from scratch.
- `--force` overwrites an existing registry row for the same (device, d, Q, K) cell.
  This matters once: the registry deduplicates on that key, so re-running a cell that
  already has an older single-seed row silently skips the CSV write. If
  `scaling_ladder.csv` shows a stale value while `d_ladder_run.jsonl` shows the
  correct 8-seed one, either re-run with `--force` or apply the audited one-shot fix
  (no recomputation, <1 s):

```
python experiments/fix_d2Q8_registry.py
```

---

## 4. Modular reservoir ladder  *(previously undocumented - now closed)*

Independent 5-qubit blocks, concatenated features, shared readout - the Table 3 /
Figure 3 result and the architecture executed on real hardware in Section 6.
Runs on the AWS SV1 state-vector simulator through qBraid (default
`--device aws:aws:sim:sv1`); uses platform credits, not USD.

**The three locked widths, seed 42 then seed 43:**

```
python cloud_scaling/f_modular_ladder.py --total-q 20 --seed 42
python cloud_scaling/f_modular_ladder.py --total-q 25 --seed 42
python cloud_scaling/f_modular_ladder.py --total-q 30 --seed 42
python cloud_scaling/f_modular_ladder.py --total-q 20 --seed 43
python cloud_scaling/f_modular_ladder.py --total-q 25 --seed 43
python cloud_scaling/f_modular_ladder.py --total-q 30 --seed 43
```

Expected (220-month refit window, K=2000, `logs/scaling_ladder.csv`):

| Total Q | Blocks | Seed 42 | Seed 43 | 2-seed mean | vs HAR |
|---|---|---|---|---|---|
| 20 | 4×5 | 0.1351 | 0.1335 | 0.1343 | −58.1% |
| 25 | 5×5 | 0.1337 | 0.1343 | **0.1340** | −58.2% |
| 30 | 6×5 | 0.1350 | 0.1340 | 0.1345 | −58.1% |

Notes:
- `--auto` decomposition prefers all-5-qubit blocks (feature count is convex in
  block size); `--blocks "10,10,5"` overrides with an explicit mix.
- The script checkpoints per month under `logs/refit_partials/` and resumes
  automatically; it pins one canonical bit order across resumes and re-runs any
  partial that disagrees (v1.1.8 fix).
- An anchor cross-check against the exact local readout at Q=6 (`--anchor-q 6`)
  runs first; a gap ≤ 1% gates the ladder.
- **Reconstruction without recompute:** if a run's console output is lost but its
  per-month checkpoints exist, the audited reconstruction script rebuilds the final
  score from `logs/refit_partials/` alone, writes the row with a
  `RECONSTRUCTED_from_checkpoints` tag, and logs full provenance to
  `logs/reconstructed_modular_runs.jsonl`:

```
python cloud_scaling/reconstruct_q30_modular.py
```

  (This is how the Q25/Q30 seed-43 rows above were recovered and verified after a
  machine restart; the tag makes their origin auditable rather than hidden.)

---

## 5. Weekly track (hardware-realizable configuration)

```
python experiments/weekly_baselines_v4.py
python experiments/weekly_qrc_daily_v4.py --seeds 8 --workers 8
```

If interrupted, the weekly run resumes finished seeds from its jsonl ledger:
append `--resume`. Expected: weekly bars HAR 0.4540 / ESN 0.4553; QRC
**0.3053 ± 0.0012** (8-seed, −32.8% vs HAR-weekly, −32.9% vs ESN-weekly) under the
sparse nearest-neighbor, L=5, Trotter-1 configuration that the frontier study
(step 6a) identifies as real-hardware-viable.

---

## 6. Real hardware (Rigetti frontier + IQM Emerald)

**6a. Zero-spend hardware viability frontier (no credits consumed):**

```
python cloud_runs/rigetti_discovery_d0_probe.py
python cloud_runs/rigetti_discovery_qcs_probe.py
python cloud_scaling/figure_rigetti_frontier.py
```

Expected: all-to-all locked circuit projected survival 2.2e-66 at Q=20 (dead);
ring/nearest-neighbor at L=5, Trotter-1 viable to Q=50–52 at ~1.1–1.2% projected
fidelity - the Figure 4 frontier.

**6b. Emerald real execution (requires credits; costs as quoted):**

```
python cloud_runs/iqm_emerald_submit.py            # single Q=53 module, 200 shots, $62
python cloud_runs/iqm_emerald_modular_submit.py    # 3 modules (3x34 = 102 qubits, then 3x50 = 150), $186 each
python cloud_runs/iqm_emerald_poll.py              # collect results -> .npz feature files
python cloud_runs/iqm_emerald_shots_diagnostic.py  # 2000-shot noise-floor check: pairwise ZZ 1.16-1.29x above floor
```

**6c. Real-data forecast pilot with nested cross-validation (the Figure 6 trend):**

```
python cloud_runs/iqm_emerald_forecast_pilot.py
python cloud_runs/iqm_emerald_pilot_nested_cv.py
```

Expected nested (leakage-corrected) results, HAR recomputed on the identical weeks:
n=30: 0.5138 vs HAR 0.4884 (+5.2%, loses - and the exploratory non-nested 0.3929 is
reported only as the leakage caution); n=50: 0.4564 vs 0.5020 (−9.1%); n=80:
**0.4138 vs 0.5852 (−29.3%)**, vs persistence 2.0577 (−79.9%), 95% bootstrap CI
[0.2866, 0.5563] entirely below both bars.

---

## 7. Figures

All seven manuscript/competition figures regenerate from documented data blocks
inside the scripts (no live computation), so they can be audited independently:

```
python cloud_scaling/figure_hero_summary.py        # Figure 1 (hero, 4 tracks vs own bars)
python cloud_scaling/figure_ladder_diagrams_v2.py  # local ladder, modular 2-seed, seed consistency, faceted, speed
python cloud_scaling/figure_rigetti_frontier.py    # frontier
python cloud_scaling/figure_emerald_trend.py       # n=30/50/80 crossover
```

Plotted values are asserted against the registry entries above; a mismatch fails
loudly rather than silently drawing a stale number.

---

## 8. qBraid Skills (agent-executable packages)

Two independently runnable Skills accompany the bundle, as described in the master
manuscript's Appendix B: `skill/track_c/SKILL.md` (cloud scaling ladder) and
`skill/qrc_skill/SKILL.md` (one-command reservoir forecast demo with optional
`--device-check` on the free qBraid QIR simulator).

---

## 9. Known reproduction caveats (stated plainly)

1. Track D has no mid-run checkpoint: an interrupted rung restarts from zero.
2. The registry dedupe rule (Section 3) can silently keep a stale row - the jsonl
   is always ground truth; `--force` or `fix_d2Q8_registry.py` reconciles the CSV.
3. Modular Q25/Q30 seed-43 rows are checkpoint reconstructions (tagged as such,
   full provenance in `reconstructed_modular_runs.jsonl`); seed-42 rows and Q20
   both came from uninterrupted runs, and reconstruction was verified to reproduce
   an uninterrupted run's value exactly at Q30 before being trusted.
4. Wall-times above are from an 8-logical-core machine; scale expectations
   accordingly and calibrate with one cheap run before launching a long one.
5. Real-hardware numbers depend on device calibration at submission time; the
   nested-CV pipeline and diagnostics are deterministic given the returned shots
   (`.npz` files included in the bundle for exact reanalysis via
   `iqm_emerald_pilot_reanalysis.py` without any new spend).
