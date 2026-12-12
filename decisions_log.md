# Decisions Log — NeuroAgent QRC

Append-only. Newest at the bottom. One entry per decision:
**date · decision · rationale · supersedes (if any)**. This is the *why*; the run numbers
live in `experiments_log.csv`, the transferable lessons in `knowledge.txt`.

---

## 2026-06-21
- **Locked the classical wall.** train-mean 0.9034 → GARCH 0.6323 → persistence 0.3750 →
  LSTM-fixed 0.3694 → **HAR-RV 0.3209 (benchmark)** → **ESN 0.3080 (best classical)** → Li QR2
  target 0.2198. Fixed split 609 train / 207 test, variance-QLIKE, seeds 42–49.
  *Rationale:* a credible quantum-advantage claim needs a faithful, cited yardstick first.
- **Baseline vs benchmark formalised.** HAR-RV is the *benchmark*; persistence/GARCH/LSTM/ESN are
  *baselines*; the **ESN defines quantum advantage** (QRC must beat 0.3080). Li's ~31.5% edge is
  QRC-vs-HAR, not vs their classical RC (which is HAR-parity).
- **Working method adopted: BREADTH → DEPTH → REFINE**, baseline-tracked at every step. Sweep wide
  and cheap (validation QLIKE) → swoop deep on the winner → refine only the survivor (8-seed + CI).
  *Caveat written down:* treat sub-percent gaps as ties until refine.

## 2026-06-22
- **Single-seed operating point g=1.5, τ=0.3, K=600** selected by blocked-CV → TEST QLIKE 0.3189
  (≈HAR parity). Marked *provisional* — single seed, K not converged.

## 2026-06-23
- **Cloud reproducibility models locked** (cross-platform study): IonQ ideal = deterministic &
  faithful (|Δ|≈0.014); qBraid QIR = seeded via `runtime_options.seed` (reuse 42–49); AWS SV1 =
  unseeded → shot-batches (batched bootstrap). Reset-channel handling differs by backend (IonQ
  faithful; SV1≈0.035; QIR≈0.050).
- **IBM Kingston dropped** (no IBM Cloud credentials). **QuEra Aquila dropped** (analog-only,
  paradigm mismatch with our gate-model reservoir; cost-prohibitive).
- **Paper → v1.6.** Folded in Ye & Lai (dynamical-phase / edge-of-chaos framing for g), the seed
  models, the reset finding; refs synced into `config/baselines.py`.
- **Research tooling built:** local RAG index (`tools/rag/research_rag.py`, FAISS) + SQLite results
  store (`tools/results_db.py`). Feature store deliberately NOT used (only its point-in-time
  *principle* matters, and only for a future exogenous-feature track).

## 2026-06-24
- **CANCELLED the 8-seed K=600 campaign** after 5 seeds (42–46: 0.3547, 0.3704, 0.3786, 0.3838,
  0.3898; mean ≈ 0.375, sitting on the persistence line).
  *Rationale:* K=600 is **noise-dominated** — the convergence curve never plateaued (bounced ±0.03)
  and per-forecast cost crept 1758→4633→5012 ms at the *same* K, indicating the readout was fitting
  trajectory noise. Running REFINE (8 seeds) on an unconverged cell was out of protocol order.
  **Supersedes** the provisional single-seed 0.3189 (now understood as a lucky draw).
- **Next: discovery-first K probe.** Probe 1 = window QLIKE at K=1200 (~13 min). Probe 2 =
  full-series one-seed QLIKE at K=1200 (~2.7 h, checkpointed). Workshop results, then decide whether
  to test 3 or 6 more K values. *Then* BREADTH over g×τ at the chosen K, then DEPTH, then REFINE.
- **Team model confirmed:** Hilmax decides architecture/parameters/direction; the code is written
  to his decisions and every step is tracked. No multi-hour runs on unconfirmed parameters.

## 2026-06-24 (later)
- **K probing concluded: K is NOT the lever.** Window-QLIKE across K = 600→0.3134, 1100→0.3354,
  1200→0.3301, 1300→0.3320 — a flat-noisy band (0.31–0.34), no plateau, higher K not better. Cost
  grows (1300 ≈ 2.8 h/pass vs 600 ≈ 0.9 h) for zero QLIKE gain. **Locked K=600** (cheapest, no worse).
- **Full 8-seed campaign completed** (resumed 47–49): seeds 42–49 → **QLIKE 0.3752 ± 0.0122** (95% CI,
  sd 0.0146). Sits on persistence (0.3750), −16.9% vs HAR. Tight CI = real, not seed luck. This
  configuration (g=1.5, τ=0.3, K=600) is a confirmed dead end — but now a trustworthy anchor.
- **Signature across all cells:** corr ≈ 0.72 (good) but QLIKE on persistence (bad) → smells like a
  readout scaling/bias problem, not a weak reservoir. Hence inspection before breadth.
- **Direction:** pivot out of K/seed space into operating-point/readout space. Build `--inspect-readout`
  first (is it a scaling bug?), then `--breadth` g×τ sweep at K=600.
- **Output visibility fixed (v1.2.3):** writes are now announced at write time + listed in an
  end-of-run OUTPUTS block; --converge writes npz + json; campaign writes summary json. (Earlier runs
  DID write the json/CSV, but silently — invisible = useless. Fixed.)

## 2026-06-24 (cloud)
- **Cloud strategy = free sims for the science, one cheap QPU for the demonstration.** The d=2-vs-d=4
  scaling study runs on the FREE statevector sims (QIR-sv 30q, IonQ-sim 29q), which break the local
  ~12q wall at zero credit cost. Per-shot QPUs are for a hardware demo only.
- **Candidate QPUs added:** aws:rigetti:qpu:cepheus-1-108q ($0.0425/shot) and aws:iqm:qpu:emerald
  ($0.16/shot). IonQ Forte = faithful but $8/shot; Rigetti native route = $12000/min (AVOID);
  QuEra Aquila = analog (AVOID).
- **COST-CONSTRAINT DECISION (evidence-based):** we do NOT run the full inspect/campaign on per-shot
  hardware — it is cost-prohibitive (measured-rate full inspect ~$3k, full 8-seed campaign ~$300k on
  Cepheus). Instead we run a MINIMAL discovery (3 forecasts x 150 shots, batched) as EVIDENCE, record
  the REAL invoiced cost, and extrapolate the full-run cost from the measured marginal $/shot (fixed
  per-task fee separated out). Tool: experiments/cloud_device_probe.py (cost projected first, every
  spend gated behind --confirm-spend); evidence -> cloud_runs/cost_evidence_*.json + cloud_cost_ledger.csv.
  Real cost figures to be filled in via `record-cost` once Hilmax provides the invoice.
- **Cepheus minimal discovery RAN (2026-06-24):** 3 forecasts x 150 shots, **$109.13** actual
  (= 3 tasks x $30 + 450 shots x $0.0425; measured marginal $0.0425/shot matches listed). RESULT:
  **mean|cloud-local| = 0.711 vs shot floor 0.082 -> BROKEN.** bit-order was auto-detected (best-of-4),
  so this is NOT a decoding bug: the all-to-all entangling reservoir with mid-circuit `reset` is
  unfaithful on Cepheus (superconducting/AWS). Consistent with the prior "only IonQ faithful" finding.
  Cross-platform evidence: superconducting NISQ fails this reservoir; full run (~$3.5k inspect / ~$362k
  campaign) deliberately NOT executed. Balance 19,996.63 -> 19,887.50.
- **Cost-model correction (probe v1.1.2):** AWS QPUs bill ONE task PER CIRCUIT; the earlier "batched
  1 task" figure was wrong (concurrent --batch overlaps network waits but does NOT cut task fees).
  All projections/records now use per-circuit task billing.

## 2026-06-24 (readout fix)
- **Readout diagnosed as the cap, not the reservoir.** Inspection (g=1.5,tau=0.3): corr~0.72 but
  QLIKE on persistence; oracle recal reaches 0.13 -> signal IS in the reservoir. Root cause: (k,alpha)
  chosen on ONE 80/20 val split -> predicted-variance LEVEL drifts between time blocks (c*=11x on val
  vs 0.55x on test), so the constant recal doesn't transfer and QLIKE-on-variance blows up. Breadth
  confirmed g/tau is second-order (flat 0.31-0.34; best cell g=3,tau=0.4=0.2907 is a single-seed
  window proxy, NOT yet trusted).
- **Fix = robust_readout.py (3 opt-in levers), A/B'd in --inspect-readout (no default change yet):**
  (1) blocked-CV selection of (k,alpha) across train (robustness vs the single-val instability);
  (2) HAR-lag anchor (month/quarter/year log-RV lags appended -> stable variance level the reservoir
  corrects on top of; most promising lever, HAR alone=0.3209); (3) leak-free Duan smearing for the
  log->variance retransformation bias. Self-tested on synthetic ground truth. NEXT: Hilmax re-runs the
  cheap window inspect to read the A/B on real features; if blocked-CV/+HAR beats single-val, wire into
  the campaign and confirm on a full pass before any claim.
