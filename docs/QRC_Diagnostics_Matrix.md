# QRC Diagnostics Matrix — Current State, Interpretation & Path to Quantum Advantage

**Project:** NeuroAgent QRC — S&P 500 monthly realized-volatility forecasting
**Challenge:** qBraid × MITRE × Jones Trading Global Industry Challenge 2026 (Phase 3)
**Team:** Milan Maksimovic (CEO / technical lead), Hilda Youkhanna (CFO)
**Document status:** Living document — last updated 2026-06-24, single-seed QRC results; 8-seed confirmation in progress.
**Metric throughout:** variance-QLIKE (lower = better), fixed split 569 train / 206 test, seeds anchored at 42.

> One-line state: **A pure quantum reservoir (Column 3, D=64, d=2) scored QLIKE 0.3075 on a single seed — fractionally below the best classical baseline (ESN 0.3080) and ~4% below the HAR benchmark. Whether it survives 8 seeds is the decisive open question.**

---

## 1. How to read this document

This file is the single source of truth for: (a) what every model in our comparison is and why it exists, (b) the four-column diagnostic matrix and which column is the "pure QRC", (c) the current numbers and what they mean, (d) a detailed account of the published state of the art (Li et al. QR2, QLIKE 0.2198) and exactly what they did, and (e) the prioritized path to beat it.

Two framing rules we hold throughout:

1. **A result is not a result until it clears seed noise.** Single seeds in this project have swung QLIKE by up to 0.06. Every headline number must be reported as mean ± 95% CI over the 8-seed block (42–49) before any claim is made.
2. **"Beats HAR" must mean the quantum part earns it.** We use the four-column anti-spoofing protocol (below) so that a win cannot be smuggled in by the classical feature layer.

---

## 2. The baseline & benchmark wall (locked)

Every model below is fit on the same fixed split and scored with the same variance-QLIKE. "Locked" means the number is frozen and will not be re-tuned; it is the bar the quantum model must clear.

| # | Model | QLIKE | What it is | Why it is here |
|---|-------|-------|------------|----------------|
| 1 | Train-mean | 0.9034 | Predict the training-set mean variance for every month. | The "no information" floor. Anything that cannot beat this is broken. |
| 2 | GARCH(1,1) | 0.6323 | Classical conditional-variance model; forecasts the conditional **variance** h (not √h). | Standard econometric volatility model; a sanity anchor. |
| 3 | Persistence | 0.3750 | Tomorrow = today's last observed RV (random walk). | The naive forecaster. A "real" model must beat this. |
| 4 | LSTM (fixed split) | 0.3694 | Recurrent neural net, trained once on the fixed split. | Modern ML baseline; shows a trained NN barely beats persistence here. |
| 5 | **HAR-RV** | **0.3209** | Heterogeneous AR: linear regression on RV at 1-month, 3-month (quarter), 12-month (year) horizons. | **The benchmark.** The field-standard volatility model and the number Li et al. measure their advantage against. |
| 6 | **ESN** | **0.3080** | Echo State Network: a classical (random, fixed) recurrent reservoir + trained linear readout. | **The best classical model and the definition of "quantum advantage": a QRC that beats 0.3080 beats the best classical reservoir on this task.** |
| — | *HAR-alone (our readout)* | *0.3187* | Our internal HAR fit using the same ridge readout machinery as the QRC columns. | Internal reference so the four columns are apples-to-apples. ≈ the locked 0.3209. |
| 7 | Li et al. **QR2** (literature) | **0.2198** | Published quantum reservoir result (see §6). ~31.5% below their HAR. | **The literature target.** The number a novel QRC paper should aspire to beat — but see §6 for the protocol caveats that make the absolute value not directly comparable. |

**Two facts worth internalizing about this wall:**

- Our ESN is **~4% better than our HAR** (0.3080 vs 0.3209). In Li et al., the analogous classical reservoir (RC) was ~2.8% **worse** than their HAR. So our classical baseline is, if anything, *stronger relative to HAR* than the literature's — which makes "beat ESN" a genuinely hard bar.
- The LSTM has a known **two-protocol gap**: 0.3694 on the fixed split vs 0.3308 when re-estimated on a rolling window. That gap is a *protocol effect*, not a modeling one — and it foreshadows the single biggest reason Li's absolute numbers look better than ours (they roll; we fix). See §6.

---

## 3. The 4-Column Diagnostic Matrix — design and rationale

The central methodological contribution of this project. It exists to answer one question rigorously: **when a quantum-augmented model beats HAR, is the quantum reservoir actually responsible, or is the gain coming from the classical layer?** This is the trap identified by Hamhoum et al. (2026): temporal multiplexing + polynomial readout expansion can "spoof" quantum advantage because the classical post-processing alone explains the win.

The matrix forces every cell to report four models that see **identical information** but process it differently:

| Column | Name | Inputs | Processing | Is it "pure QRC"? |
|--------|------|--------|------------|-------------------|
| **1** | **HAR-Alone** | 3 HAR horizons (month/quarter/year) | linear ridge | No — 100% classical. The floor. |
| **2** | **Reservoir (raw lags)** | raw RV lags (RV_{t-1}, RV_{t-2}, RV_{t-3}) | quantum reservoir → linear readout | **Yes — purest.** Even the input is un-engineered. |
| **3** | **Reservoir (HAR-horizons)** | 3 HAR horizons, injected in parallel | quantum reservoir → linear readout, **no HAR skip-connection** | **Yes — the strong one.** Forecasting is 100% quantum; inputs are classically pre-averaged. |
| **4** | **HAR + QRC (Hybrid)** | HAR horizons | linear HAR **+** reservoir trained on HAR's residual | No — explicitly classical + quantum. |

### Which column is "pure QRC"?

**Both Column 2 and Column 3 are pure QRC** — in each, the quantum reservoir is the *only* forecaster and no classical prediction reaches the readout directly. They differ only in the **input**:

- **Column 2** feeds the reservoir raw monthly lags — zero feature engineering. It asks: *can the quantum dynamics natively reconstruct long-memory structure from un-engineered data?*
- **Column 3** feeds the reservoir the three HAR horizons (a classical pre-averaging of the input, but **not** a classical predictor). It asks: *given horizon-structured inputs, can the quantum state space mix them nonlinearly into something that beats the linear HAR combination?*

**Column 3 is the headline "pure QRC" model** because it is both pure (100% quantum forecasting, no skip-connection) and our strongest performer. The honest one-sentence description for a reviewer: *the forecasting is entirely quantum; the input features are classically engineered horizon averages* — which is standard for QRC (all QRC work pre-processes inputs), and is exactly why we retain Column 2 as the "even the input is raw" control.

### The parallel-injection design (P1) and the Q=3 caveat

Column 3 injects the three HAR horizons **in parallel into three input qudits in a single evolution step** (design "P1"), rather than as a multi-step temporal drive. Rationale: the Echo State Property means a multi-step drive lets early inputs (e.g., the annual horizon) decay before readout — so a sequential drive would confound "weak quantum capacity" with "fading-memory window too short." Parallel injection removes that confound: all three horizons interact **instantly** through the spin–spin coupling (∑ J_ij Z_i Z_j), and the reservoir's job becomes generating nonlinear cross-terms between short- and long-horizon information in one shot — precisely where linear HAR is limited.

**Constraint:** P1 needs 3 input qudits. At **Q=3** that leaves **0 memory qudits**, so Column 3 there runs as the *minimal single-step quantum kernel* (all qudits encode a horizon; the coupling mixes them; no hidden nodes). This is still a valid Column 3 — it tests cross-horizon mixing — but it is the minimal form, and the tooling tags every Q=3 cell `[Col3 0-mem]` so the matrix is never silently degenerate. At Q≥4, Column 3 additionally has hidden memory qudits.

### The five-way verdict logic

Each cell is auto-classified:

- **GENUINE** — Hybrid < HAR **AND** at least one reservoir-alone column is a real forecaster (QLIKE < persistence 0.375). The quantum dynamics carry orthogonal signal.
- **SPOOFED** — Hybrid < HAR **BUT** both reservoir-alone columns collapse (> persistence). The gain is the classical layer; no quantum claim is permitted.
- **NO_UTILITY** — Hybrid does not beat HAR. The reservoir adds nothing here.
- Plus a **mechanism** read: `raw < HARh` (quantum reconstructs long-memory from raw lags — strong headline) vs `HARh < raw` (reservoir benefits from classical horizon priors).

---

## 4. Current QRC results (single-seed)

Run: `dsweep.py --targets 64,256 --d-list 2,4 --four-col`, fixed split, seed 42, g=1.5, τ=0.3, K=600.

| D | d | Q | Col1 HAR | Col2 res(raw) | **Col3 res(HARh) — pure QRC** | Col4 Hybrid | Verdict | Mechanism |
|---|---|---|----------|---------------|-------------------------------|-------------|---------|-----------|
| 64 | 2 | 6 | 0.3187 | 0.4413 | **0.3075** | 0.3148 | GENUINE | HARh < raw |
| 64 | 4 | 3 | 0.3187 | 0.3381 | (pending v1.1.3 0-mem kernel) | 0.3155 | GENUINE | — |
| 256 | 2 | 8 | 0.3187 | 0.3635 | 0.3195 | 0.3168 | GENUINE | HARh < raw |
| 256 | 4 | 4 | 0.3187 | 0.3456 | 0.3204 | 0.3166 | GENUINE | HARh < raw |

### What the matrix tells us

1. **The best number the project has produced is a pure QRC: Column 3 at D=64, d=2 = 0.3075** — below ESN (0.3080) and ~4% below HAR. The column we built specifically to be reviewer-proof is the one that wins.

2. **The mechanism is settled and consistent: `HARh < raw` everywhere.** The reservoir is a *weak* forecaster on raw lags (0.34–0.44, often worse than persistence) but *strong* on HAR horizons (0.31–0.32). Answer to the Column-2-vs-3 question: **the quantum system does not natively reconstruct long-memory from raw lags; it needs the classical horizon priors — but given them, it projects them into a Hilbert space that beats the linear HAR combination.**

3. **All four cells are GENUINE, not SPOOFED.** The anti-spoofing gate passes.

4. **Surprise that revises the framing:** at the best cell, **Column 3 alone (0.3075) beats the Hybrid (0.3148).** The pure reservoir is better than the "complete model." When fed HAR horizons, the reservoir already captures both the level and the nonlinear structure, so the Hybrid's forced "HAR-does-level, reservoir-does-residual" decomposition is *worse*. **Implication: the headline model is Column 3, not Column 4.** (Caveat: at D=256 the Hybrid is marginally better than Col3, so this is cell-specific — another reason to confirm.)

### The make-or-break caveat

**0.3075 beats ESN 0.3080 by 0.0005 — far inside single-seed noise.** This is a single-seed *hint*, not a result. The decisive measurement is the 8-seed confirmation of this exact cell (`dladder.py --d-list 2 --Q 6 --seeds 42-49`). Three outcomes:

- **CI below 0.3080** → a pure QRC beats the best classical baseline → **quantum advantage on this task** (headline).
- **CI straddles 0.3080** → "matches ESN" — a quantum model at parity with the best classical (still strong).
- **CI regresses toward ~0.319** → "beats HAR, short of ESN" — honest and publishable, not advantage.

---

## 5. Levers already ruled out (data-driven, no assumptions)

So the path forward does not revisit dead ends:

| Lever | Verdict | Evidence |
|-------|---------|----------|
| K (trajectories) | flat | convergence curve flat past K~400 |
| g, τ (reservoir breadth) | flat 0.31–0.34 | 12-cell sweep; "best" cells were single-seed artifacts |
| input **lags** 3→6→12 | **worse** | test-QLIKE 0.2995 → 0.3041 → 0.4302; ESP washes out distant lags — memory depth ≠ #lags |
| D > 4096 | no success | prior result |
| **oracle ceiling** | **0.13–0.16 everywhere** | the reservoir *contains* the signal; leak-free **extraction** is the cap |
| readout (single-val) | the bottleneck | corr 0.72 but QLIKE-on-persistence; level/scale drift between train/test blocks |

The breakthrough in §4 came from fixing the **readout** (HAR-anchored, blocked-CV) and the **input** (HAR horizons, parallel) — not from the reservoir hyperparameters, which are flat.

---

## 6. The literature target — Li et al. QR2, in detail

**Reference:** Q. Li, C. Mukhopadhyay, A. Bayat, A. Habibnia, *Quantum reservoir computing for realized volatility forecasting*, **Phys. Rev. Res. 8, 023028 (2026)** (arXiv:2505.13933, v2 Apr 2026). This is the closest published precedent to our project and the source of the 0.2198 target.

### 6.1 What they built

- **Reservoir:** a **fully connected transverse-field Ising Hamiltonian** with **distinct input and memory qubits** — input qubits receive the encoded data, memory qubits are hidden nodes that carry temporal dependence through the entangling dynamics. (This is the same architecture family as ours; our qudit engine generalizes their qubit reservoir to local dimension d.)
- **Target:** monthly realized volatility of the S&P 500 (log of the square root of the sum of squared daily returns), modeled in log space — same as ours.
- **Two reservoir variants, QR1 and QR2.** QR2 is the enhanced variant that beats QR1; in our implementation we read QR2 as a **multi-timescale** readout (reservoirs evolved at two time steps, τ and τ/2, whose features feed a single readout). *Action item: reconfirm the exact QR1/QR2 distinction against their Section II before citing it in our paper.*

### 6.2 The two things that make their numbers hard to compare to ours

1. **Rolling-window protocol.** Li et al. **re-estimate every model every month**: initial training window Feb 1950 – June 1997 (~571 months), forecast one month ahead, advance the window by one month, repeat. We use a **single fixed train/test split**. Rolling re-estimation is known to lower QLIKE substantially (our own LSTM dropped from 0.3694 fixed to 0.3308 rolling — a pure protocol effect). **So Li's absolute 0.2198 partly reflects the rolling protocol, not only the model.** The *comparable* metric across protocols is **% improvement over each study's own HAR**: Li's QR2 is ~31.5% below their HAR; our Column 3 is ~4% below ours.

2. **Exogenous macro/financial variables (HARX, RCX, and the X-models).** Li's strongest specifications are the **"X" variants** that add exogenous predictors — e.g., the **Fama–French market factor** and the **monthly growth rate of US industrial production** — on top of RV. Their HARX/RCX/QR-with-macro models incorporate information that **plain HAR-RV does not have**. A documented finding in this literature is that an **RV-only reservoir does not beat HAR**; the advantage appears once exogenous variables (and quantum nonlinearity) are added. **Our project is currently RV-only.** This is very likely the single biggest reason their headline sits at 0.2198 and ours at ~0.31.

### 6.3 The tradeoff they hit — and we hit too

Li et al. select readout features with a **wrapper-based forward-selection** method (not our absolute-correlation top-k), and report an **optimal of ~7 features** for both QR1 and QR2. Crucially, they observe that **as you feed more features in, you need more input qubits, which leaves fewer hidden/memory qubits at fixed total system size — and the model loses its long-memory capacity.** This is *exactly* the input/memory tradeoff we encountered with P1 at Q=3 (3 input qubits → 0 memory). It is a shared, fundamental constraint, and it tells us feature count and the input/memory split must be co-optimized, not maximized.

### 6.4 A relevant aside for our d-thesis

Their abstract notes the framework is **robust to decoherence when trained in situ and insensitive to reservoir-Hamiltonian variations** — i.e., the QRC advantage is noise-resilient. This is directly relevant to (a) our planned disorder-Hamiltonian ablation (they suggest Hamiltonian details matter little — consistent with treating disorder as an ablation, not a headline lever) and (b) Milan's longer-term "higher d reduces noise" hardware thesis.

---

## 7. How to beat 0.2198 — the strategy

Ranked by expected impact. The honest headline of this section: **on a like-for-like RV-only, fixed-split basis we may already be competitive; closing the absolute gap to 0.2198 most likely requires matching their information set and protocol, not just a better reservoir.**

### Tier 1 — close the information & protocol gap (largest expected effect)

1. **Add exogenous variables (the biggest lever).** If the challenge rules permit predictors beyond RV, add macro/financial features in the spirit of Li's HARX: market factor, industrial production growth, and — strongly suggested by adjacent 2025 literature — **implied volatility (VIX)** and overnight returns, which repeatedly emerge as the most useful exogenous predictors for RV. This is the most probable route from ~0.31 to ~0.22-class numbers. *Gate: confirm the Phase-3 rules allow exogenous inputs. If RV-only is mandated, 0.2198 is likely out of reach and our honest target becomes "beat ESN/HAR on RV-only," which Column 3 already threatens.*

2. **Report rolling-window alongside the fixed split.** Add a rolling re-estimation protocol so our numbers are comparable to Li's. Expect a meaningful absolute drop (the LSTM precedent suggests ~10%). Keep the fixed split too — it is the more conservative, less overfit-prone protocol and a defensible honest baseline. Reporting both pre-empts the "you only look good because you fixed the split / they only look good because they rolled" critique in either direction.

### Tier 2 — extract more from the reservoir we have

3. **Forward-selection readout (replace abs-corr top-k).** Adopt Li's wrapper-based forward selection (optionally with a Shapley check). Our readout has been the historical bottleneck; a better feature selector is a direct, cheap lever. Co-optimize feature count against the input/memory split (§6.3) — do not just maximize features.

4. **Multi-timescale QR2.** We already have the QR1/QR2 scheme (reservoirs at τ and τ/2). Once Column 3 is confirmed, test QR2-style multi-scale injection of the HAR horizons — a single readout seeing two time scales — which is plausibly what gives Li's QR2 its edge over QR1.

5. **Confirm and exploit the d-efficiency story (our novel contribution).** Li is qubit-only (d=2). Our d=4 ququart already extracts more signal per dimension at matched D. The fixed-Q d-ladder (d∈{2,4,5,6,8}) will tell us the optimal local dimension. If there is a sweet spot (the data hints at U-shaped, since d=8 already underperforms d=4), **"local dimension as an efficiency knob" is a contribution Li does not have** — a defensible novelty even if absolute QLIKE lands above 0.2198.

### Tier 3 — ablations, one lever at a time, vs the HAR floor

6. Disorder Hamiltonian, virtual nodes, alternative encodings (arcsin amplitude) — each benchmarked honestly through the four-column matrix so any gain is attributable and not spoofed. Treat as ablations, not headline levers (Li's reported Hamiltonian-insensitivity argues against disorder being a big win).

### What "beating Li" honestly means for us

- **Like-for-like:** beat their **% improvement over HAR** on the **same information set and protocol**. This is the scientifically meaningful comparison and the one to feature.
- **Absolute:** beating the raw 0.2198 almost certainly requires exogenous variables + rolling window. Without those, quoting 0.2198 as "the number to beat" is apples-to-oranges and should be flagged as such in the paper.

---

## 8. Recommendation path (prioritized, immediate → strategic)

1. **[in progress] Confirm the headline cell.** `dladder.py --d-list 2 --Q 6 --seeds 42-49` → Column 3 QLIKE ± 95% CI. **Is the CI below 0.3080?** This single number determines which of the three claims in §4 we can make.
2. **Confirm d=4 at D=64** (`--d-list 4 --Q 3 --seeds 42-49`) — now with its 0-mem-kernel Column 3 — to see if d=4 also clears ESN, and to seed the efficiency comparison.
3. **Run the fixed-Q d-ladder** (d∈{2,4,5,6,8}) single-seed → the Col2-vs-d shape (monotonic / U-shaped / flat). Then 8-seed the interesting d's.
4. **Rules check + exogenous variables.** Confirm whether Phase-3 permits predictors beyond RV. If yes, this is the highest-impact next build (Tier 1.1). If no, lock the RV-only narrative around Column 3 vs ESN.
5. **Forward-selection readout** (Tier 2.3) — cheap, directly attacks the historical bottleneck.
6. **Cloud QPU** remains open: both superconducting devices (Cepheus, Emerald) produced broken/unmeasured results; the d-vs-noise hardware thesis lives here and is separate from the simulation efficiency story. Save raw counts before any further paid run.
7. **Update the research paper** once the CI lands, folding in: HAR benchmark, ESN-defines-advantage, the four-column anti-spoofing protocol, the `HARh < raw` mechanism finding, the d-efficiency angle, and an honest §6-style account of why Li's absolute number is not directly comparable.

---

## 9. Methodology notes & honest caveats

- **Variance-QLIKE, not vol-QLIKE.** Our QLIKE is on realized **variance**; GARCH must forecast h not √h (scale-guard enforced). Confirm Li's QLIKE definition before any absolute comparison.
- **Fixed split vs rolling window.** We fix; Li rolls. Documented ~10% protocol effect (LSTM). The comparable metric across studies is % improvement over each study's own HAR.
- **Seed protocol.** Contiguous block from 42 (8 seeds 42–49 main; 16 for high-variance). Report mean ± 95% CI via Student-t. Single-seed numbers are lucky draws and are never headlined.
- **Noiseless simulation.** All current QRC numbers are exact/statevector simulation. They measure **representational** efficiency (does the quantum state space extract more signal), **not** hardware noise resilience. The "higher d reduces noise" thesis is a **QPU** question and must be kept distinct from the simulation efficiency claim.
- **Anti-spoofing is non-negotiable.** Every QRC claim passes the four-column matrix. A Hybrid win with collapsed reservoir-alone columns is reported as SPOOFED, never as quantum advantage.

---

## 10. References

1. Q. Li, C. Mukhopadhyay, A. Bayat, A. Habibnia. *Quantum reservoir computing for realized volatility forecasting.* Phys. Rev. Res. **8**, 023028 (2026). arXiv:2505.13933.
2. Hamhoum et al. *Gate-based multivariate time-series quantum reservoir computing* (2026). arXiv:2510.13634. (Anti-spoofing critique; rewinding/sliding-window design.)
3. Corsi, F. *A simple approximate long-memory model of realized volatility.* J. Financial Econometrics (2009). (HAR-RV.)
4. Patton, A. *Volatility forecast comparison using imperfect volatility proxies.* J. Econometrics (2011). (QLIKE properties.)
5. Jaeger, H. *The echo state approach.* GMD Report 148 (2001). (ESN.)
6. Ó Nualláin, T. *GNAR-HARX models for realised volatility.* arXiv:2510.24443 (2025). (Exogenous predictors; IV and overnight returns as top RV predictors.)
7. Seed-methodology: Bouthillier et al. (2021); Picard et al. (2021, arXiv:2109.08203); Dietterich (1998); Demšar (2006).

---

## 11. Document changelog

- **2026-06-24 (v1):** Initial. Locked baseline wall; four-column matrix definition + "which is pure QRC"; single-seed results incl. the 0.3075 Column-3 win and the Col3>Hybrid surprise; ruled-out levers; detailed Li et al. QR2 account (rolling window, HARX exogenous variables, wrapper feature selection, input/memory tradeoff) and the strategy to beat 0.2198; prioritized recommendation path. **Open item: 8-seed CI on D=64 d2 Q6 Column 3 — the decisive number.**
