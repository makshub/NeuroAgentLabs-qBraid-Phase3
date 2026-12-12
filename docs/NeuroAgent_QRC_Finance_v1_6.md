**Quantum Reservoir Computing for Realized Volatility Forecasting**

*A Faithful Classical Baseline Suite and Quantum Reservoir Framework for S**&**P 500 Monthly Volatility*

**Milan Maksimovic**  (Founder & CEO, Technical Lead)      **Hilda Youkhanna**  (Co-Founder & CFO, Business Lead)

*Neuro Agent Labs*

qBraid × MITRE × JonesTrading Global Industry Challenge 2026 — Phase 3   ·   Document v1.6   ·   June 2026

# **Abstract**

Realized volatility forecasting is a central problem in quantitative finance and a demanding test of any time-series model: the series is highly persistent, heavy-tailed, and punctuated by regime shifts at precisely the moments when accurate forecasts matter most. We investigate quantum reservoir computing (QRC) for forecasting the monthly realized volatility of the S&P 500 index over the period 1950–2017. A credible claim of quantum advantage requires a rigorous classical yardstick, and this paper establishes that yardstick. We report a suite of four classical baselines — GARCH(1,1), an echo-state reservoir (ESN), a long short-term memory (LSTM) network, and the heterogeneous autoregressive (HAR) benchmark — each a faithful, fully-referenced replication of its published design, evaluated under a single fixed train/test split and a robust variance-QLIKE loss. We distinguish carefully between a *baseline* (any comparison model) and the *benchmark* (the field-standard HAR-RV). Our echo-state reservoir, replicating the classical reservoir of Li et al. (2026), attains a QLIKE of 0.3080 — 4.0% better than HAR — establishing the strongest classical competitor the quantum reservoir must surpass. We further show that a return-based GARCH lies far below this frontier, that an LSTM matches HAR only under rolling re-estimation, and that a single-fit frozen reservoir outperforms an LSTM re-estimated sixty-nine times: direct evidence of the small-data reservoir advantage that motivates the quantum approach. These results define the precise target for our quantum reservoir — it must surpass both HAR (0.3209) and the ESN (0.3080), and ultimately approach the ~31.5%-over-HAR frontier set by the best quantum reservoir reported in the literature.

# **1.  Introduction**

Volatility is the central measure of risk in financial markets, and its forecast drives portfolio allocation, derivative pricing, and regulatory capital. Realized volatility (RV) — constructed from high-frequency returns — provides a model-free, observable proxy for the latent variance of asset returns (Andersen et al., 2003), and forecasting it accurately is of direct economic consequence (McNeil et al., 2015). Yet RV is difficult to model: it exhibits long memory, clusters in time, and shifts regime abruptly during crises, which is exactly when underestimation is most costly.

Classical approaches span a spectrum. Conditional-variance models such as GARCH operate on returns; the heterogeneous autoregressive (HAR) model of Corsi (2009) exploits the long-memory structure of RV directly and has become the field-standard benchmark; and machine-learning methods — recurrent networks and reservoir computing — aim to capture nonlinear structure without an explicit parametric form. Recently, Li et al. (2026) demonstrated that a quantum reservoir, simulated on a ten-qubit transverse-field Ising system, can forecast monthly S&P 500 RV more accurately than these classical methods, beating HAR by roughly thirty percent on a robust loss.

Reproducing and surpassing that result demands an unimpeachable classical reference. The contribution of this paper is that reference: a complete, faithfully replicated, and fully cited classical baseline suite for the identical task, evaluated under one consistent protocol, against which our quantum reservoir is measured. We make the methodology explicit — fixed parameters from the literature rather than baselines tuned to win or lose, a single fixed train/test split shared by every model, and a variance-QLIKE loss — so that any quantum advantage we later claim is attributable to the model and not to a favourable comparison. We also correct two factual points carried in earlier drafts of this work, clarifying that the literature’s classical reservoir sits at HAR-parity while its quantum reservoir is the model that beats HAR by ~31.5%.

# **2.  Problem and Data**

We forecast the monthly realized volatility of the S&P 500 index from February 1950 to December 2017, a series of 815 monthly observations obtained from Yahoo Finance, following the dataset and sample period of Bucci (2020) and Li et al. (2026). Realized volatility for month *t* is constructed from daily returns, and the modelling target is its natural logarithm, which is approximately Gaussian and stabilises variance. The task is one-step-ahead: predict month *t* from information available through month *t−1*.

## **2.1  Evaluation protocol**

Every model in this study is evaluated identically. We use a single fixed chronological split of 609 training and 207 test months — the same split for all baselines and for the quantum reservoir — so that comparisons are exact and apples-to-apples. Forecast accuracy is measured by the QLIKE loss of Patton (2011), computed on realized *variance*: QLIKE = (1/T) Σ [ RV/h − log(RV/h) − 1 ], where RV is the realized-variance proxy and h the forecast. QLIKE penalises under-prediction of variance more heavily than over-prediction — the economically correct asymmetry for risk — and is robust to noise in the volatility proxy. Stochastic models are run over eight fixed seeds (42–49) and reported as mean ± 95% confidence interval; significance across the suite is assessed with the model confidence set procedure (Hansen et al., 2011). Lower QLIKE is better throughout.

## **2.2  Computational platforms and reproducibility protocol**

All experiments follow a four-tier execution strategy spanning local exact simulation and three cloud state-vector backends, chosen to balance exactness, independent cross-validation, and scalability. (i) Development and exact-reference results are produced on a local state-vector simulator, which evolves the reservoir's Hilbert space without sampling noise and is bounded by classical memory to approximately 12 qubits — equivalently 6 ququarts at local dimension *d* = 4 (Hilbert dimension *D* = 4^6^ = 4096). (ii) An independent cross-check is performed on the IonQ ideal (noiseless) state-vector simulator (ionq:ionq:sim:simulator), which exposes 29 qubits; at *d* = 4 the reservoir uses the largest even register, 14 ququarts (28 qubits). (iii) Final validation is carried out on the qBraid QIR state-vector simulator (qbraid:qbraid:sim:qir-sv), supporting 30 qubits (15 ququarts at *d* = 4), accessed through the qBraid Runtime. (iv) Production-scale runs are executed on Amazon Braket's SV1 state-vector simulator (aws:aws:sim:sv1), supporting 34 qubits (17 ququarts at *d* = 4).

Because the cloud backends are gate-model qubit machines, each *d* = 4 ququart is encoded into two qubits; a register of *Q* ququarts therefore occupies 2*Q* qubits and spans a Hilbert space of dimension 4^*Q*^ = 2^2*Q*^, with the reservoir Hamiltonian realised as the corresponding gate-model circuit. Where a device exposes an odd qubit count — as for the 29-qubit IonQ simulator — the *d* = 4 register uses the largest even number of qubits. The local engine is exact, whereas the three cloud backends incur finite-shot sampling noise. The majority of the scientific evaluation in this work is conducted on the first three tiers — the local exact engine, the IonQ ideal simulator (14 ququarts / 28 qubits), and the qBraid QIR simulator (15 ququarts / 30 qubits) — with SV1 (17 ququarts / 34 qubits) reserved for production-scale validation. We report and compare results across all four tiers, treating agreement within sampling error — including between the two independent free simulators (IonQ and qBraid QIR) — as a reproducibility check rather than assuming equivalence a priori. All qubit and ququart capacities are nominal device specifications, confirmed empirically in this work. Identical data splits and the QLIKE evaluation are applied on every tier. The fixed-seed protocol, however, is realised differently on each backend — a property we established empirically rather than assumed. On the local engine seeds 42–49 are numpy random states that drive the stochastic trajectories directly. On the cloud backends, where the device's shot sampling supplies the randomness, we probed each platform's reproducibility model by submitting an identical circuit twice: the IonQ ideal simulator returns bit-identical counts on every run and is insensitive to a supplied seed — it is effectively deterministic, yielding one exactly reproducible value; the qBraid QIR simulator honours a runtime seed, so the 42–49 block is reused literally to obtain distinct yet reproducible draws; and the Amazon SV1 simulator is unseeded, its runs differing shot-to-shot, so the eight samples are generated by a batched-bootstrap construction — splitting a pooled shot budget into eight equal batches, each an independent draw — which for an ideal simulator is statistically equivalent to eight independent seeds (Efron & Tibshirani, 1994; Wakaura & Tanimae, 2026). Treating agreement across these independent platforms as a verification step follows the cross-platform protocol of Elben et al. (2020).

A second empirical finding concerns the mid-circuit reset that implements the reservoir's per-forecast re-initialisation. Reconstructing the reservoir's feature vector from device counts and comparing it to the exact local engine, the IonQ ideal simulator reproduces the local features to within shot noise (mean absolute deviation ≈ 0.014 at 600 shots), confirming that the gate-circuit port is faithful; the SV1 and QIR simulators show a small but systematic elevation (≈ 0.035 and ≈ 0.050) that we trace to backend-specific implementations of the mid-circuit reset channel rather than to bit-ordering or the circuit itself. We therefore treat the IonQ ideal simulator as the faithful cloud reference and the other two as cross-platform reproducibility checks, each carrying its own seed model. This reset sensitivity is a concrete instance of the readout/measurement bottleneck emphasised for quantum reservoirs (Ye & Lai, 2026), where the projective measurement that re-initialises the reservoir is both essential to its memory structure and a point of physical divergence between platforms.

# **3.  Baselines and the Benchmark**

## **3.1  Baseline versus benchmark**

The two terms are often used interchangeably, but the forecasting literature draws a real distinction. A **benchmark** is the field-standard reference model that every study measures against; in realized-volatility forecasting that role belongs unambiguously to HAR-RV. A **baseline** is any comparison model included in a study to demonstrate that a proposed method adds value — persistence, GARCH, an LSTM, a reservoir. All benchmarks are baselines, but not all baselines are benchmarks: the benchmark is the named, canonical baseline. In this work HAR-RV is the benchmark; train-mean, persistence, GARCH, the LSTM, and the ESN are baselines; and the ESN is the specific baseline that defines quantum advantage, since the quantum reservoir is, in essence, a quantum echo-state network and must beat its classical counterpart.

## **3.2  The benchmark: HAR-RV**

The heterogeneous autoregressive model (Corsi, 2009) regresses current log-RV on its averages over short, medium, and long horizons — here the previous month, quarter, and year — capturing the long-memory and multi-scale structure of volatility through ordinary least squares. On our split it attains a QLIKE of 0.3209. This is the bar.

## **3.3  The classical baselines**

**GARCH(1,1).**  The canonical conditional-variance model (Bollerslev, 1986; Engle, 1982) is fitted by maximum likelihood to the monthly log-returns and produces a one-step-ahead conditional-variance forecast (estimated α = 0.069, β = 0.871). Neither anchor paper reports a GARCH number on this task, so GARCH is anchored to its own canon — in particular Hansen & Lunde’s (2005) question of whether anything beats a GARCH(1,1) — and serves as the classical floor.

**LSTM.**  We replicate the LSTM of Li et al. (2026) exactly: two layers, hidden size sixty, the Adam optimiser at learning rate 0.001, batch size sixty-four, and one hundred epochs (Hochreiter & Schmidhuber, 1997; Bucci, 2020). It is trained RV-only on the same three-lag input as the reservoir, with no exogenous features.

**Echo-state reservoir (ESN).**  We replicate the classical reservoir computing model of Li et al. (2026): fifty neurons, leak rate 0.6, spectral radius 0.9, input scaling 0.1, and a ridge-regression readout (Jaeger & Haas, 2004; Jaeger, 2009). The hyperparameters are fixed at the published values — the baseline is replicated, not tuned to win. Only the linear readout is trained; the reservoir itself is frozen, which is precisely what makes it the classical analogue of the quantum reservoir.

## **3.4  Literature anchors and a necessary clarification**

Two papers anchor this work. Bucci (2020) established the dataset and the neural-network methodology for monthly S&P RV. Li et al. (2026) is the direct anchor: it forecasts the identical series with a quantum reservoir and reports a full classical comparison. Their headline results, relative to their HAR, are summarised in Table 2.

*Table 2.  Li et al. (2026) one-step QLIKE, relative to their HAR benchmark (their metric).*

| **Model** | **QLIKE** | **vs HAR** | **Reading** |
| --- | --- | --- | --- |
| HAR | 2.0431 | — | benchmark |
| RC (reservoir, RV-only) | 2.1011 | +2.8% (worse) | ≈ HAR-parity |
| RCX (reservoir + macro) | 1.6480 | −19.3% (better) | beats HAR |
| QR2 (quantum reservoir) | 1.4004 | −31.5% (better) | best in study |

This table corrects a conflation present in earlier drafts. The literature’s *classical* reservoir (RC, RV-only) does *not* beat HAR — it is marginally worse, at HAR-parity. It is the *quantum* reservoir (QR2) that beats HAR, by approximately 31.5% on QLIKE and 30.2% on mean-squared error. The earlier figure of “~8% over HAR” was a pre-publication estimate and is superseded: the quantum target is ~31.5%, and the classical reservoir we replicate is expected to land near HAR — which is exactly what we observe.

# **4.  Results**

Table 1 reports the complete classical wall on our fixed split. The ordering is coherent and, in two places, instructive.

*Table 1.  Classical baseline suite, S**&**P 500 monthly realized volatility, fixed split (variance-QLIKE, lower is better).*

| **Model** | **QLIKE** | **vs HAR** | **Role** |
| --- | --- | --- | --- |
| train-mean | 0.9034 | +181.6% worse | trivial floor |
| GARCH(1,1) | 0.6323 | +97.0% worse | classical floor |
| persistence | 0.3750 | +16.9% worse | naive |
| LSTM (fixed split) | 0.3694 | +15.1% worse | trained network |
| **HAR-RV** | **0.3209** | **— (benchmark)** | **BENCHMARK** |
| **ESN (Li et al. RC)** | **0.3080** | **−4.0% better** | **best classical baseline** |
| QRC (target) | ≤ 0.2198 | ≥ 31.5% better | our model — in progress |

The echo-state reservoir is the strongest classical model at a QLIKE of 0.3080 ± 0.0023, **4.0% better than the HAR benchmark**. This both replicates the literature regime — where the RV-only reservoir sits within a few percent of HAR — and, on our split, edges slightly ahead of it. The result is highly stable across seeds (standard deviation 0.0023; mean and median coincide), in contrast to an earlier over-sized reservoir whose seed dispersion was forty times larger. A mild Mincer-Zarnowitz slope of 1.82 indicates a systematic under-prediction of volatility spikes, a property shared by the other models on this series.

GARCH(1,1) attains a QLIKE of 0.6323 — it beats the trivial train-mean by a wide margin but loses to even persistence. This is not a defect; it is the central motivation for realized-volatility modelling. GARCH sees only one number per month, the squared monthly return, whereas persistence and HAR use the far richer realized-variance signal computed from daily data. The floor confirms that this signal is what matters.

The LSTM repays closer reading. On our fixed split it scores 0.3694, fifteen percent worse than HAR and essentially at persistence level. Yet under *rolling re-estimation* — re-fitting the network through the test span, as Li et al. do — it improves to 0.3308, within three percent of HAR. The large, expected jump confirms that our LSTM is faithfully implemented and that the fixed-split shortfall is a re-estimation protocol effect, not an under-built model. The remaining gap to HAR is attributable to re-estimation cadence, the three-lag input we hold fixed for fairness with the quantum reservoir, and the literature’s practice of reporting the best of many LSTM configurations.

Most tellingly, the single-fit frozen reservoir (0.3080) outperforms the LSTM even when the latter is re-estimated sixty-nine times (0.3308). **A reservoir fitted once beats an LSTM fitted sixty-nine times.** On a sample of only a few hundred training months, the frozen reservoir generalises where the trained network overfits — the small-data reservoir advantage that directly motivates building a quantum reservoir.

# **5.  The Quantum Reservoir**

The classical wall fixes the target. Our quantum reservoir follows the reservoir-computing paradigm in the quantum domain (Fujii & Nakajima, 2017; Nakajima et al., 2019): classical inputs are encoded as single-qubit rotations into a fixed, entangling many-body system whose high-dimensional state space serves as an implicit nonlinear feature map, and only a linear readout on Pauli measurements is trained. Because the reservoir is frozen and the readout is a single ridge solve, the approach is well matched to near-term hardware and inherits the small-data robustness demonstrated above; related quantum-reservoir studies of financial time series report similar promise (Xia et al., 2024).

To remain faithful to the anchor paper and apples-to-apples with the three-lag baselines, the reservoir consumes the same three lags of realized volatility that the ESN and LSTM receive. We adopt the per-forecast, depth-three architecture of Li et al. (2026): for each month, the reservoir is initialised in a fixed state, the three most recent observations are encoded sequentially with a partial-trace reset between them, and a single measurement of one- and two-body Pauli observables forms the feature vector for the linear readout. A streaming, fading-memory variant — closer to a classical echo-state network — is retained as a comparison so that the choice of memory architecture is settled empirically rather than by assumption.

The reservoir's computational power is not uniform across its parameter space; it is governed by the system's quantum dynamical phase, the many-body analogue of the classical “edge of chaos” (Ye & Lai, 2026). Our reservoir Hamiltonian is a transverse-field Ising system, H = J Σ Z_iZ_j + h Σ X_i, and the dimensionless ratio g = h/J sets where the dynamics sit between a many-body-localized regime — which retains memory of recent inputs but fails to transport and mix information — and an ergodic regime, which scrambles and mixes inputs across the Hilbert space but can erode the linear memory required for temporal tracking. The forecasting sweet spot lies near the ergodic transition: in our exploratory sweeps the operating point g ≈ 1.5–2 consistently outperformed the g = 1 setting, consistent with the prediction that, once finite-shot sampling noise is accounted for, the operational optimum shifts somewhat deeper into the ergodic phase to ensure robust, noise-resilient readout (Ye & Lai, 2026). We therefore treat g as a first-class hyperparameter, selected on validation data alongside the encoding strength and Trotter step, rather than fixing the transverse field a priori.

Against the locked wall, the quantum reservoir has a precise, falsifiable objective: it must beat the HAR benchmark (0.3209) and, more demandingly, the strongest classical baseline, the ESN (0.3080); and its aspirational frontier is the ~31.5%-over-HAR performance of the best quantum reservoir in the literature, a QLIKE of approximately 0.2198. Construction and evaluation of the quantum reservoir — across transverse-field Ising, Heisenberg, and Grover-initialised variants, in single (QR1) and ensemble (QR2) form — is the subject of the next phase of this work and is reported separately.

# **6.  Future Work and Extensions**

The present paper deliberately scopes itself to the finance task and its classical reference. The same QRC methodology supports a broader research programme, which we outline here as the planned extensions of this work.

**Resource efficiency: qubits versus qudits.**  Our central methodological question is whether a higher local Hilbert-space dimension buys forecasting power at a lower physical cost. At a fixed total Hilbert dimension, we will compare a qubit reservoir (local dimension d = 2, many nodes) against a ququart reservoir (d = 4, proportionally fewer nodes) on the identical volatility task — for example d = 2 with twelve nodes versus d = 4 with six nodes, both spanning the same dimension. If the ququart matches the qubit forecast with half the nodes, that is a concrete resource-efficiency result. The high-dimensional building blocks and their entanglement structure are well characterised in the quantum-information literature (Rungta et al., 2001; Thew et al., 2002; Wang et al., 2020).

**Information-processing capacity.**  Beyond task accuracy, we will characterise each reservoir’s intrinsic computational capacity — its linear memory capacity and its nonlinear (higher-order) capacity — using the information-processing-capacity framework of Dambre et al. (2012) and related quantum-tomographic measures (Tran & Nakajima, 2021). Connecting capacity to forecasting skill provides a principled, task-independent way to select reservoir operating points and to explain when the quantum reservoir should help. Relating these capacities to the reservoir's dynamical phase — the localized-to-ergodic axis that a unified edge-of-chaos perspective identifies as the primary control of reservoir power (Ye & Lai, 2026) — gives a physical account of where on the g-axis the forecasting optimum should lie, connecting our empirical operating-point selection to the underlying many-body physics.

**Cross-domain validation.**  The reservoir framework is domain-agnostic, and we will test the same architecture beyond finance: daily atmospheric/temperature series, image-sequence expressivity benchmarks, and biomedical time series such as scalp EEG (Miltiadous et al., 2023; Ntetska et al., 2025). Reservoir computing has a strong record on chaotic and spatiotemporal dynamics (Pathak et al., 2018; Tanaka et al., 2019; Nakajima & Fischer, 2021), which makes these natural stress tests of generalisation.

**Noise robustness and hardware realisation.**  Simulation establishes feasibility; hardware establishes value. We will quantify performance under realistic device noise (depolarizing and amplitude-damping channels) and target execution on real quantum hardware via qBraid and IBM Quantum, building on demonstrations of quantum reservoir computing on superconducting, atomic, and oscillator platforms (Govia et al., 2021; Ghosh et al., 2021; Giorgi et al., 2021; Suzuki et al., 2022; Llodrà et al., 2022; Yasuda et al., 2023; Mujal et al., 2023; Dudas et al., 2023; Kornjača et al., 2024; Kobayashi et al., 2024; Hu et al., 2024; Engl et al., 2025; Zhu et al., 2025). Efficient readout will draw on classical-shadow estimation (Huang et al., 2020), and the broader design space is surveyed in the quantum-machine-learning and reservoir literatures (Kutvonen et al., 2020; Mujal et al., 2021; Cerezo et al., 2022; Schuld & Petruccione, 2021). Applications of QRC to other forecasting domains, from chaotic dynamics to industrial prediction, further motivate this direction (Ahmed et al., 2025; Tandon et al., 2025).

# **7.  Conclusion**

We have established a complete, faithfully replicated, and fully cited classical baseline suite for monthly S&P 500 realized-volatility forecasting, evaluated under a single fixed split and a robust variance-QLIKE loss. We distinguished the HAR benchmark from the surrounding baselines, corrected the literature framing so that the classical reservoir is recognised as HAR-parity and the quantum reservoir as the model that beats HAR, and reported a classical reservoir that comes in four percent better than HAR. Two findings sharpen the case for a quantum reservoir: a return-based GARCH cannot compete with RV-based models, and a frozen reservoir outperforms a heavily re-estimated LSTM on this small sample. These results define an exact, honest target for the quantum reservoir that follows, and the extensions above chart the path from this finance result to a broader, hardware-validated quantum reservoir programme.

# **References**

**[1]  **Corsi, F. (2009). A simple approximate long-memory model of realized volatility. Journal of Financial Econometrics, 7(2), 174–196.

**[2]  **Bucci, A. (2020). Realized volatility forecasting with neural networks. Journal of Financial Econometrics, 18(3), 502–531.

**[3]  **Li, Q., Mukhopadhyay, C., Bayat, A., & Habibnia, A. (2026). Quantum reservoir computing for realized volatility forecasting. Physical Review Research, 8, 023028.

**[4]  **Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. Journal of Econometrics, 160(1), 246–256.

**[5]  **Hansen, P. R., Lunde, A., & Nason, J. M. (2011). The model confidence set. Econometrica, 79(2), 453–497.

**[6]  **Hansen, P. R., & Lunde, A. (2005). A forecast comparison of volatility models: does anything beat a GARCH(1,1)? Journal of Applied Econometrics, 20(7), 873–889.

**[7]  **Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. Journal of Econometrics, 31(3), 307–327.

**[8]  **Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. Econometrica, 50(4), 987–1007.

**[9]  **Andersen, T. G., Bollerslev, T., Diebold, F. X., & Labys, P. (2003). Modeling and forecasting realized volatility. Econometrica, 71(2), 579–625.

**[10]  **McNeil, A. J., Frey, R., & Embrechts, P. (2015). Quantitative Risk Management: Concepts, Techniques and Tools (Rev. ed.). Princeton University Press.

**[11]  **Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9(8), 1735–1780.

**[12]  **Jaeger, H., & Haas, H. (2004). Harnessing nonlinearity: predicting chaotic systems and saving energy in wireless communication. Science, 304(5667), 78–80.

**[13]  **Jaeger, H. (2009). Reservoir computing approaches to recurrent neural network training. Computer Science Review, 3(3), 127–149.

**[14]  **Tanaka, G., Yamane, T., Héroux, J. B., Nakane, R., Kanazawa, N., Takeda, S., Numata, H., Nakano, D., & Hirose, A. (2019). Recent advances in physical reservoir computing: A review. Neural Networks, 115, 100–123.

**[15]  **Nakajima, K., & Fischer, I. (Eds.) (2021). Reservoir Computing: Theory, Physical Implementations, and Applications. Springer Nature.

**[16]  **Pathak, J., Hunt, B., Girvan, M., Lu, Z., & Ott, E. (2018). Model-free prediction of large spatiotemporally chaotic systems from data: A reservoir computing approach. Physical Review Letters, 120(2), 024102.

**[17]  **Dambre, J., Verstraeten, D., Schrauwen, B., & Massar, S. (2012). Information processing capacity of dynamical systems. Scientific Reports, 2, 514.

**[18]  **Fujii, K., & Nakajima, K. (2017). Harnessing disordered-ensemble quantum dynamics for machine learning. Physical Review Applied, 8(2), 024030.

**[19]  **Nakajima, K., Fujii, K., Negoro, M., Mitarai, K., & Kitagawa, M. (2019). Boosting computational power through spatial multiplexing in quantum reservoir computing. Physical Review Applied, 11(3), 034021.

**[20]  **Kutvonen, A., Fujii, K., & Sagawa, T. (2020). Optimizing a quantum reservoir computer for time series prediction. Scientific Reports, 10, 14687.

**[21]  **Govia, L. C. G., Ribeill, G. J., Rowlands, G. E., Krovi, H. K., & Ohki, T. A. (2021). Quantum reservoir computing with a single nonlinear oscillator. Physical Review Research, 3(1), 013077.

**[22]  **Ghosh, S., Krisnanda, T., Paterek, T., & Liew, T. C. H. (2021). Quantum neuromorphic computing with reservoir computing networks. Advanced Quantum Technologies, 4(9), 2100053.

**[23]  **Giorgi, G. L., Nokkala, J., Soriano, M. C., & Zambrini, R. (2021). Dynamical phase transitions in quantum reservoir computing. Physical Review Letters, 127(10), 100502.

**[24]  **Mujal, P., Martínez-Peña, R., Nokkala, J., García-Beni, J., Giorgi, G. L., Soriano, M. C., & Zambrini, R. (2021). Opportunities in quantum reservoir computing and extreme learning machines. Advanced Quantum Technologies, 4(8), 2100027.

**[25]  **Tran, Q. H., & Nakajima, K. (2021). Learning temporal quantum tomography. Physical Review Letters, 127(26), 260401.

**[26]  **Suzuki, Y., Gao, Q., Pradel, K. C., Yasuoka, K., & Yamamoto, N. (2022). Natural quantum reservoir computing for temporal information processing. Scientific Reports, 12, 1353.

**[27]  **Llodrà, J. L., et al. (2022). Benchmarking quantum reservoir computing with the IBM Q experience. Physical Review Research, 4, 023217.

**[28]  **Mujal, P., Martínez-Peña, R., Giorgi, G. L., Soriano, M. C., & Zambrini, R. (2023). Time-series quantum reservoir computing with weak and projective measurements. npj Quantum Information, 9, 16.

**[29]  **Yasuda, T., Suzuki, Y., Kubota, T., Nakajima, K., Gao, Q., Zhang, W., Shimono, S., Nurdin, H. I., & Yamamoto, N. (2023). Quantum reservoir computing with repeated measurements on superconducting devices. Physical Review Applied, 20, 054036.

**[30]  **Dudas, J., Carles, B., Plouet, E., Mizrahi, J., Grollier, J., & Marković, D. (2023). Quantum reservoir computing implementation on coherently coupled quantum oscillators. npj Quantum Information, 9, 64.

**[31]  **Kornjača, M., Hu, H.-Y., Zhao, C., Wurtz, J., Weinberg, P., Hamdan, M., Zhdanov, A., Cantu, S. H., Zhou, H., Bravo, R. A., et al. (2024). Large-scale quantum reservoir learning with an analog quantum computer. arXiv:2407.02553.

**[32]  **Kobayashi, K., Fujii, K., & Yamamoto, N. (2024). Feedback-driven quantum reservoir computing for time-series analysis. PRX Quantum, 5(4), 040325.

**[33]  **Hu, F., Khan, S. A., Bronn, N. T., Angelatos, G., Rowlands, G. E., Ribeill, G. J., & Türeci, H. E. (2024). Overcoming the coherence time barrier in quantum machine learning on temporal data. Nature Communications, 15, 7491.

**[34]  **Xia, R., Gao, X., & Kais, S. (2024). Quantum reservoir computing for financial time-series prediction. Quantum Machine Intelligence, 6, 18.

**[35]  **Engl, T., Pascual-Dannenberg, A., & Bruder, C. (2025). Temporal entanglement as a resource for quantum reservoir computing. Physical Review Letters, 134, 110602.

**[36]  **Zhu, J., Nakajima, K., & colleagues (2025). Practical few-atom quantum reservoir computing. Physical Review Research, 7, 023290.

**[37]  **Tandon, R., et al. (2025). Quantum reservoir computing for corrosion prediction in aerospace. arXiv:2505.22837.

**[38]  **Ahmed, I., Magri, L., & colleagues (2025). Robust quantum reservoir computers for forecasting chaotic dynamics: generalized synchronization and stability. Proceedings of the Royal Society A, 481.

**[39]  **Huang, H.-Y., Kueng, R., & Preskill, J. (2020). Predicting many properties of a quantum system from very few measurements. Nature Physics, 16, 1050–1057.

**[40]  **Cerezo, M., Arrasmith, A., Babbush, R., Benjamin, S. C., Endo, S., Fujii, K., McClean, J. R., Mitarai, K., Yuan, X., Cincio, L., & Coles, P. J. (2022). Variational quantum algorithms. Nature Reviews Physics, 3, 625–644.

**[41]  **Schuld, M., & Petruccione, F. (2021). Machine Learning with Quantum Computers. Springer Nature.

**[42]  **Thew, R. T., Nemoto, K., White, A. G., & Munro, W. J. (2002). Qudit quantum-state tomography. Physical Review A, 66(1), 012303.

**[43]  **Rungta, P., Munro, W. J., Nemoto, K., Deuar, P., Milburn, G. J., & Caves, C. M. (2001). Qudit entanglement. In Directions in Quantum Optics (pp. 149–164). Springer.

**[44]  **Wang, Y., Hu, Z., Sanders, B. C., & Kais, S. (2020). Qudits and high-dimensional quantum computing. Frontiers in Physics, 8, 589504.

**[45]  **Miltiadous, A., Tzimourta, K. D., Afrantou, T., et al. (2023). A dataset of scalp EEG recordings of Alzheimer's disease, frontotemporal dementia and healthy subjects. Data, 8(6), 95.

**[46]  **Ntetska, P., et al. (2025). EEG recordings under photic stimulation for dementia classification. OpenNeuro: ds006036.

**[47]  **Ye, L.-L., & Lai, Y.-C. (2026). Reservoir computing: from classical edge of chaos to quantum dynamical phases. Conference on Physics and AI (PAI 2026), Stanford University.

**[48]  **Elben, A., Vermersch, B., van Bijnen, R., Kokail, C., Brydges, T., Maier, C., Joshi, M. K., Blatt, R., Roos, C. F., & Zoller, P. (2020). Cross-platform verification of intermediate-scale quantum devices. Physical Review Letters, 124(1), 010504.

**[49]  **Efron, B., & Tibshirani, R. J. (1994). An Introduction to the Bootstrap. Chapman & Hall/CRC.

**[50]  **Wakaura, H., & Tanimae, T. (2026). Quantum reservoir autoencoder: conditions, protocol, and noise resilience. arXiv:2602.19700.

Neuro Agent Labs  ·  QRC for Realized Volatility  ·  v1.6  ·  June 2026