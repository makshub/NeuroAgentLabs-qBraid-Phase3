================================================================================
TRACK G -- ANALOG NEUTRAL-ATOM QUANTUM RESERVOIR  (separate paper / workshop)
Neuro Agent Labs QRC -- S&P 500 realized-volatility forecasting
emulator-first; Bloqade.jl / QuEra Aquila as the hardware backend
================================================================================

WHY A SEPARATE TRACK
  The finance headline (Tracks D/F/C) is a DIGITAL gate-circuit reservoir (qudit reset-free) run on
  statevector + qBraid simulators and gate QPUs. Track G is a fundamentally different machine -- an
  ANALOG neutral-atom (Rydberg) reservoir, the Kornjaca et al. (2024) architecture, whose natural
  hardware is QuEra Aquila (256 atoms, analog). It cannot run our digital circuit, so it is its own
  paper. We prototype it on the SAME task / data / split / metric so analog vs digital is a fair
  comparison.

THE RECIPE WE REPLICATE  (Kornjaca et al. 2024, arXiv:2407.02553)
  1. Classical preprocessing: time-series windowing. A trailing L-day window of standardized returns
     is the feature; the 1-step-ahead realized variance is the target (our existing daily stream).
  2. Analog quantum reservoir: GLOBAL DETUNING encoding -- the window is written into the time profile
     of the global detuning, Delta(t_k) = lam * Delta_max * x_k (piecewise-constant over L segments).
     The Rydberg array evolves under
         H(t) = (Omega/2) sum_i sx_i  -  sum_i Delta(t) n_i  +  sum_{j<k} V_jk n_j n_k,
     with n_i = |r_i><r_i|, V_jk = C6 / |r_j - r_k|^6 (van der Waals). Global-detuning encoding is
     INDEPENDENT of atom count, so N (atoms) is a clean reservoir-size knob.
  3. Classical postprocessing: read site occupations <n_i> and pair correlations <n_i n_j> at one or
     more probe times -> the reservoir feature vector -> our SHARED ridge readout -> colDSB (QLIKE).

FILES  (track_g_analog/)
  rydberg_reservoir.py   v1.1.1  the analog engine (scipy sparse expm_multiply): geometry (chain/ring),
                                 global-detuning encoding, <n_i>+<n_i n_j> features. Self-contained,
                                 verifiable; the SAME schedule ports to Bloqade.jl / Aquila.
  g_rydberg_run.py       v1.1.1  pipeline: prep (shared) -> parallel analog features -> shared readout
                                 -> colDSB -> registry (device 'rydberg:emulator', Q = n_atoms).

VERIFIED (sandbox, logic): occupations & correlations in [0,1]; deterministic; distinct windows ->
  distinct features; parallel build assembles a clean (T,F) matrix. The real S&P 500 run is on the
  4-core machine (needs data/processed/sp500_clean_v3.npz).

HOW TO RUN
  single config:
    python track_g_analog/g_rydberg_run.py --n-atoms 8 --lam 1.0
  reservoir-size sweep (analog X1-style demonstration): rerun with --n-atoms 6/8/10/12
  input-scale inspection (validation-select before any headline, per Cawley-Talbot):
    python track_g_analog/g_rydberg_run.py --n-atoms 8 --lam-scan 0.5,1.0,1.5,2.0
  knobs: --geometry chain|ring  --delta-max  --t-segment (us/step)  --n-probe (read-out times)  --L

  EXPECT per run: "colDSB (QLIKE) = ...  vs HAR ...%  vs ESN ...%" + a row in logs/scaling_ladder.csv
  under device rydberg:emulator. Bars: HAR-RV 0.3209, ESN 0.3080 (from config DEFAULT_WALL).

EMULATOR -> HARDWARE PATH (next increments, not yet wired)
  - Bloqade emulation parity: re-run the identical schedule in Bloqade (QuEra's SDK) as a cross-check,
    mirroring the digital track's cloud-fidelity step.
  - Aquila hardware: submit the same global-detuning schedule to QuEra Aquila (256 atoms) via qBraid /
    Braket; compare hardware embeddings to the emulator (Antoncich 2026 observed hardware-induced
    regularization vs noiseless emulation -- a finding to look for here too).
  - Position / local-detuning encodings (Kornjaca's other two) as ablations.

VALIDATION / RIGOR (to apply before any headline)
  - lam (input scale) is the analog analogue of inj_scale: select on a held-out VALIDATION slice, never
    the test QLIKE.  - report mean +/- 95% CI; the emulator is deterministic, so (like reset-free) the
    error bar comes from bootstrapping the test months.  - sanity-check vs persistence/HAR/ESN.

CITATIONS (carry in the Track G paper)
  - Kornjaca, M. et al. "Large-scale quantum reservoir learning with an analog quantum computer."
    arXiv:2407.02553 (2024).  [the architecture we replicate; 108-qubit analog QRC]
  - Antoncich, L. et al. "Quantum Reservoir Computing with Neutral Atoms on a Small, Complex, Medical
    Dataset." arXiv:2602.14641 (2026).  [QRC on Aquila; hardware-induced regularization vs emulation]
  - Wurtz, J. et al. (2023). Aquila / Bloqade neutral-atom platform.
  - Li, Q. et al. (2026, PRR 8 023028).  [the finance task anchor; shared across all tracks]
  - QuEra QRC-tutorials: github.com/QuEraComputing/QRC-tutorials  [Bloqade reference notebooks]
================================================================================
