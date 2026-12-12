# Quantum Reservoir Volatility Forecaster (qBraid Skill)

**Capability.** Build a quantum reservoir (transverse-field Ising, reset-and-write,
5–15 qubits), read out linear `<Zi>`/`<ZiZj>` features, and forecast next-month log
realized volatility of the S&P 500 — benchmarked against persistence and HAR-RV, and
optionally validated on the qBraid QIR statevector device.

## Run
```bash
python skill/qrc_skill.py                 # simulator forecast + baseline (QLIKE)
python skill/qrc_skill.py --device-check  # also validate one window on qbraid:qbraid:sim:qir-sv
```

## Inputs
- `data/sp500_logRV.npz` (log realized volatility, train/test split)
- `data/processed/sp500_exog.npz` (returns, downside semivariance)

## Outputs
- Console: test QLIKE for QRC vs persistence; optional device-vs-simulator feature correlation
- `qrc_skill_xai.txt` (plain-language explanation + results)

## How it works
1. Angle-encode 3 channels (train-only scaling) into the reservoir input qubits.
2. Reset-and-write transverse-field Ising evolution; measure `<Zi>` and `<ZiZj>`.
3. Ridge readout trained on TRAIN months predicts next-month logRV.
4. Benchmark QLIKE vs persistence (and HAR-RV in the full `t1_financial/` pipeline).
5. `--device-check` runs the same reservoir circuit on qBraid's `qir-sv` device and
   confirms device features match the simulator.

## Engines
- `reservoir/qrc_engine.py` — density-matrix QRC (N ≤ 13, GPU-aware)
- `reservoir/sv_engine.py` — B2 statevector QRC (N = 15–20, parallel trajectories)
- `reservoir/noise_engine.py` — depolarizing + amplitude-damping noise models

> Note: confirm this folder matches qBraid's current Skill packaging spec before submission;
> the entry point (`qrc_skill.py`) and this manifest are structured to be agent-executable.
