# Modular quantum reservoir for volatility forecasting

A quantum reservoir is a driven many-body system. You push a time series in, let the natural dynamics run, and read out a rich nonlinear feature set. The dynamics are never trained; only the readout is fitted. That makes it one of the few quantum models honest enough to run and measure today, because a gain cannot hide inside a large number of trained parameters.

This repository is the Phase 3, Track A submission to the qBraid, MITRE and Jones Trading Global Industry Challenge 2026, with everything needed to reproduce every headline number.

## The task

Forecast one month ahead realised volatility of the S&P 500, scored with QLIKE on realised variance, where lower is better. Test split: 206 months, identical for every model.

## Headline results

| Model | QLIKE | Against the HAR-RV benchmark |
|---|---|---|
| HAR-RV (standard financial benchmark) | 0.3209 | |
| Echo state network (best classical baseline) | 0.3080 | 4.0% better |
| Qudit reservoir, 4 levels and 4 units | **0.1719** | **46.4% better** |
| Qudit reservoir, 2 levels and 6 units | 0.1753 | 45.4% better |
| Qudit reservoir, 2 levels and 8 units | 0.1774 | 44.7% better |

Each figure is the mean of 8 seeds with a 95% confidence interval, on the same test split.

The best configuration used 4 levels per unit rather than more units, so the gain came from the dimension of each unit, not from making the reservoir wider. That is the result we care about most.

## Real hardware

The architecture was also run on superconducting processors: a zero-spend viability frontier on Rigetti, then modules on IQM Emerald at 53, 102 and 150 qubits, with a 2000-shot noise-floor check showing the pairwise correlations sit above the noise floor.

## How to reproduce it

**[README_REPRODUCTION.md](README_REPRODUCTION.md)** gives a reviewer everything: environment setup, the exact one-line command for each locked result, the file each command writes, and the value that should appear there.

```
conda create -n qnn_env python=3.11
conda activate qnn_env
pip install numpy scipy pandas matplotlib scikit-learn arch torch qiskit qiskit-aer "qbraid>=0.11"
```

Classical-simulation results run locally or on the qBraid free tier. Hardware steps need routed credits, with the cost of each quoted inline.

## Where the numbers live

| File | Holds |
|---|---|
| `logs/scaling_ladder.csv` | one row per rung: QLIKE, split, provenance |
| `logs/d_ladder_run.jsonl` | one record per run, per-seed values and confidence intervals |
| `docs/` | the manuscripts and figures |
| `skill/` | two independently runnable packages: the cloud scaling ladder, and a one-command reservoir forecast demo |

## Related work

- [qml-preliminary-results-public](https://github.com/makshub/qml-preliminary-results-public), the wider research programme on quantum machine learning for small, high-dimensional data
- [neuroquantum-admet-submission](https://github.com/makshub/neuroquantum-admet-submission), quantum kernels for drug properties, with results on an IQM processor
