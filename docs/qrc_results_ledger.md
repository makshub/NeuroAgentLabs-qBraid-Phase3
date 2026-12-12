# NeuroAgent QRC — S&P 500 results ledger (internal tracking, NOT a paper artifact)

Updated: 2026-06-22. Reference machine (Intel i7, 4 phys / 8 logical cores).
Loss = variance-QLIKE (lower better). A QRC row is a real result only if it beats
persistence (0.3750), then HAR (0.3209), then the ESN (0.3080). Target ≤ 0.2198.

## Classical wall (locked, 8 seeds 42–49)

| model | QLIKE | role |
|---|---|---|
| train-mean | 0.9034 | trivial floor |
| GARCH(1,1) | 0.6323 | classical floor |
| persistence | 0.3750 | naive |
| LSTM (fixed) | 0.3694 | trained net |
| HAR-RV | 0.3209 | **BENCHMARK** |
| ESN / Li-RC | 0.3080 | best classical |
| QRC target | ≤ 0.2198 | our job |

## QRC runs

| date | engine | Q (D) | K | g | τ | selection | val QLIKE | TEST QLIKE | corr | r2 | vs HAR | vs persist | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 06-22 | qudit d=4 | 6 (4096) | 300 | 1.5 | 0.35 | none (single point) | — | 0.3165 | — | — | beats 1.4% | beats | NOT VALID — un-selected single point; do not cite |
| 06-22 | qudit d=4 | 6 (4096) | 300 | 1.5/2.0 × 0.30/0.40 | val-selected → 1.5, 0.30 | val QLIKE | 0.2096 | **0.3827** | 0.726 | 0.509 | −19.2% (worse) | loses | NOT A RESULT — large val→test gap |

## Convergence curve (48-month window proxy, g=1.5 τ=0.35, qudit d=4 Q=6)

| K | win-QLIKE | Δ |
|---|---|---|
| 100 | 0.4003 | — |
| 300 | 0.3624 | −0.0379 |
| 600 | 0.3202 | −0.0422 |

Still dropping at K=600 → K not converged at this operating point. Window value is a
proxy (read shape, not absolute).

## Open blockers (in priority order)

1. **val→test gap** — (g,τ) chosen on calm early months does not transfer to the
   crisis-laden test period. Highest leverage. (IN PROGRESS)
2. **K convergence** — curve still improving at K=600.
3. **QR2 ensemble** (τ + τ/2) — the literature's actual winning trick; we have only QR1.
4. **d=2 Q=12 vs d=4 Q=6** — the efficiency headline; only d=4 run so far.

## Signal note

corr 0.726 ≈ ESN's 0.750 → the QRC has real predictive signal. The loss is QLIKE
(spike under-prediction + non-transferring selection), not absence of signal.
