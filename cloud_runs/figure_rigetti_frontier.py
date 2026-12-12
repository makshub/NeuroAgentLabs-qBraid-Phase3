#!/usr/bin/env python3
"""
cloud_runs/figure_rigetti_frontier.py
======================================
Figure: projected circuit survival (fidelity) vs reservoir size Q, for the Rigetti Cepheus-1-108Q
frontier sweep (local_rigetti_discovery_frontier.py). Shows WHY the locked all-to-all cell is dead
at any size, and WHERE the sparse (ring/nn) alternative actually tops out -- with the modular
3x34=102 recommendation marked directly on the chart.

DATA PROVENANCE (be honest: measured vs reconstructed) -----------------------------------------
The frontier sweep only prints the LARGEST viable Q per (coupling, L, Trotter) setting -- not the
fidelity at every intermediate Q. The full per-Q curves below are RECONSTRUCTED from the exact
2-qubit-gate-count scaling law, fit through the real measured points (run 20260713T071721_52e9Z,
2q error = 0.009, published). This is not extrapolation-by-eyeball -- each fit is validated:
  - nn/L5/T1:  2q(Q) = 10*Q - 10   fits (30,290) and (50,490) EXACTLY (zero residual)
  - ring/L5/T1: 2q(Q) = 10*Q       fits (30,300) and (50,500) EXACTLY (zero residual)
  - all/L5/T1:  2q(Q) = 4.5*Q**2   fit from the single point (10,450); INDEPENDENTLY predicts Q=12
                already fails (<1%), which matches the measured frontier (max viable Q=10) exactly.
MEASURED points are plotted as filled markers; the connecting curve is the reconstruction. The
original locked production cell (all-to-all, L=22, Trotter=2) is NOT on this chart -- its real
D0-measured fidelity is 2.2e-66 at Q=20 (run 20260713T065834_39fbZ), i.e. already off any sane
log axis. Noted as a caption/annotation instead of a plotted point.

ANCHORING: 2q error = 0.009 (CB.PUBLISHED_2Q_ERR['aws:rigetti:qpu:cepheus-1-108q']); floor = 0.01
(CB.RIGETTI_DISCOVERY['sweep']['fid_floor']). If either changes upstream, regenerate this figure.

version: 1.1.3
CHANGELOG
  1.1.3  (2026-12-13) docstring wording only; no logic changed.
  1.1.2  (2026-07-13) FIX crash on Milan's machine: v1.1.1 hardcoded the savefig path to
         /mnt/user-data/outputs/... -- a path that exists only in a Linux sandbox, not on Windows,
         raised FileNotFoundError on save. Now writes to <repo>/cloud_runs/figures/ (relative to
         this file's own location via pathlib), works on any machine. No other logic changed.
  1.1.1  (2026-07-13) initial: fidelity-vs-Q figure for the Rigetti frontier sweep, log y-axis,
         measured points + validated analytic reconstruction, floor line, 3x34 module recommendation
         annotated directly on the chart.

ONE-LINE RUN:
  python cloud_runs/figure_rigetti_frontier.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ---- anchors (mirror config_baseline_db.py; keep in sync manually if this isn't imported there) ----
ERR   = 0.009     # published Cepheus 2q gate error (D0 run 20260713T065834_39fbZ)
FLOOR = 0.01      # hardware-viable survival floor (RIGETTI_DISCOVERY['sweep']['fid_floor'])

# ---- exact 2q-gate-count scaling laws, fit through real measured points (see docstring) ----
def two_q_nn(Q):   return 10.0 * Q - 10.0
def two_q_ring(Q): return 10.0 * Q
def two_q_all(Q):  return 4.5 * Q**2

def fid(two_q, err=ERR):
    return (1.0 - err) ** two_q

# ---- real measured points (frontier sweep, run 20260713T071721_52e9Z) ----
MEASURED = [
    # (coupling, Q, fid_reported)
    ("all",  10, 1.7e-2),
    ("ring", 30, 6.6e-2),
    ("ring", 50, 1.1e-2),
    ("nn",   30, 7.3e-2),
    ("nn",   50, 1.2e-2),
]

COLORS = {"all": "#d1495b", "ring": "#4c72b0", "nn": "#2a9d8f"}
LABELS = {"all": "all-to-all (L=5, T=1)", "ring": "ring (L=5, T=1)", "nn": "nearest-neighbor (L=5, T=1)"}
CURVE_FN = {"all": two_q_all, "ring": two_q_ring, "nn": two_q_nn}

Q = np.linspace(6, 102, 400)

fig, ax = plt.subplots(figsize=(10, 6.5), dpi=150)

for coupling in ("all", "ring", "nn"):
    two_q = CURVE_FN[coupling](Q)
    f = fid(two_q)
    ax.plot(Q, f, color=COLORS[coupling], lw=2.2, label=LABELS[coupling], zorder=3)

for coupling, q, f in MEASURED:
    ax.scatter([q], [f], color=COLORS[coupling], s=90, zorder=5,
               edgecolor="white", linewidth=1.3,
               marker="o")

# floor line
ax.axhline(FLOOR, color="#444444", ls="--", lw=1.3, zorder=2)
ax.text(102, FLOOR * 1.25, "1% hardware-viable floor", ha="right", va="bottom",
        fontsize=9, color="#444444")

# competition target
ax.axvline(102, color="#888888", ls=":", lw=1.3, zorder=1)
ax.text(102, 0.55, "  102 qubits\n  (competition target)", fontsize=9, color="#555555",
        ha="left", va="center")

# annotate the peak (single-reservoir ceiling)
ax.annotate("measured peak: Q=50\nsingle-reservoir ceiling\n(~1.1-1.2%, thin margin)",
            xy=(50, 0.0115), xytext=(58, 0.09),
            fontsize=8.5, color="#333333",
            arrowprops=dict(arrowstyle="->", color="#666666", lw=1))

# annotate the recommended module size
q34_fid = fid(two_q_nn(34))
ax.annotate("recommended module: Q=34\n(~5% margin) x3 = 102 total",
            xy=(34, q34_fid), xytext=(20, 0.30),
            fontsize=8.5, color="#1b5e56",
            arrowprops=dict(arrowstyle="->", color="#2a9d8f", lw=1))

ax.scatter([34], [q34_fid], marker="*", s=260, color="#f4a261", edgecolor="#7a4a12",
           linewidth=1, zorder=6, label="proposed module (Q=34, nn)")

ax.set_yscale("log")
ax.set_ylim(1e-4, 1.3)
ax.set_xlim(4, 108)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y*100:g}%" if y >= 1e-4 else ""))
ax.set_xlabel("Reservoir size Q (qubits)", fontsize=11)
ax.set_ylabel("Projected circuit survival  (1-\u03b5)$^{2q\\,gates}$   [log scale]", fontsize=11)
ax.set_title("Rigetti Cepheus-1-108Q: circuit survival vs reservoir size\n"
             "\u03b5 = 0.009 (published 2q error)  |  filled dots = measured  |  lines = validated reconstruction",
             fontsize=11.5)
ax.legend(loc="lower left", fontsize=9, framealpha=0.9)
ax.grid(True, which="major", alpha=0.25)
ax.grid(True, which="minor", alpha=0.1)

footnote = ("Locked production cell (all-to-all, L=22, Trotter=2) is off this chart entirely: "
            "measured 2.2\u00d710\u207b\u2076\u2076 at Q=20 (run 20260713T065834_39fbZ).\n"
            "Curves for ring/nn are exact fits through 2 real measured points each (zero residual); "
            "all-to-all fit from 1 point, independently validated against the measured Q=12 failure.")
fig.text(0.5, -0.02, footnote, ha="center", fontsize=7.8, color="#555555", wrap=True)

fig.tight_layout()

# FIX (v1.1.2): write relative to this script's own location, not a hardcoded sandbox path.
OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(exist_ok=True)
OUT_PATH = OUT_DIR / "rigetti_frontier_Q6_102.png"
fig.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
print(f"saved -> {OUT_PATH}")
