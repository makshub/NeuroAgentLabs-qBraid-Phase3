#!/usr/bin/env python3
"""
cloud_runs/figure_emerald_correlator_diagnostic.py
====================================================
Diagnostic figure: are the shot-based correlator features extracted from the real IQM Emerald
modular runs (3x34, 3x50) distinguishable from pure shot noise, or does decoherence at this
depth/qubit-count wash them out to statistical noise around zero?

METHOD: for N=200 shots, a truly zero-mean quantity (e.g. a fully depolarized/maximally-mixed
qubit) has expectation-value estimates with standard deviation 1/sqrt(200) = 0.0707 from shot
noise ALONE, with no real physical signal required to produce that spread. If the OBSERVED
spread of a correlator set is close to 0.0707, that set is statistically indistinguishable from
noise. If it's meaningfully above 0.0707, real structure survived beyond what shot noise alone
would produce.

DATA: emerald_modular_Q34x3_20260713T231653_73b6Z.npz, emerald_modular_Q50x3_20260713T233311_06a8Z.npz
(3 real hardware modules each, aggregated). NOT a forecast-quality check -- this only asks
whether the raw correlators carry any signal at all before they ever reach the Ridge readout.

version: 1.0.0
CHANGELOG
  1.0.0  (2026-07-13) initial: box-plot comparison of |Z| and |ZZ| correlator magnitudes for
         Q34 and Q50 modular runs against the theoretical shot-noise floor.

ONE-LINE RUN:
  python cloud_runs/figure_emerald_correlator_diagnostic.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SHOTS = 200
NOISE_FLOOR = 1.0 / np.sqrt(SHOTS)


def load_all(path, Q):
    d = np.load(path, allow_pickle=True)
    z, zz = [], []
    for i in range(3):
        feat = d[f"module_{i}"]
        z.append(feat[:Q])
        zz.append(feat[Q:])
    return np.concatenate(z), np.concatenate(zz)


def main():
    here = Path(__file__).resolve().parent
    z34, zz34 = load_all(here / "emerald_modular_Q34x3_20260713T231653_73b6Z.npz", 34)
    z50, zz50 = load_all(here / "emerald_modular_Q50x3_20260713T233311_06a8Z.npz", 50)

    data = [np.abs(z34), np.abs(zz34), np.abs(z50), np.abs(zz50)]
    labels = ["Q=34\n<Z_i>\n(102 total qubits)", "Q=34\n<Z_i Z_j>\n(102 total qubits)",
              "Q=50\n<Z_i>\n(150 total qubits)", "Q=50\n<Z_i Z_j>\n(150 total qubits)"]
    colors = ["#2a9d8f", "#e76f51", "#2a9d8f", "#e76f51"]

    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    bp = ax.boxplot(data, labels=labels, patch_artist=True, showfliers=False, widths=0.55)
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)

    ax.axhline(NOISE_FLOOR, color="#444444", ls="--", lw=1.4, zorder=1)
    ax.text(4.35, NOISE_FLOOR, f"  shot-noise floor\n  (1/\u221a200 = {NOISE_FLOOR:.3f})",
            va="center", fontsize=9, color="#444444")

    ax.set_ylabel("|correlator value|", fontsize=11)
    ax.set_title("IQM Emerald modular runs: correlator magnitude vs shot-noise floor\n"
                 "(3 real hardware modules per size, 200 shots each, ring/L=5/Trotter=1)",
                 fontsize=11.5)
    ax.set_ylim(0, 0.30)
    ax.grid(True, axis="y", alpha=0.25)

    footnote = ("Single-qubit <Z_i> sits clearly above the shot-noise floor at both sizes (real signal survives).\n"
                "Pairwise <Z_i Z_j> sits at or barely above the floor at both sizes (statistically close to noise) -- "
                "not yet forecast-tested.")
    fig.text(0.5, -0.02, footnote, ha="center", fontsize=8.3, color="#555555")

    fig.tight_layout()
    out = here / "figures" / "emerald_correlator_diagnostic.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
