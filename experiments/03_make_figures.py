#!/usr/bin/env python3
"""
experiments/03_make_figures.py
------------------------------
Render the scaling-study figures from data/processed/study_results.json:
  fig1_esp_frontier.png   ESP max-diff over (L,M) -- the feasibility frontier
  fig2_qlike_heatmap.png  test QLIKE (correlator readout) over (L,M), vs HAR line
  fig3_memory_profiles.png linear memory profile C_k per cell
  fig4_qlike_vs_capacity.png  QLIKE vs nonlinear-capacity balance (tests H3)
  fig5_poly_vs_corr.png   classical-product vs quantum-correlator QLIKE per cell (H4)

    python experiments/03_make_figures.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "config"))
import data_config as dcfg   # noqa: E402

OUT = dcfg.PROCESSED_DIR / "figures"; OUT.mkdir(parents=True, exist_ok=True)


def main():
    p = dcfg.PROCESSED_DIR / "study_results.json"
    if not p.exists():
        sys.exit("run experiments/02_run_grid.py first.")
    d = json.loads(p.read_text())
    har = d["har_qlike"]; emap = d["esp_map"]
    cells = [c for c in d["cells"] if not c["infeasible"]]   # figs 2-5 need task results

    # fig1 ESP frontier
    fig, ax = plt.subplots(figsize=(5, 4))
    for e in emap:
        c = {"clean": "#1a9850", "ok": "#fdae61", "infeasible": "#d73027"}[e["tier"]]
        ax.scatter(e["L"], e["M"], s=560, c=c, edgecolors="k")
        ax.text(e["L"], e["M"], f"{e['esp']:.2f}\ng{e.get('best_g','?')}", ha="center",
                va="center", fontsize=7)
    ax.set_xlabel("input lags L"); ax.set_ylabel("memory qubits M")
    ax.set_title("ESP-feasibility frontier vs g=h/J\n(green<0.05, amber<0.10, red infeasible; label=ESP @ best g)")
    fig.tight_layout(); fig.savefig(OUT / "fig1_esp_frontier.png", dpi=130); plt.close(fig)

    # fig2 QLIKE heatmap (corr) over (L,M)
    Ls = sorted({c["L"] for c in cells}); Ms = sorted({c["M"] for c in cells})
    grid = np.full((len(Ms), len(Ls)), np.nan)
    for c in cells:
        grid[Ms.index(c["M"]), Ls.index(c["L"])] = c["task"]["primary_qlike"]
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="viridis_r")
    ax.set_xticks(range(len(Ls))); ax.set_xticklabels(Ls); ax.set_yticks(range(len(Ms))); ax.set_yticklabels(Ms)
    for i in range(len(Ms)):
        for j in range(len(Ls)):
            if not np.isnan(grid[i, j]):
                ax.text(j, i, f"{grid[i,j]:.3f}", ha="center", va="center", color="w", fontsize=9)
    ax.set_xlabel("input lags L"); ax.set_ylabel("memory qubits M")
    lit = har*0.92
    ax.set_title(f"Test QLIKE (primary readout)\nHAR-RV={har:.4f}  Li et al. target={lit:.4f} (lower=better)")
    fig.colorbar(im, ax=ax, label="QLIKE"); fig.tight_layout()
    fig.savefig(OUT / "fig2_qlike_heatmap.png", dpi=130); plt.close(fig)

    # fig3 memory profiles
    fig, ax = plt.subplots(figsize=(6, 4))
    for c in cells:
        prof = c["capacity"]["memory_profile"]
        ax.plot(range(1, len(prof) + 1), prof, marker="o", ms=3, label=f"L{c['L']}M{c['M']}")
    ax.set_xlabel("delay k"); ax.set_ylabel("C_k (linear recall)")
    ax.set_title("Linear memory profile per cell"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT / "fig3_memory_profiles.png", dpi=130); plt.close(fig)

    # fig4 QLIKE vs capacity balance (H3)
    fig, ax = plt.subplots(figsize=(5, 4))
    for c in cells:
        ax.scatter(c["capacity"]["balance_corr"], c["task"]["primary_qlike"], s=80)
        ax.annotate(f"L{c['L']}M{c['M']}", (c["capacity"]["balance_corr"], c["task"]["primary_qlike"]),
                    fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.axhline(har, color="r", ls="--", label=f"HAR {har:.3f}")
    ax.axhline(har*0.92, color="g", ls=":", label=f"Li target {har*0.92:.3f}")
    ax.set_xlabel("capacity balance C2/(MC+C2)"); ax.set_ylabel("test QLIKE")
    ax.set_title("QLIKE vs memory-nonlinearity balance (H3)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "fig4_qlike_vs_capacity.png", dpi=130); plt.close(fig)

    # fig5 poly vs corr per cell (H4)
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = [f"L{c['L']}M{c['M']}" for c in cells]; x = np.arange(len(cells)); w = 0.26
    ax.bar(x - w, [c["task"]["poly"]["qlike"] for c in cells], w, label="classical <Zi><Zj>")
    ax.bar(x,     [c["task"]["corr"]["qlike"] for c in cells], w, label="quantum <ZiZj>")
    ax.bar(x + w, [c["task"]["select"]["qlike"] for c in cells], w, label="pooled+selected")
    ax.axhline(har, color="r", ls="--", label=f"HAR {har:.3f}")
    ax.axhline(har*0.92, color="g", ls=":", label=f"Li target {har*0.92:.3f}")
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel("test QLIKE")
    ax.set_title("Readout comparison vs baselines (H4)"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "fig5_poly_vs_corr.png", dpi=130); plt.close(fig)

    print(f"[figures] wrote 5 PNGs to {OUT}")
    for f in sorted(OUT.glob("*.png")): print("   ", f.name)


if __name__ == "__main__":
    main()
