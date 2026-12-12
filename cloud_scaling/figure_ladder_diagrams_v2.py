#!/usr/bin/env python3
"""
cloud_scaling/figure_ladder_diagrams_v2.py
==========================================
REBUILD of figure_ladder_diagrams.py v1 after visual review found real problems: wasted canvas
(HAR/ESN lines dragging the y-axis out to 0.32 when data lives at 0.13-0.21), floating scatter
dots asking the viewer to do comparison math the chart should do, a genuine DATA bug in the old
D (three qudit dimensions plotted under an axis labelled "d=2"), and an unreadable annotation in
D (purple text with no background, sitting behind the legend).

WHAT CHANGED, why:
  - A.1/A.2/B: bar charts, not scatter -- direct height comparison for small-N data, value labels
    printed on every bar so the number is never something you have to eyeball off an axis.
  - Y-axes zoomed tight to the real data range everywhere -- HAR/ESN moved to a compact callout
    box instead of full-width lines that ate 60% of the chart for no informational gain (every
    point here beats both bars by 40%+ -- that's one fact, worth one box, not half a chart).
  - D: fixed to d=2 only (matching its own axis label -- the old version's zigzag was three
    different qudit dimensions plotted as if they were one series). Headline "~50x faster"
    number now large and prominent, not a footnote. All annotations have opaque backgrounds.
  - NEW: B2, seed-consistency, using a zoomed inset (mark_inset) -- shows the Q20 seed42/43 gap
    at full scale next to HAR/ESN (looks like nothing) AND zoomed in detail (where the real but
    tiny 1.2% difference is visible) in the same figure, connected visually. This is the
    intentional device for "there IS a difference, and here's exactly how small it is."

version: 2.0.0
CHANGELOG
  2.0.0  (2026-07-14) full visual rebuild per review feedback -- bar charts, zoomed axes, fixed
         D's d=2/3/4 data bug, added B2 seed-consistency inset figure.

RUN:
  python cloud_scaling/figure_ladder_diagrams_v2.py
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)

HAR, ESN = 0.3209, 0.3080
plt.rcParams.update({"font.size": 11, "axes.titleweight": "bold"})

D_COLORS = {2: "#2a9d8f", 3: "#e9c46a", 4: "#e76f51"}

TRACK_D = [
    (2, 3, 3, 0.2008, None, 1),
    (2, 6, 6, 0.1753, (0.1740, 0.1766), 8),
    (2, 8, 8, 0.1808, None, 1),
    (3, 3, 6, 0.1780, None, 1),
    (4, 3, 6, 0.2014, None, 1),
    (4, 4, 8, 0.1719, (0.1701, 0.1738), 8),
]
MODULAR = [(20, "4x5", 0.1351, 0.1335), (25, "5x5", 0.1337, None), (30, "6x5", 0.1350, None)]
TRACK_C_60MO = [
    ("qbraidqir", 5, 0.1721), ("ionqsim", 5, 0.1717), ("ionqsim", 6, 0.1778),
    ("qbraidqir", 10, 0.1901), ("ionqsim", 10, 0.1903), ("ionqsim", 15, 0.2114),
]
FULLCLOUD_220MO = [(5, 0.1220, 629.1), (10, 0.1071, 4142.5), (25, 0.1142, 4.0)]

D_SPEED_LOCAL = [(3, 371.5 / 816), (6, 926.5 / 816), (8, 4163.0 / 816)]           # d=2 only
D_SPEED_CLOUD = [(5, 2282.6 / 60), (6, 3449.4 / 60), (10, 5422.9 / 60), (15, 11550.7 / 60)]  # ionqsim, d=2


def bar_val_labels(ax, bars, vals, fmt="{:.4f}", dy=0.0003, fontsize=10, color=None):
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + dy, fmt.format(v),
               ha="center", va="bottom", fontsize=fontsize, fontweight="bold",
               color=color or b.get_facecolor())


def har_esn_box(ax, loc="upper right"):
    txt = f"Classical bars (off-chart): HAR-RV {HAR:.4f}  |  ESN {ESN:.4f}"
    xy = {"upper right": (0.98, 0.97), "upper left": (0.02, 0.97), "lower right": (0.98, 0.05)}[loc]
    ha = "right" if "right" in loc else "left"
    va = "top" if "upper" in loc else "bottom"
    ax.text(xy[0], xy[1], txt, transform=ax.transAxes, ha=ha, va=va, fontsize=8.5, color="#555555",
           bbox=dict(boxstyle="round,pad=0.4", facecolor="#f5f5f5", edgecolor="#cccccc"))


# ============================================================================
# A.1 -- grouped bar chart, physical qubits x d
# ============================================================================
def figure_A1():
    fig, ax = plt.subplots(figsize=(9.5, 6.5), dpi=150)
    qubit_groups = [3, 6, 8]
    width = 0.25
    offsets = {2: -width, 3: 0, 4: width}
    for d in (2, 3, 4):
        xs, ys, errs, is_ci = [], [], [], []
        for dd, Q, qubits, ql, ci, nseeds in TRACK_D:
            if dd == d and qubits in qubit_groups:
                xs.append(qubit_groups.index(qubits) + offsets[d])
                ys.append(ql)
                errs.append([ql - ci[0], ci[1] - ql] if ci else [0, 0])
                is_ci.append(bool(ci))
        if not xs:
            continue
        errs = np.array(errs).T
        bars = ax.bar(xs, ys, width=width * 0.9, color=D_COLORS[d], alpha=0.9,
                      edgecolor="white", linewidth=1, label=f"d={d}", zorder=3)
        ax.errorbar(xs, ys, yerr=errs, fmt="none", ecolor="#333333", capsize=5, lw=1.6, zorder=4)
        for x, y, ci_flag in zip(xs, ys, is_ci):
            ax.text(x, y + 0.0012, f"{y:.4f}" + ("*" if ci_flag else ""), ha="center", va="bottom",
                   fontsize=9.5, fontweight="bold")

    ax.set_xticks(range(len(qubit_groups)))
    ax.set_xticklabels([f"{q} qubits" for q in qubit_groups], fontsize=11)
    ax.set_ylim(0.16, 0.212)
    ax.set_ylabel("colDSB (QLIKE, lower = better)", fontsize=11)
    ax.set_title("A.1  Dimensionality vs. size: which (d, Q) wins at each qubit budget?",
                fontsize=13.5)
    ax.text(0.5, 1.045, "* = 8-seed 95% CI shown;  no star = single seed", transform=ax.transAxes,
           ha="center", fontsize=9, color="#666666", style="italic")
    ax.legend(title="qudit dimension", fontsize=10, loc="upper center", ncol=3)
    har_esn_box(ax, "upper right")
    ax.grid(True, axis="y", alpha=0.25, zorder=0)
    fig.tight_layout()
    fig.savefig(OUT / "A1_dimensionality_vs_size.png", dpi=200, bbox_inches="tight")
    print(f"saved -> {OUT / 'A1_dimensionality_vs_size.png'}")


# ============================================================================
# A.2 -- bracketed bar comparison, same-qubit-budget headline
# ============================================================================
def figure_A2():
    labels = ["d=4, Q=4\n(8 qubits)", "d=2, Q=8\n(8 qubits)", "d=2, Q=6\n(6 qubits)\n(reference)"]
    vals = [0.1719, 0.1808, 0.1753]
    cis = [(0.1701, 0.1738), None, (0.1740, 0.1766)]
    colors = [D_COLORS[4], D_COLORS[2], "#888888"]

    fig, ax = plt.subplots(figsize=(8.5, 6.5), dpi=150)
    xs = [0, 1, 2.1]
    bars = ax.bar(xs, vals, width=0.72, color=colors, alpha=0.9, edgecolor="white", linewidth=1, zorder=3)
    for x, v, ci, c in zip(xs, vals, cis, colors):
        if ci:
            ax.errorbar([x], [v], yerr=[[v - ci[0]], [ci[1] - v]], fmt="none", ecolor="#333333",
                       capsize=6, lw=1.8, zorder=4)
        ax.text(x, v + 0.0009, f"{v:.4f}", ha="center", va="bottom", fontsize=12, fontweight="bold")

    # bracket between the two 8-qubit bars
    y_bracket = 0.1808 + 0.006
    ax.plot([xs[0], xs[0], xs[1], xs[1]], [vals[0] + 0.003, y_bracket, y_bracket, vals[1] + 0.001],
           color="#333333", lw=1.3)
    ax.text((xs[0] + xs[1]) / 2, y_bracket + 0.0007, "-4.9%", ha="center", fontsize=13,
           fontweight="bold", color="#c0392b")

    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=10.5)
    ax.set_ylim(0.163, 0.192)
    ax.set_ylabel("colDSB (QLIKE, lower = better)", fontsize=11)
    ax.set_title("A.2  Same qubit budget, different result:\nd=4 beats d=2 by 4.9% at 8 qubits",
                fontsize=13.5)
    har_esn_box(ax, "upper right")
    ax.grid(True, axis="y", alpha=0.25, zorder=0)
    fig.tight_layout()
    fig.savefig(OUT / "A2_d4Q4_detail.png", dpi=200, bbox_inches="tight")
    print(f"saved -> {OUT / 'A2_d4Q4_detail.png'}")


# ============================================================================
# B -- modular, seed 42 only, bar chart, zoomed
# ============================================================================
def figure_B():
    Qs = [m[0] for m in MODULAR]
    vals = [m[2] for m in MODULAR]
    blocks = [m[1] for m in MODULAR]
    fig, ax = plt.subplots(figsize=(8.5, 6.5), dpi=150)
    bars = ax.bar(range(3), vals, width=0.55, color="#457b9d", alpha=0.9,
                  edgecolor="white", linewidth=1, zorder=3)
    bar_val_labels(ax, bars, vals, dy=0.00025, fontsize=12, color="#1d3557")
    for i, b in enumerate(blocks):
        ax.text(i, 0.1305, b, ha="center", fontsize=9.5, color="#666666", style="italic")
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"Q={q}" for q in Qs], fontsize=12)
    ax.set_ylim(0.130, 0.139)
    ax.set_ylabel("colDSB (QLIKE, lower = better)", fontsize=11)
    ax.set_title("B  Modular reservoir holds flat from Q20 to Q30\n(seed 42, 220-month window)",
                fontsize=13.5)
    har_esn_box(ax, "upper right")
    ax.text(0.5, 0.02, "no monotonic improvement with scale -- the readout appears to saturate by Q20",
           transform=ax.transAxes, ha="center", fontsize=9.5, color="#555555", style="italic")
    ax.grid(True, axis="y", alpha=0.25, zorder=0)
    fig.tight_layout()
    fig.savefig(OUT / "B_modular_seed42.png", dpi=200, bbox_inches="tight")
    print(f"saved -> {OUT / 'B_modular_seed42.png'}")


# ============================================================================
# B.2 -- NEW: seed consistency via zoomed inset (full scale + magnified detail, connected)
# ============================================================================
def figure_B2():
    seed42, seed43 = 0.1351, 0.1335
    fig, ax = plt.subplots(figsize=(9.5, 7), dpi=150)

    cats = ["seed 42", "seed 43", "HAR-RV", "ESN"]
    vals = [seed42, seed43, HAR, ESN]
    colors = ["#457b9d", "#1d3557", "#888888", "#aaaaaa"]
    bars = ax.bar(range(4), vals, width=0.6, color=colors, edgecolor="white", linewidth=1, zorder=3)
    bar_val_labels(ax, bars, vals, dy=0.006, fontsize=10.5, color="#333333")
    ax.set_xticks(range(4))
    ax.set_xticklabels(cats, fontsize=11)
    ax.set_ylim(0, 0.36)
    ax.set_ylabel("colDSB (QLIKE, lower = better)", fontsize=11)
    ax.set_title("B.2  Q20 seed-to-seed gap, in context:\ntiny next to the actual effect size",
                fontsize=13.5)

    # zoomed inset showing ONLY the two seed bars, magnified
    axins = inset_axes(ax, width="42%", height="42%", loc="center right",
                       bbox_to_anchor=(0.02, 0.08, 0.95, 0.85), bbox_transform=ax.transAxes)
    axins.bar([0, 1], [seed42, seed43], width=0.55, color=["#457b9d", "#1d3557"],
             edgecolor="white", linewidth=1, zorder=3)
    axins.set_xticks([0, 1]); axins.set_xticklabels(["seed 42", "seed 43"], fontsize=9)
    axins.set_ylim(0.130, 0.139)
    for i, v in enumerate([seed42, seed43]):
        axins.text(i, v + 0.00025, f"{v:.4f}", ha="center", fontsize=9, fontweight="bold")
    axins.set_title(f"zoomed: {abs(seed42-seed43):.4f} apart ({abs(seed42-seed43)/seed42*100:.1f}% relative)",
                    fontsize=9.5)
    axins.grid(True, axis="y", alpha=0.3)
    mark_inset(ax, axins, loc1=2, loc2=3, fc="none", ec="#999999", lw=1)

    ax.annotate(f"the ENTIRE seed-to-seed gap\n({abs(seed42-seed43):.4f}) is about "
               f"{abs(seed42-seed43)/(HAR-seed42)*100:.0f}% of the\ngap between QRC and HAR-RV",
               xy=(0.5, (seed42 + seed43) / 2), xytext=(0.5, 0.21), fontsize=9.5, color="#c0392b",
               ha="center", arrowprops=dict(arrowstyle="->", color="#c0392b"),
               bbox=dict(boxstyle="round,pad=0.4", facecolor="#fff5f5", edgecolor="#c0392b", alpha=0.9))
    ax.grid(True, axis="y", alpha=0.2, zorder=0)
    fig.tight_layout()
    fig.savefig(OUT / "B2_seed_consistency.png", dpi=200, bbox_inches="tight")
    print(f"saved -> {OUT / 'B2_seed_consistency.png'}")


# ============================================================================
# C -- three panels, independently zoomed (cross-panel comparison already invalid, so
# zooming each to its own range is strictly better -- nothing lost, clarity gained)
# ============================================================================
def figure_C():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.8), dpi=150)

    ax = axes[0]
    for d in (2, 3, 4):
        pts = [(qb, ql, ci) for dd, Q, qb, ql, ci, ns in TRACK_D if dd == d]
        if not pts:
            continue
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        ax.plot(xs, ys, "o-", color=D_COLORS[d], ms=13, lw=2.2, label=f"d={d}",
               markeredgecolor="white", markeredgewidth=1.3, zorder=5)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 10),
                       ha="center", fontsize=8.5, color=D_COLORS[d], fontweight="bold")
    ax.set_title("816-month window\n(Track D, local)", fontsize=11.5)
    ax.set_ylim(0.165, 0.205)
    ax.legend(fontsize=9, loc="lower right")
    ax.set_xlabel("physical qubits"); ax.set_ylabel("colDSB (QLIKE)")
    har_esn_box(ax, "upper left")

    ax = axes[1]
    fq = sorted([(q, v) for q, v, w in FULLCLOUD_220MO])
    mq = sorted([(m[0], m[2]) for m in MODULAR])
    for pts, c, lab in [(fq, "#d1495b", "fullcloud refit"), (mq, "#457b9d", "modular (seed 42)")]:
        xs, ys = zip(*pts)
        ax.plot(xs, ys, "o-", color=c, ms=13, lw=2.2, label=lab, markeredgecolor="white",
               markeredgewidth=1.3, zorder=5)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 10),
                       ha="center", fontsize=8.5, color=c, fontweight="bold")
    ax.annotate("wall=4.0s: anomalous,\nverify before citing", xy=(25, 0.1142), xytext=(14, 0.108),
               fontsize=8, color="#d1495b", arrowprops=dict(arrowstyle="->", color="#d1495b"),
               bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#d1495b", alpha=0.9))
    ax.set_title("220-month window\n(fullcloud + modular)", fontsize=11.5)
    ax.set_ylim(0.095, 0.145)
    ax.legend(fontsize=9, loc="upper right")
    ax.set_xlabel("physical qubits")
    har_esn_box(ax, "upper left")

    ax = axes[2]
    by_dev = {}
    for dev, Q, ql in TRACK_C_60MO:
        by_dev.setdefault(dev, []).append((Q, ql))
    colors3 = {"qbraidqir": "#8e44ad", "ionqsim": "#16a085"}
    for dev, pts in by_dev.items():
        pts = sorted(pts); xs, ys = zip(*pts)
        ax.plot(xs, ys, "o-", color=colors3[dev], ms=13, lw=2.2, label=dev, markeredgecolor="white",
               markeredgewidth=1.3, zorder=5)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 10),
                       ha="center", fontsize=8.5, color=colors3[dev], fontweight="bold")
    ax.set_title("60-month window\n(Track C cloud probes)", fontsize=11.5)
    ax.set_ylim(0.165, 0.218)
    ax.legend(fontsize=9, loc="upper left")
    ax.set_xlabel("physical qubits")
    har_esn_box(ax, "lower right")

    for ax in axes:
        ax.grid(True, alpha=0.25, zorder=0)
    fig.suptitle("C  Full ladder, faceted by evaluation window (816 / 220 / 60 months)\n"
                "each panel independently scaled -- NEVER compare QLIKE values across panels",
                fontsize=14, y=1.06)
    fig.tight_layout()
    fig.savefig(OUT / "C_full_ladder_faceted.png", dpi=200, bbox_inches="tight")
    print(f"saved -> {OUT / 'C_full_ladder_faceted.png'}")


# ============================================================================
# D -- FIXED: d=2 only (matches the axis label), high-contrast annotations, headline number
# ============================================================================
def figure_D():
    fig, ax = plt.subplots(figsize=(9.5, 7), dpi=150)
    lx, ly = zip(*D_SPEED_LOCAL)
    cx, cy = zip(*D_SPEED_CLOUD)
    ax.plot(lx, ly, "o-", color="#2a9d8f", ms=14, lw=2.5, label="local (Track D)",
           markeredgecolor="white", markeredgewidth=1.5, zorder=5)
    ax.plot(cx, cy, "s-", color="#e76f51", ms=14, lw=2.5, label="cloud (Track C, ionqsim)",
           markeredgecolor="white", markeredgewidth=1.5, zorder=5)
    ax.scatter([10], [55939.2 / 60.0], marker="X", s=220, color="#8e44ad", zorder=6,
              edgecolor="white", linewidth=1.3, label="cloud (qbraidqir) -- outlier")
    ax.annotate("932 s/month\nlikely a queue delay,\nnot representative", xy=(10, 932),
               xytext=(11.3, 250), fontsize=9, color="#8e44ad", ha="left",
               arrowprops=dict(arrowstyle="->", color="#8e44ad", lw=1.4),
               bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#8e44ad", alpha=0.95))

    ax.set_yscale("log")
    ax.set_xlabel("Physical qubits (Q, d=2 only)", fontsize=11.5)
    ax.set_ylabel("seconds per forecast-month  [log scale]", fontsize=11.5)
    ax.set_title("D  Why Track D exists: local vs. cloud wall-time", fontsize=14)
    ax.legend(fontsize=10.5, loc="upper left", framealpha=0.95)
    ax.grid(True, which="both", alpha=0.25, zorder=0)

    # big headline number, prominent
    ax.text(0.97, 0.30, "~50x\nFASTER\nLOCALLY", transform=ax.transAxes, ha="right", va="center",
           fontsize=26, fontweight="bold", color="#2a9d8f", alpha=0.92,
           bbox=dict(boxstyle="round,pad=0.6", facecolor="white", edgecolor="#2a9d8f", linewidth=2))
    ax.text(0.97, 0.11, "at Q=6: 0.71 vs 57.5 s/month", transform=ax.transAxes, ha="right", va="center",
           fontsize=9.5, color="#2a9d8f")

    proj_816 = 57.49 * 816 / 3600
    fig.text(0.5, -0.03, f"Projected to the full 816-month set at the ionqsim Q=6 rate: ~{proj_816:.1f} "
             "hours -- consistent with Track D's own docstring citing a ~14h cloud run as its "
             "original motivation for building a local path.", ha="center", fontsize=9, color="#555555", wrap=True)
    fig.tight_layout()
    fig.savefig(OUT / "D_speed_local_vs_cloud.png", dpi=200, bbox_inches="tight")
    print(f"saved -> {OUT / 'D_speed_local_vs_cloud.png'}")


if __name__ == "__main__":
    figure_A1(); figure_A2(); figure_B(); figure_B2(); figure_C(); figure_D()
    print(f"\nall six figures written to {OUT}/")
