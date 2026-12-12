#!/usr/bin/env python3
"""
experiments/02_run_grid.py
--------------------------
Run the full scaling study: every ESP-feasible cell (tau-select, capacity, task vs
HAR for both readouts) plus an ESP-feasibility map over a wider (L,M) grid for the
frontier figure. Aggregates to data/processed/study_results.json (+ .csv) and writes
a study-level XAI summary. Then run 03_make_figures.py for the figures.

    python experiments/02_run_grid.py
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import scaling_lib as S   # noqa: E402


def main():
    xai_dir = Path(__file__).resolve().parent / "xai"
    xai_dir.mkdir(parents=True, exist_ok=True)
    task = S.load_task()

    # 1) ESP-feasibility map (min ESP over g x tau; short drive)
    print("[grid] ESP-feasibility map (sweeping g=h/J) ...")
    esp_map = []
    for (L, M) in S.ESP_MAP_GRID:
        e, g, t = S.best_esp(L, M)   # coarse/short map sweep
        tier = "clean" if e < S.ESP_CLEAN else "ok" if e < S.ESP_OK else "infeasible"
        esp_map.append({"L": L, "M": M, "N": L + M, "best_g": g, "best_tau": t,
                        "esp": e, "tier": tier})
        print(f"   L{L}M{M}(N{L+M}): best ESP={e:.3f} @g={g} tau={t} [{tier}]")

    # 2) full cells
    print("[grid] running feasible cells ...")
    cells = []
    for (L, M) in S.FEASIBLE_GRID:
        r = S.run_cell(L, M, task, xai_dir)
        cells.append(r)
        if r["infeasible"]:
            print(f"   L{L}M{M}(N{r['N']}) ESP={r['esp']:.3f} -> INFEASIBLE (skipped task)")
        else:
            t = r["task"]; st = t["standing"]
            print(f"   L{L}M{M}(N{r['N']}) g={r['g']} tau={r['tau']} ESP={r['esp']:.3f} | "
                  f"primary={t['primary']} QLIKE={t['primary_qlike']:.4f} | "
                  f"vs HAR {st['vs_har_pct']:+.1f}% [{st['status']}]")

    agg = {"har_qlike": task["har_qlike"], "baselines": task["baselines"],
           "esp_map": esp_map, "cells": cells}
    S.dcfg.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    (S.dcfg.PROCESSED_DIR / "study_results.json").write_text(json.dumps(agg, indent=2))

    # CSV (all three readouts + primary + full baseline standing)
    lines = ["L,M,N,g,tau,esp,esp_tier,MC_corr,C2_corr,balance,"
             "qlike_poly,qlike_corr,qlike_select,select_k,primary,primary_qlike,"
             "vs_persistence_pct,vs_har_pct,vs_li_pct,status"]
    for c in cells:
        if c["infeasible"]:
            lines.append(f"{c['L']},{c['M']},{c['N']},{c.get('g','NA')},{c['tau']},{c['esp']:.4f},"
                         f"INFEASIBLE," + ",".join(["NA"]*13)); continue
        cap, t, st = c["capacity"], c["task"], c["task"]["standing"]
        lines.append(f"{c['L']},{c['M']},{c['N']},{c['g']},{c['tau']},{c['esp']:.4f},{c['esp_tier']},"
                     f"{cap['MC_corr']:.3f},{cap['C2_corr']:.3f},{cap['balance_corr']:.3f},"
                     f"{t['poly']['qlike']:.4f},{t['corr']['qlike']:.4f},{t['select']['qlike']:.4f},"
                     f"{t['select']['k']},{t['primary']},{t['primary_qlike']:.4f},"
                     f"{st.get('vs_persistence_pct',float('nan')):.1f},{st['vs_har_pct']:.1f},"
                     f"{st['vs_li_pct']:.1f},{st['status']}")
    (S.dcfg.PROCESSED_DIR / "study_results.csv").write_text("\n".join(lines))

    # ---- baseline-aware aggregate XAI ----
    har = task["har_qlike"]; bl = task["baselines"]
    feasible = [c for c in cells if not c["infeasible"]]
    best = min(feasible, key=lambda c: c["task"]["primary_qlike"]) if feasible else None
    avg_cvp = float(np.mean([c["task"]["corr_vs_poly_pct"] for c in feasible])) if feasible else 0.0

    # per-cell standing table
    hdr = f"  {'cell':<8}{'primary':<8}{'QLIKE':>8}{'vs HAR':>9}{'vs Li':>9}   status"
    tlines = [hdr, "  " + "-"*70]
    for c in cells:
        if c["infeasible"]:
            tlines.append(f"  L{c['L']}M{c['M']:<5}{'-':<8}{'-':>8}{'-':>9}{'-':>9}   INFEASIBLE"); continue
        t = c["task"]; st = t["standing"]
        tlines.append(f"  L{c['L']}M{c['M']:<5}{t['primary']:<8}{t['primary_qlike']:>8.4f}"
                      f"{st['vs_har_pct']:>+8.1f}%{st['vs_li_pct']:>+8.1f}%   {st['status']}")
    cell_table = "\n".join(tlines)

    if best:
        bt = best["task"]; bst = bt["standing"]
        ladder = S.B.ordered_ladder(har, persistence=bl["persistence"], train_mean=bl["train_mean"])
        ladder_txt = S.B.render_ladder(bt["primary_qlike"], ladder)
        verdict = (f"Best cell L{best['L']}M{best['M']} (N={best['N']}), readout={bt['primary']}, "
                   f"QLIKE={bt['primary_qlike']:.4f}: {bst['status']} ({bst['vs_har_pct']:+.1f}% vs HAR). "
                   + ("AT/AHEAD of the Li et al. target." if bt['primary_qlike']<=ladder['Li et al. target']
                      else f"To match Li et al. (~8% under HAR, QLIKE {ladder['Li et al. target']:.4f}) "
                           f"we must lower QLIKE a further {bst['gap_to_li_pct']:.1f}%."))
        results_block = (f"{cell_table}\n\n  BEST CELL vs the full ladder:\n{ladder_txt}\n\n"
                         f"  mean correlator-minus-product effect: {avg_cvp:+.1f}% QLIKE "
                         f"({'correlators helped' if avg_cvp>0.5 else 'correlators did NOT help on this linear task'})")
    else:
        verdict = "No ESP-feasible cell produced a task result."
        results_block = cell_table

    cvp_line = (f"Quantum correlators vs classical products: {avg_cvp:+.1f}% QLIKE on average. "
                + ("Correlators added skill (H4 supported here)." if avg_cvp > 0.5 else
                   "Correlators did NOT help -- volatility is near-linear/long-memory, so the extra "
                   "nonlinear capacity they carry (capacity probe) does not convert to skill on THIS "
                   "task. They should be tested on a nonlinear task (MNIST/NARMA) to confirm H4 where "
                   "it should appear."))
    S.write_xai(
        script_file=str(Path(__file__)),
        title="Scaling study -- aggregate, baseline-tracked (BREADTH phase)",
        purpose=("Aggregate of the breadth sweep: ESP-feasibility frontier, and per-cell "
                 "forecasting skill across lags x memory, with three readouts (classical / "
                 "quantum / pooled+selected), every cell tracked against the full baseline "
                 "ladder (persistence, train-mean, HAR-RV, Li et al. target)."),
        inputs={"feasible cells": str(S.FEASIBLE_GRID), "esp map cells": str(S.ESP_MAP_GRID),
                "persistence QLIKE": round(bl["persistence"],4),
                "train-mean QLIKE": round(bl["train_mean"],4),
                "HAR-RV QLIKE": round(har,4),
                "Li et al. target QLIKE (~8% under HAR)": round(S.B.li_target(har),4)},
        method=["Per cell: sweep g=h/J in {1.0,1.5,2.0} x tau for ESP, pick the operating point "
                "among ESP-valid by validation QLIKE; capacity; three readouts; PRIMARY chosen "
                "on VALIDATION QLIKE (not test); 'select' = leak-free top-k feature selection.",
                "Every QLIKE is compared to the same ladder via config/baselines.py, so reports "
                "cannot disagree on where we stand."],
        outputs={"data/processed/study_results.json": "all cells + esp map + baselines",
                 "data/processed/study_results.csv": "flat table incl. g + vs-baseline columns",
                 "experiments/xai/cell_*_xai.txt": "baseline-aware per-cell explanations",
                 "02_run_grid_xai.txt": "this summary"},
        results_table=results_block,
        interpretation=[
            verdict,
            cvp_line,
            "H1 (lags) / H2 (memory): scan primary_qlike vs L and M in the CSV / fig2. "
            "H3 (memory-nonlinearity balance): fig4 plots QLIKE vs capacity balance.",
            "ESP frontier (esp_map): with the Step-0 g=h/J lever (g up to 2.0) the feasible "
            "region now reaches N=8 (e.g. 3+5, 4+4); the reset ratio still gates lower-ratio "
            "cells. This is how we approach Li et al.'s 10 qubits on the current engine.",
            "NEXT (calibration protocol): DEPTH on the best cell (ensemble + finer g/tau), then "
            "REFINE (time-series CV + confidence intervals) before any absolute claim; the full "
            "10-qubit sweep moves to qBraid/IBM (density-matrix compute wall at N>=9).",
        ],
        glossary=["QLIKE lower=better; vs_* = % better than that baseline (positive=better); "
                  "primary = readout chosen on validation; select_k = features kept by selection; "
                  "Li et al. target = HAR x 0.92."],
        caveats=["Single frozen split; small test (~207) -> wide CIs; treat sub-percent gaps as "
                 "ties until the refine phase adds CV/CIs. Density-matrix ceiling N<=12."],
    )

    print(f"\n[grid] saved study_results.json/.csv + per-cell XAI + 02_run_grid_xai.txt")
    print(f"[grid] next: python experiments/03_make_figures.py")


if __name__ == "__main__":
    main()
