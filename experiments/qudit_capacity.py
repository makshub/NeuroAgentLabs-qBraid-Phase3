#!/usr/bin/env python3
"""
experiments/qudit_capacity.py   --   DESIGN 1 capacity / shape probe
====================================================================
Question: at a FIXED Hilbert dimension D, does the reservoir SHAPE (d, Q) change
its intrinsic computational power? We sweep an iso-D ladder -- same D and same
compute cost, only the (local-dimension d, node-count Q) split differs:

    D = 4096 :  (d=2,Q=12) (d=4,Q=6) (d=8,Q=4) (d=16,Q=3) (d=64,Q=2)

The d=2 cell is our qubit reservoir (the spin-s engine reduces to it exactly),
so it is the built-in baseline. We measure, per cell:

    ESP   echo-state property (fading memory) -- must hold for a valid reservoir
    MC    linear memory capacity (sum of delayed-input R^2)
    C2    nonlinear capacity (squares / products recall)
    rank  effective feature rank (non-collinear readout dimensions)
    cap/node = (MC+C2)/Q          <- the "is the qudit worth it" number
    cap/dim  = (MC+C2)/log2(D)     <- per qubit-equivalent

OPERATING POINT SELECTION (the thing we must get right):
  Among ESP-VALID grid points (ESP < ESP_OK) we pick the one with MAXIMUM MC --
  NOT minimum ESP. Min-ESP picks the most over-mixed reservoir, which has the
  least memory; memory lives at the EDGE of stability. Cells with no ESP-valid
  point are reported honestly as ESP-infeasible (not forced).

Selection uses a validation drive only; the test/metric drive is separate.

Usage:
  python experiments/qudit_capacity.py --probe                 # fast sanity, full ladder
  python experiments/qudit_capacity.py --probe --cells 2,4,8   # subset by d
  python experiments/qudit_capacity.py                         # full (slower)
"""
from __future__ import annotations
import sys, time, argparse
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
for p in ("reservoir", "experiments", "config"):
    sys.path.insert(0, str(ROOT / p))
import scaling_lib as S                                  # noqa: E402
from qudit_engine import QuditReservoir, QuditParams     # noqa: E402
try:
    from xai_report import write_xai
except Exception:
    write_xai = None

ESP_OK = 0.10                       # echo-state threshold (matches qubit pipeline)


def iso_d_ladder(D: int):
    """All (d, Q) with d a power of 2 and d**Q == D, descending in Q."""
    cells = []
    d = 2
    while d <= D:
        Q = round(np.log(D) / np.log(d))
        if d ** Q == D and Q >= 2:
            cells.append((d, Q))
        d *= 2
    return cells                      # e.g. D=4096 -> [(2,12),(4,6),(8,4),(16,3),(64,2)]


def eff_rank(X, rel=1e-3):
    """Effective feature rank: # singular values of centered X above rel*max."""
    Xc = X - X.mean(0, keepdims=True)
    sv = np.linalg.svd(Xc, compute_uv=False)
    return int((sv > rel * sv[0]).sum()) if sv.size and sv[0] > 0 else 0


def _mc(eng, drive, kmax):
    f = eng.run(drive, "zero", apply_washout=True)
    u = drive[eng.p.washout:]
    return float(S.mc_profile(f, u, kmax=kmax).sum()), f, u


def select_point(d, Q, grid_g, grid_tau, K, sel_len, esp_len, kmax, seed=0):
    """Return dict for the chosen operating point (max MC among ESP-valid),
    plus the full scan and the best-ESP point seen (for honest reporting)."""
    ni, nm = 1, Q - 1
    rng = np.random.default_rng(seed)
    sel_drive = rng.uniform(0, 1, sel_len)            # validation drive for selection
    scan, valid = [], []
    best_esp = (9.9, None)
    for g in grid_g:
        for tau in grid_tau:
            eng = QuditReservoir(QuditParams(ni, nm, d=d, J=1.0, h=g, tau=tau,
                                             trotter_steps=2, washout=40, K=K, seed=1))
            esp = eng.esp_maxdiff(drive_len=esp_len, Kesp=max(60, K // 2))
            mc = _mc(eng, sel_drive, kmax)[0] if esp < ESP_OK else float("nan")
            scan.append((g, tau, esp, mc))
            if esp < best_esp[0]:
                best_esp = (esp, (g, tau))
            if esp < ESP_OK:
                valid.append((mc, g, tau, esp))
    if not valid:
        return {"feasible": False, "best_esp": best_esp[0],
                "best_esp_pt": best_esp[1], "scan": scan, "ni": ni, "nm": nm}
    mc, g, tau, esp = max(valid)                       # MAX memory among ESP-valid
    return {"feasible": True, "g": g, "tau": tau, "esp": esp, "sel_mc": mc,
            "scan": scan, "ni": ni, "nm": nm}


def measure_cell(d, Q, cfg):
    t0 = time.time()
    sel = select_point(d, Q, cfg["grid_g"], cfg["grid_tau"], cfg["K"],
                        cfg["sel_len"], cfg["esp_len"], cfg["kmax"])
    D = d ** Q
    row = {"d": d, "Q": Q, "D": D, "ni": sel["ni"], "nm": sel["nm"]}
    if not sel["feasible"]:
        row.update({"feasible": False, "esp": sel["best_esp"],
                    "g": (sel["best_esp_pt"] or ("-", "-"))[0],
                    "tau": (sel["best_esp_pt"] or ("-", "-"))[1],
                    "MC": 0.0, "C2": 0.0, "rank": 0, "F": 0,
                    "cap_node": 0.0, "cap_dim": 0.0, "secs": time.time() - t0})
        return row
    # final metrics at the selected point on a fresh (longer) drive
    eng = QuditReservoir(QuditParams(sel["ni"], sel["nm"], d=d, J=1.0, h=sel["g"],
                                     tau=sel["tau"], trotter_steps=2, washout=40,
                                     K=cfg["K_final"], seed=7))
    drive = np.random.default_rng(99).uniform(0, 1, cfg["final_len"])
    mc, f, u = _mc(eng, drive, cfg["kmax"])
    c2 = float(S.c2_capacity(f, u))
    cap = mc + c2
    row.update({"feasible": True, "g": sel["g"], "tau": sel["tau"], "esp": sel["esp"],
                "MC": mc, "C2": c2, "rank": eff_rank(f), "F": eng.F,
                "cap_node": cap / Q, "cap_dim": cap / np.log2(D),
                "secs": time.time() - t0})
    return row


def fmt_table(rows):
    h = f"{'d':>3} {'Q':>3} {'D':>6} {'ni/nm':>6} {'g':>4} {'tau':>5} {'ESP':>6} " \
        f"{'MC':>6} {'C2':>6} {'rank':>5} {'F':>4} {'cap/node':>8} {'cap/dim':>8} {'s':>5}"
    lines = [h, "-" * len(h)]
    for r in rows:
        if r["feasible"]:
            lines.append(f"{r['d']:>3} {r['Q']:>3} {r['D']:>6} "
                         f"{str(r['ni'])+'/'+str(r['nm']):>6} {r['g']:>4} {r['tau']:>5} "
                         f"{r['esp']:>6.3f} {r['MC']:>6.2f} {r['C2']:>6.2f} {r['rank']:>5} "
                         f"{r['F']:>4} {r['cap_node']:>8.3f} {r['cap_dim']:>8.3f} {r['secs']:>5.0f}")
        else:
            lines.append(f"{r['d']:>3} {r['Q']:>3} {r['D']:>6} "
                         f"{str(r['ni'])+'/'+str(r['nm']):>6} {str(r['g']):>4} {str(r['tau']):>5} "
                         f"{r['esp']:>6.3f} {'--':>6} {'--':>6} {'--':>5} {'--':>4} "
                         f"{'ESP infeasible':>17} {r['secs']:>5.0f}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help="fast settings")
    ap.add_argument("--D", type=int, default=4096)
    ap.add_argument("--cells", type=str, default="", help="comma list of d to include")
    args = ap.parse_args()

    if args.probe:
        cfg = dict(grid_g=[2.0, 4.0], grid_tau=[0.40, 0.60], K=80, K_final=160,
                   sel_len=110, esp_len=70, final_len=260, kmax=15)
    else:
        cfg = dict(grid_g=[2.0, 3.0, 4.0], grid_tau=[0.30, 0.40, 0.60], K=200, K_final=300,
                   sel_len=200, esp_len=120, final_len=520, kmax=25)

    ladder = iso_d_ladder(args.D)
    if args.cells:
        keep = {int(x) for x in args.cells.split(",")}
        ladder = [(d, Q) for (d, Q) in ladder if d in keep]

    print(f"DESIGN 1 capacity/shape probe   D={args.D}   mode={'probe' if args.probe else 'full'}")
    print(f"iso-D ladder cells (d,Q): {ladder}")
    print(f"operating point = MAX MC among ESP-valid (ESP<{ESP_OK}); else infeasible\n")
    rows = []
    for d, Q in ladder:
        r = measure_cell(d, Q, cfg)
        rows.append(r)
        tag = (f"ESP {r['esp']:.3f} MC {r['MC']:.2f} C2 {r['C2']:.2f} "
               f"cap/node {r['cap_node']:.3f}") if r["feasible"] else \
              f"ESP infeasible (best {r['esp']:.3f})"
        print(f"  done d={d:>2} Q={Q:>2}: {tag}  ({r['secs']:.0f}s)")

    table = fmt_table(rows)
    print("\n" + table)

    feas = [r for r in rows if r["feasible"]]
    if feas:
        wide = min(feas, key=lambda r: r["d"])              # d=2 qubit baseline
        mc_thr = max(0.10, 0.5 * wide["MC"])                # "preserves memory" bar
        keepers = [r for r in feas if r["MC"] >= mc_thr]
        sweet = max(keepers, key=lambda r: r["cap_node"]) if keepers else wide
        collapsed = sorted([r["d"] for r in feas if r["MC"] < mc_thr])
        thr = collapsed[0] if collapsed else None
        gain = sweet["cap_node"] / max(1e-9, wide["cap_node"])
        if sweet["d"] > wide["d"] and gain >= 1.3:
            verdict = (f"GREEN: sweet spot at d={sweet['d']} (Q={sweet['Q']} nodes) -- keeps linear "
                       f"memory MC={sweet['MC']:.2f} at {gain:.1f}x the qubit baseline's "
                       f"capacity-per-node, using {sweet['Q']} nodes vs {wide['Q']}. "
                       f"Resource-efficiency win.")
        elif sweet["d"] == wide["d"]:
            verdict = "AMBER: no deeper cell preserves memory; the qubit (d=2) shape is best here"
        else:
            verdict = f"AMBER: deeper cells feasible but per-node gain modest ({gain:.1f}x)"
        if thr is not None:
            verdict += (f" Memory-collapse threshold at d>={thr} (ESP-valid but MC~0: the large "
                        f"local space needs mixing strong enough to erase temporal memory).")
        so_what = (f"sweet spot d={sweet['d']} Q={sweet['Q']}: MC={sweet['MC']:.2f}, "
                   f"cap/node={sweet['cap_node']:.3f} ({gain:.1f}x qubit baseline); "
                   f"collapse at d>={thr if thr is not None else 'none'}. {verdict}")
    else:
        so_what = "no ESP-valid cell at this D -- reservoir cannot hold fading memory here"
    print(f"\n[qudit_capacity] SO WHAT: {so_what}")

    if write_xai is not None:
        write_xai(
            __file__, "Design 1 -- qudit capacity / shape probe (iso-D ladder)",
            purpose=("Test whether reservoir shape (d,Q) changes intrinsic power at a "
                     "fixed Hilbert dimension D, using the spin-s qudit engine whose "
                     "d=2 cell is exactly the qubit reservoir."),
            inputs=f"iso-D ladder at D={args.D}: cells (d,Q)={ladder}; "
                   f"mode={'probe' if args.probe else 'full'}; ESP_OK={ESP_OK}.",
            method=("Per cell: sweep (g=h/J, tau); measure ESP (fading memory). Among "
                    "ESP-valid points pick MAX linear memory MC (never min-ESP, which is "
                    "over-mixed). At that point measure MC, nonlinear capacity C2, "
                    "effective feature rank, and per-node / per-dimension capacity. "
                    "Selection drive and metric drive are separate (no peeking)."),
            outputs="Per-cell table of ESP/MC/C2/rank/F and cap-per-node, cap-per-dim.",
            results_table=table,
            interpretation=(
                "cap/node is the resource-efficiency number: if a narrow-deep cell (few "
                "large qudits) reaches the wide-shallow (qubit) cell's cap/node while "
                "holding ESP, qudits buy efficiency (GREEN). If capacity only tracks D "
                "with flat per-node, it is 'just dimension' (AMBER). If deep cells lose "
                "ESP or capacity, qudits hurt here (RED). " + so_what),
            caveats=("MC/C2 use trajectory features (1/sqrt(K) noise); ni=1 fixed so the "
                     "reset ratio varies across cells by construction; capacities are "
                     "synthetic-drive probes, not task QLIKE (that is Design 2)."),
            headline=so_what,
        )
        print(f"[qudit_capacity] wrote {Path(__file__).with_name('qudit_capacity_xai.txt').name}")


if __name__ == "__main__":
    main()
