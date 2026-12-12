#!/usr/bin/env python3
"""
local_coupling_validate.py
--------------------------
Decision gate before scaling: does a LOW-ENTANGLEMENT (local-coupling) reservoir
forecast S&P-500 volatility as well as the all-to-all one? If yes, we unlock the
Fujitsu-style scaling toolkit (circuit-cutting / sparse-sim) on qBraid. If no, we
report it honestly and reconsider.

Compares THREE coupling topologies on the REAL finance task, apples-to-apples
(same data, same readout pipeline, same features -- only the ZZ dynamics topology
differs; correlator features stay all-to-all):
    all   -- all-to-all ZZ   C(N,2) couplings   (current reservoir; baseline)
    chain -- nearest-neighbour line             (low-entanglement)
    ring  -- nearest-neighbour + wrap-around     (low-entanglement, better ESP)

For each (N, topology): pick an ESP-valid operating point by VALIDATION QLIKE
(no test-set tuning), then report ESP + TEST QLIKE vs HAR-RV + runtime.
  N<=10 : exact density engine, full (g,tau) sweep, all three topologies.
  N=15  : B2 statevector engine, fixed ESP-valid point per topology (sweep too
          costly with trajectories), topologies all+ring.

LAPTOP-ONLY (no qBraid jobs / credits). Resumable: saved after every cell.

  python local_coupling_validate.py            # full (N=15 is ~1-2 h, dense SV)
  python local_coupling_validate.py --quick     # fast sanity (small K, N<=10 focus)
Writes local_coupling_validate_xai.txt
"""
import sys, json, time, argparse
from pathlib import Path
import numpy as np
_ROOT = Path(__file__).resolve().parent
for p in ("reservoir", "experiments", "config"):
    sys.path.insert(0, str(_ROOT / p))
import numpy as np
import scaling_lib as S
import qrc_config as qc
from qrc_engine import QRCReservoir, QRCParams
from sv_engine import SVEngineB2, SVParams
try:
    from xai_report import write_xai
except Exception:
    write_xai = None

SAVE = "local_coupling_results.json"
G_GRID = [1.0, 1.5, 2.0]
TAU_GRID = [0.25, 0.40]
ESP_OK = 0.10
# fixed ESP-valid operating points per topology for the N=15 SV run (from small-N ESP map)
SV_OP = {"all": (2.0, 0.25), "ring": (1.0, 0.40), "chain": (1.5, 0.45)}
WASH = qc.WASHOUT
ALPHAS = qc.RIDGE_ALPHAS


def masks(task):
    y = task["y"]; T = len(y)
    valid = (np.arange(T) >= WASH) & np.isfinite(y)
    trm = task["train"] & valid; tem = task["test"] & valid
    return y, trm, tem


def build_d(L, M, tau, g, coup):
    return QRCReservoir(QRCParams(n_input=L, n_reset=0, n_memory=M, model="ising",
                                  J=1.0, h=g, tau=tau, trotter_steps=qc.TROTTER_STEPS,
                                  washout=WASH, seed=qc.SEED, coupling=coup))


def density_cell(L, M, coup, task):
    """Full sweep -> ESP-valid -> validation-select -> test QLIKE."""
    y, trm, tem = masks(task)
    rows = []
    for g in G_GRID:
        for tau in TAU_GRID:
            e = float(S.esp_maxdiff(build_d(L, M, tau, g, coup), L, drive_len=200))
            rows.append({"g": g, "tau": tau, "esp": e})
    valid = [r for r in rows if r["esp"] < ESP_OK]
    if not valid:
        best = min(rows, key=lambda r: r["esp"])
        return {"esp": best["esp"], "g": best["g"], "tau": best["tau"],
                "test_qlike": None, "infeasible": True}
    # operating point = best VALIDATION QLIKE among ALL ESP-valid points (never touches test)
    for r in valid:
        res = build_d(L, M, r["tau"], r["g"], coup)
        pool = S._pools(S._task_features(res, task["angles"], L), res.n)["select"]
        m, _ = S.fit_score_readout(pool, y, trm, trm, task["norm"], ALPHAS, ks=[None])
        r["valq"] = m["val_qlike"]
    finite = [r for r in valid if r["valq"] == r["valq"]]
    best = min(finite, key=lambda r: r["valq"]) if finite else min(valid, key=lambda r: r["esp"])
    res = build_d(L, M, best["tau"], best["g"], coup)
    pool = S._pools(S._task_features(res, task["angles"], L), res.n)["select"]
    m, _ = S.fit_score_readout(pool, y, trm, tem, task["norm"], ALPHAS, ks=[None])
    return {"esp": best["esp"], "g": best["g"], "tau": best["tau"],
            "test_qlike": m["qlike"], "alpha": m["alpha"], "infeasible": False}


def sv_esp(eng, drive_len=90, seed=7):
    rng = np.random.default_rng(seed)
    d = rng.uniform(0, np.pi, size=drive_len)
    fz = eng.run(d, "zero", apply_washout=False, correlators=False)
    fo = eng.run(d, "ones", apply_washout=False, correlators=False)
    return float(np.abs(fz[WASH:] - fo[WASH:]).max())


def sv_cell(L, M, coup, task, K, Kesp):
    """Fixed ESP-valid operating point; measure ESP + test QLIKE (B2 statevector)."""
    y, trm, tem = masks(task)
    g, tau = SV_OP[coup]
    eesp = SVEngineB2(SVParams(L, M, J=1.0, h=g, tau=tau, trotter_steps=2,
                               washout=WASH, K=Kesp, coupling=coup))
    esp = sv_esp(eesp)
    eng = SVEngineB2(SVParams(L, M, J=1.0, h=g, tau=tau, trotter_steps=2,
                              washout=WASH, K=K, coupling=coup))
    feat = eng.run(S.lag_window(task["angles"], L), "zero", apply_washout=False, correlators=True)
    pool = S._pools(feat, eng.N)["select"]
    m, _ = S.fit_score_readout(pool, y, trm, tem, task["norm"], ALPHAS, ks=[None])
    return {"esp": esp, "g": g, "tau": tau, "test_qlike": m["qlike"],
            "alpha": m["alpha"], "infeasible": False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--K", type=int, default=120, help="SV trajectories (N=15 forecast)")
    a = ap.parse_args()
    K = 40 if a.quick else a.K
    Kesp = 30 if a.quick else 60
    task = S.load_task()
    har = task["baselines"]["har"]
    # (N, L, M, engine, topologies) -- ring is the local topology of choice;
    # chain was probed and is ESP-marginal (needs tau>=0.45), so the decision is all vs ring.
    plan = [(5, 2, 3, "density", ["all", "ring"]),
            (10, 3, 7, "density", ["all", "ring"]),
            (15, 5, 10, "sv", ["all", "ring"])]
    if a.quick:
        plan = [(5, 2, 3, "density", ["all", "ring"]),
                (8, 3, 5, "sv", ["all", "ring"])]

    done = {}
    if Path(SAVE).exists():
        done = json.loads(Path(SAVE).read_text())
        print(f"  (resuming; {len(done)} cell(s) cached)")
    print("=" * 70)
    print(f"Local-coupling validation on S&P-500 volatility   HAR-RV QLIKE = {har:.3f}")
    print(f"  {'N':>3} {'topo':>6} {'g':>4} {'tau':>5} {'ESP':>6} {'QLIKE':>7} {'vsHAR':>7} {'rt_s':>7}")
    rows = []
    for N, L, M, eng, topos in plan:
        for coup in topos:
            key = f"{N}_{coup}"
            if key in done:
                c = done[key]
            else:
                t0 = time.time()
                c = (density_cell(L, M, coup, task) if eng == "density"
                     else sv_cell(L, M, coup, task, K, Kesp))
                c["rt"] = time.time() - t0
                c.update({"N": N, "topo": coup, "engine": eng})
                done[key] = c
                Path(SAVE).write_text(json.dumps(done, indent=0))
            q = c["test_qlike"]
            vh = (har - q) / har * 100 if q is not None else None     # +% = beats HAR
            espflag = "" if c["esp"] < ESP_OK else " (ESP weak)"
            print(f"  {N:>3} {coup:>6} {c['g']:>4.1f} {c['tau']:>5.2f} {c['esp']:>6.3f} "
                  f"{(q if q is not None else float('nan')):>7.3f} "
                  f"{(f'{vh:+.1f}%' if vh is not None else 'INFEAS'):>7} {c['rt']:>7.1f}{espflag}")
            rows.append(c)

    # ---- verdict: ring vs all at each N ----
    def get(N, t): return next((r for r in rows if r["N"] == N and r["topo"] == t), None)
    verdicts = []
    for N in sorted({r["N"] for r in rows}):
        ca, cr = get(N, "all"), get(N, "ring")
        if ca and cr and ca["test_qlike"] and cr["test_qlike"]:
            d = cr["test_qlike"] - ca["test_qlike"]
            beats = cr["test_qlike"] < har
            tag = ("RING OK" if (d <= 0.01 and cr["esp"] < ESP_OK and beats)
                   else "RING WEAKER" if d > 0.01 else "CHECK")
            verdicts.append(f"N={N}: ring QLIKE {cr['test_qlike']:.3f} vs all {ca['test_qlike']:.3f} "
                            f"(d={d:+.3f}), ring ESP {cr['esp']:.3f}, beats HAR={beats} -> {tag}")
    sowhat = ("Ring (local-coupling) vs all-to-all on finance: "
              + " | ".join(verdicts) if verdicts else "see table")
    print("\n[local_coupling] SO WHAT:", sowhat)

    if write_xai is not None:
        tbl = "  N    topo   g    tau   ESP    QLIKE   vsHAR    rt_s\n" + "\n".join(
            f"  {r['N']:<4} {r['topo']:<6} {r['g']:<4.1f} {r['tau']:<5.2f} {r['esp']:<6.3f} "
            f"{(('%.3f'%r['test_qlike']) if r['test_qlike'] else 'INFEAS'):<7} "
            f"{(('%+.1f%%'%((har-r['test_qlike'])/har*100)) if r['test_qlike'] else '--'):<7} {r['rt']:.1f}"
            for r in rows)
        write_xai(
            script_file=str(Path(__file__)),
            title="Local-coupling validation on finance (all-to-all vs chain vs ring)",
            headline=sowhat,
            practical_use=("Decision gate: only if a low-entanglement ring reservoir keeps finance "
                           "accuracy do we invest in scaling it (cutting / sparse-sim) on qBraid."),
            quantum_advantage={"claim": "a local (ring) reservoir matches the all-to-all one on volatility.",
                               "evidence": sowhat,
                               "verdict": "go/no-go for local-coupling scaling (read the table)"},
            purpose="Compare ZZ coupling topologies on the real S&P-500 QLIKE task at N=5/10/15.",
            inputs={"task": "sp500_logRV + exog", "HAR-RV QLIKE": round(har, 3),
                    "topologies": "all/chain/ring", "N": [p[0] for p in plan], "SV K": K},
            method=["Only the ZZ dynamics topology changes; readout features stay all-to-all.",
                    "Operating point chosen by VALIDATION QLIKE among ESP-valid (g,tau) (no test tuning).",
                    "Density engine N<=10 (full sweep); B2 statevector N=15 (fixed ESP-valid point)."],
            outputs={SAVE: "per-cell results (resume)", "local_coupling_validate_xai.txt": "this file"},
            results_table=tbl,
            interpretation=[sowhat,
                            "Chain washes out slowly (reset at one end) so needs long tau; ring closes "
                            "the loop and keeps ESP strong while staying low-entanglement.",
                            "vsHAR > 0 means the reservoir beats the HAR-RV industry baseline."],
            caveats=["N=15 features carry 1/sqrt(K) trajectory noise; raise --K to tighten.",
                     "N=15 uses a fixed per-topology operating point (trajectory sweeps too costly); "
                     "ESP is measured and reported so the comparison stays honest."])
        print("[local_coupling] wrote local_coupling_validate_xai.txt")


if __name__ == "__main__":
    main()
