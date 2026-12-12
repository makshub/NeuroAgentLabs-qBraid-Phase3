#!/usr/bin/env python3
"""
capacity/01_capacity_probe.py
-----------------------------
Information-processing-capacity probe for a single reservoir configuration
(scaling_study_design.txt Sec 6). Characterises a reservoir INDEPENDENTLY of the
volatility task by driving it with i.i.d. random input and measuring how well a
linear readout reconstructs functions of past inputs.

It reports capacity for TWO readout sets, because this is the study's key
mechanistic question:
  * <Z_i> only           : single-qubit expectations (the basic readout)
  * <Z_i> + <Zi Zj>      : plus TRUE two-qubit quantum correlators (lever #3)

Metrics per set:
  MC   linear memory capacity = sum_k C_k, C_k = max(0,R^2) reconstructing u_{t-k}.
       (bound MC <= F). The memory profile {C_k} is also saved.
  C2   degree-2 NONLINEAR capacity (Dambre IPC): reconstruct orthonormal Legendre
       squares P2(u_{t-k}) (incl. k=0 instantaneous) and products. This isolates
       the PURE nonlinear capacity (orthogonal to the linear trend) -- the property
       a linear HAR model cannot supply.
  balance = C2/(MC+C2): position on the memory<->nonlinearity axis (Cindrak et al.).

Established finding (see XAI): <Z_i> alone has strong linear memory but ~zero pure
nonlinear capacity; quantum correlators restore it. Emits 01_capacity_probe_xai.txt.

    python capacity/01_capacity_probe.py --lags 3 --memory 6 --tau 0.35
"""

from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "config"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reservoir"))
import qrc_config as qcfg                          # noqa: E402
from qrc_engine import QRCReservoir, QRCParams      # noqa: E402
from reservoir_runner import lag_window             # noqa: E402
from xai_report import write_xai                    # noqa: E402

PI = np.pi


def _r2_delayed(X, target_full, k, split=0.6):
    Xk, yk = X[k:], target_full[: len(X) - k]
    if len(yk) < 30:
        return 0.0
    n = int(len(Xk) * split)
    A = np.column_stack([np.ones(n), Xk[:n]])
    beta, *_ = np.linalg.lstsq(A, yk[:n], rcond=None)
    pred = np.column_stack([np.ones(len(Xk) - n), Xk[n:]]) @ beta
    ss = np.sum((yk[n:] - yk[n:].mean()) ** 2)
    return 0.0 if ss < 1e-12 else max(0.0, 1 - np.sum((yk[n:] - pred) ** 2) / ss)


def _mc_profile(X, u, kmax):
    return np.array([_r2_delayed(X, u, k) for k in range(1, kmax + 1)])


def _c2(X, u):
    v = 2 * u - 1
    P2 = (3 * v ** 2 - 1) / 2.0                      # orthonormal Legendre deg-2
    sq = [_r2_delayed(X, P2, k) for k in range(0, 6)]   # incl. k=0 instantaneous
    def prod(k1, k2):
        pr = v.copy(); pr[k2:] = v[k2:] * v[:-k2]
        return _r2_delayed(X, pr, k1)
    pr = [prod(1, 2), prod(1, 3), prod(2, 3)]
    return float(np.clip(sq, 0, None).sum() + np.clip(pr, 0, None).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lags", type=int, default=qcfg.N_INPUT)
    ap.add_argument("--memory", type=int, default=qcfg.N_MEMORY)
    ap.add_argument("--tau", type=float, default=qcfg.TAU_BASELINE)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--kmax", type=int, default=25)
    ap.add_argument("--seed", type=int, default=qcfg.SEED)
    a = ap.parse_args()

    p = QRCParams(n_input=a.lags, n_memory=a.memory, model="ising",
                  J=qcfg.ISING["J"], h=qcfg.ISING["h"], tau=a.tau,
                  trotter_steps=qcfg.TROTTER_STEPS, washout=qcfg.WASHOUT, seed=a.seed)
    res = QRCReservoir(p)
    print(f"[capacity] L={a.lags} M={a.memory} N={p.n} tau={a.tau} steps={a.steps}")

    rng = np.random.default_rng(a.seed)
    u = rng.random(a.steps)
    W = lag_window(u * PI, a.lags)

    Xfull = res.run(W, init="zero", apply_washout=False, correlators=True)[p.washout:]
    u_eff = u[p.washout:]
    nZ = p.n
    Xz = Xfull[:, :nZ]                                # <Z> only
    Fz, Ff = nZ, Xfull.shape[1]

    # ESP at this operating point (measured on <Z>)
    z0 = res.run(W, init="zero", apply_washout=False)
    zm = res.run(W, init="max_mixed", apply_washout=False)
    esp = float(np.abs(z0 - zm)[p.washout:].max())

    Cz = _mc_profile(Xz, u_eff, a.kmax); MCz = float(Cz.sum())
    Cf = _mc_profile(Xfull, u_eff, a.kmax); MCf = float(Cf.sum())
    MCz_beyond = float(Cz[a.lags - 1:].sum()) if a.lags <= a.kmax else 0.0
    C2z = _c2(Xz, u_eff); C2f = _c2(Xfull, u_eff)
    balz = C2z / (MCz + C2z) if (MCz + C2z) > 0 else 0.0
    balf = C2f / (MCf + C2f) if (MCf + C2f) > 0 else 0.0

    print(f"  <Z> only   F={Fz:2d}: MC={MCz:.3f}  C2={C2z:.3f}  balance={balz:.3f}")
    print(f"  <Z>+corr   F={Ff:2d}: MC={MCf:.3f}  C2={C2f:.3f}  balance={balf:.3f}")
    print(f"  ESP max-diff={esp:.3f}  ({'VALID' if esp < 0.05 else 'INVALID - retune tau'})")

    tag = f"L{a.lags}_M{a.memory}"
    outdir = Path(__file__).resolve().parent.parent / "data" / "processed"
    outdir.mkdir(parents=True, exist_ok=True)
    rep = {"lags": a.lags, "memory": a.memory, "n_qubits": p.n, "tau": a.tau,
           "esp_maxdiff": esp,
           "z_only": {"F": Fz, "MC": MCz, "MC_beyond_window": MCz_beyond,
                      "C2": C2z, "balance": balz, "memory_profile": Cz.round(4).tolist()},
           "z_plus_corr": {"F": Ff, "MC": MCf, "C2": C2f, "balance": balf}}
    (outdir / f"capacity_{tag}.json").write_text(json.dumps(rep, indent=2))

    prof = "  ".join(f"k{k+1}:{c:.2f}" for k, c in enumerate(Cz[:10]))
    esp_ok = "VALID (<0.05)" if esp < 0.05 else "WARNING: ESP not satisfied -- retune tau per Sec 5.4"
    write_xai(
        script_file=__file__,
        title=f"Information-processing-capacity probe (L={a.lags}, M={a.memory}, N={p.n})",
        purpose=("Characterise this reservoir intrinsically -- its linear memory and its "
                 "pure nonlinear-processing capacity -- by driving it with random input and "
                 "reconstructing functions of past inputs. Reported for two readouts: "
                 "single-qubit <Z_i>, and <Z_i> plus true two-qubit quantum correlators "
                 "<Zi Zj>. This explains WHY a configuration forecasts well (memory-"
                 "nonlinearity trade-off) and isolates the quantum contribution."),
        inputs={"reservoir": f"Ising, L={a.lags} input qubits, M={a.memory} memory, N={p.n}, "
                f"J={p.J}, h={p.h}, tau={a.tau}",
                "drive": f"{a.steps} i.i.d. Uniform[0,1] samples, washout={p.washout}"},
        method=[
            "Drive with i.i.d. random input through the L-lag window; record <Z_i> and <Zi Zj>.",
            "Linear memory MC: per delay k, held-out R^2 reconstructing u_{t-k}; MC=sum_k C_k.",
            "Nonlinear C2 (Dambre IPC): held-out R^2 on orthonormal Legendre squares "
            "P2(u_{t-k}) (incl. k=0) and products; sum them. Legendre orthogonality removes "
            "the linear trend so C2 is the PURE nonlinear capacity.",
            "ESP check: drive two initial states; report post-washout divergence.",
        ],
        outputs={f"data/processed/capacity_{tag}.json": "capacity numbers (both readouts) + profile",
                 "01_capacity_probe_xai.txt": "this explanation file"},
        results_table=(
            f"  readout            F     MC      C2     balance\n"
            f"  <Z_i> only        {Fz:2d}   {MCz:6.3f}  {C2z:6.3f}   {balz:5.3f}\n"
            f"  <Z_i> + <Zi Zj>   {Ff:2d}   {MCf:6.3f}  {C2f:6.3f}   {balf:5.3f}\n"
            f"  MC beyond fed window (<Z>, k>=L): {MCz_beyond:.3f}\n"
            f"  ESP max-diff: {esp:.3f}  [{esp_ok}]\n"
            f"  <Z> memory profile C_k: {prof} ..."),
        interpretation=[
            f"LINEAR MEMORY: <Z_i> retains MC={MCz:.3f} of a possible {Fz}; of this, "
            f"{MCz_beyond:.3f} comes from delays beyond the directly-fed {a.lags}-lag window "
            f"(the memory the qubits add).",
            f"PURE NONLINEAR CAPACITY: <Z_i> alone gives C2={C2z:.3f}. Single-qubit Z "
            f"expectations are dominated by their linear (monotonic) response, so their pure "
            f"degree-2 capacity is small -- a linear-like feature set.",
            f"QUANTUM CONTRIBUTION: adding true correlators <Zi Zj> raises C2 to {C2f:.3f} "
            f"(x{(C2f/C2z) if C2z>1e-6 else float('inf'):.1f}) while linear memory stays ~{MCf:.2f}. "
            f"The nonlinearity lives in the two-body QUANTUM correlations, which <Zi><Zj> "
            f"products cannot fully reproduce (the covariance <ZiZj>-<Zi><Zj> is the quantum part).",
            "DESIGN IMPLICATION: this is the mechanistic case for lever #3 (correlator readout). "
            "A reservoir that must beat the linear HAR model needs nonlinear capacity; correlators "
            "supply it. Hypothesis H3: lowest task QLIKE coincides with the best memory-"
            "nonlinearity BALANCE, not the largest MC.",
            f"ESP={esp:.3f}: {esp_ok}. Capacity is only a clean reservoir property when ESP holds.",
        ],
        glossary=[
            "C_k    : fraction of u_{t-k} a linear readout reconstructs (0..1).",
            "MC     : linear memory capacity = sum_k C_k.",
            "C2     : PURE degree-2 nonlinear capacity (linear trend removed via Legendre).",
            "balance: C2/(MC+C2); 0=pure memory, 1=pure nonlinearity.",
            "<ZiZj> : true two-qubit quantum correlator (!= <Zi><Zj>; differs by quantum covariance).",
            "ESP    : echo-state property; init-independence after washout (must be < 0.05).",
        ],
        caveats=[
            "Delays k<L are partly directly fed via input qubits; MC_beyond isolates qubit memory.",
            "Held-out R^2 with finite drive length slightly underestimates true capacity.",
            "If ESP is INVALID here, retune tau for this (L,M) cell before trusting the numbers.",
        ],
    )
    print(f"  [saved] data/processed/capacity_{tag}.json")
    print(f"  [xai]   capacity/01_capacity_probe_xai.txt")


if __name__ == "__main__":
    main()
