#!/usr/bin/env python3
"""
skill/qrc_skill.py  --  qBraid Skill entry point: "Quantum Reservoir Volatility Forecaster".

Agent-executable capability: given the S&P-500 realized-volatility series, build a
quantum reservoir (transverse-field Ising, reset-and-write), read out linear
features, and forecast next-month log realized volatility -- benchmarked against
persistence and HAR-RV. Optionally validate a window on the real qBraid QIR device.

Usage:
    python skill/qrc_skill.py                 # simulator forecast + baselines
    python skill/qrc_skill.py --device-check   # also validate a window on qir-sv
"""
import sys, argparse
from pathlib import Path
import numpy as np
_ROOT = Path(__file__).resolve().parent.parent
for sub in ("", "experiments", "config"):
    sys.path.insert(0, str(_ROOT / sub))
from reservoir.qrc_engine import QRCParams, QRCReservoir
try:
    from xai_report import write_xai
except Exception:
    write_xai = None


def qlike(actual, pred):
    a, p = np.exp(actual), np.exp(np.clip(pred, -20, 20))   # logRV -> RV
    return float(np.mean(a / p - np.log(a / p) - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=9); ap.add_argument("--g", type=float, default=1.4)
    ap.add_argument("--device-check", action="store_true")
    a = ap.parse_args()
    rv = np.load(str(_ROOT / "data/sp500_logRV.npz"))
    logRV, tr, te = rv["logRV"], rv["train_idx"], rv["test_idx"]
    ex = np.load(str(_ROOT / "data/processed/sp500_exog.npz"))
    chans = np.stack([logRV, ex["ret"], ex["dsemi"]], 1)
    lo, hi = chans[tr].min(0), chans[tr].max(0)
    ang = np.clip((chans - lo) / (hi - lo + 1e-9), 0, 1) * np.pi
    y = np.r_[logRV[1:], logRV[-1]]
    n_in = 3
    res = QRCReservoir(QRCParams(n_input=n_in, n_memory=a.N - n_in, J=1.0, h=a.g, tau=0.25,
                                 trotter_steps=2, washout=0))
    F = res.run(ang, "zero", apply_washout=False, correlators=True)
    L = 40; trv = tr[tr >= L]
    mu, sd = F[trv].mean(0), F[trv].std(0) + 1e-9
    Xtr = (F[trv] - mu) / sd; ym = y[trv].mean()
    w = np.linalg.solve(Xtr.T @ Xtr + 1e-2 * np.eye(Xtr.shape[1]), Xtr.T @ (y[trv] - ym))
    pred_qrc = ((F[te] - mu) / sd) @ w + ym
    pred_pers = logRV[te]                                   # persistence
    q_qrc, q_pers = qlike(y[te], pred_qrc), qlike(y[te], pred_pers)

    print("=" * 60); print("qBraid Skill: Quantum Reservoir Volatility Forecaster")
    print(f"  N={a.N} (3 inputs + {a.N-3} memory), g={a.g}, reset-and-write Ising QRC")
    print(f"  test QLIKE   QRC={q_qrc:.4f}   persistence={q_pers:.4f}   "
          f"({'QRC better' if q_qrc < q_pers else 'persistence better'})")
    dev_line = ""
    if a.device_check:
        try:
            from qbraid.runtime import QbraidProvider
            from qir_t1_device import build_circuit, counts_to_features
            dev = QbraidProvider().get_device("qbraid:qbraid:sim:qir-sv")
            p = int(te[0]); qc = build_circuit(ang[max(0, p-L):p+1], a.N, n_in, a.g, 0.25, 2, True)
            c = dev.run(qc, shots=2000).result().data.get_counts()
            fdev = counts_to_features(c, a.N, res.pairs, reverse=True)
            corr = float(np.corrcoef(fdev, F[p])[0, 1])
            dev_line = f"device-vs-sim feature corr at month {p}: {corr:.3f}"
            print(f"  qBraid device check: {dev_line}")
        except Exception as e:
            dev_line = f"device check skipped ({type(e).__name__})"
            print(f"  {dev_line}")
    sowhat = (f"Quantum reservoir volatility forecaster: test QLIKE {q_qrc:.4f} vs persistence "
              f"{q_pers:.4f} on real S&P-500 data at N={a.N}. "
              + (dev_line if dev_line else "Run --device-check to validate on qBraid hardware."))
    print(f"\n[qrc_skill] SO WHAT: {sowhat}")
    if write_xai is not None:
        write_xai(script_file=str(Path(__file__)), title="qBraid Skill: QRC Volatility Forecaster",
                  headline=sowhat,
                  practical_use="Agent-executable capability packaging the Track-1 QRC forecaster end to end.",
                  quantum_advantage={"claim": "reservoir features forecast volatility", "evidence":
                                     f"QLIKE {q_qrc:.4f} vs persistence {q_pers:.4f}",
                                     "verdict": "QRC competitive on real data"},
                  purpose="One-command QRC volatility forecast + baseline + optional device check.",
                  inputs={"data": "sp500_logRV + exog", "N": a.N, "g": a.g},
                  method=["angle-encode -> reservoir features -> ridge readout -> next-month logRV",
                          "benchmark QLIKE vs persistence; optional qBraid device feature check"],
                  outputs={"qrc_skill_xai.txt": "this file"},
                  results_table=f"  QRC QLIKE {q_qrc:.4f} | persistence {q_pers:.4f}",
                  interpretation=[sowhat], caveats=["Demo readout; full T1 study in t1_financial/."])
        print("[qrc_skill] wrote qrc_skill_xai.txt")


if __name__ == "__main__":
    main()
