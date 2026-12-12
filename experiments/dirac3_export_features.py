#!/usr/bin/env python3
"""
experiments/dirac3_export_features.py
=====================================
Dump the REAL daily-stream reservoir feature matrix (the one behind ColDSB=0.176) into a
single .npz that experiments/dirac3_sparse_readout.py reads via --features. Runs the LOCAL
engine (exact, reproducible -- no cloud, no credits).

WHY
  dirac3_sparse_readout.py needs real features + the exact readout state to test, faithfully,
  whether a Dirac-3 best-subset readout helps. This script produces that file by mirroring the
  SAME state construction cloud_qrc.daily_qlike uses (load_prep -> build_split_target ->
  standardize -> forward_select -> load_daily -> per-month local features), so the exported
  matrix is apples-to-apples with the headline run by construction.

WHAT IT SAVES  (the "faithful" schema dirac3_sparse_readout.py recognises)
  pool     (T,F)  daily reservoir features per month (high-K local engine ~ exact)
  y_fit    (T,)   standardized log-RV target
  valid,trm,tem (T,bool)  evaluation masks
  fit_norm (2,)   (mean,std) back-transform     rv_true (T,)  true realized variance
  mult     (T,)   trading days per month        months (M,)   the months features were built for
  + meta: d,Q,g,tau,L,K,seed

NOTE
  F is small for the base readout (d=2 Q=6 -> F=21; Q=9 -> 45; d=4 Q=6 -> 33), which does NOT
  over-fit at ~569 months -- so on the base pool, selection has little to do. The point of the
  export is to feed dirac3_sparse_readout.py --expand pairwise, which builds the RICH readout
  (products of these features) where F exceeds the sample cap and best-subset earns its keep.

version: 1.1.1
CHANGELOG
  1.1.1  (2026-06-25) Initial. Mirrors cloud_qrc.daily_qlike state-build; high-K local features
         for all scored months; saves the faithful npz; live ETA echo + XAI companion.

RUN
  python experiments/dirac3_export_features.py --d 2 --Q 6 --g 1.5 --tau 0.3 --L 22 \
      --out data/processed/dirac3_features_d2Q6.npz
  quick plumbing check (first 60 scored months only):
  python experiments/dirac3_export_features.py --d 2 --Q 6 --quick 60 \
      --out data/processed/dirac3_features_d2Q6_quick.npz
"""
from __future__ import annotations

import argparse
import sys
import time
import builtins as _bi
from pathlib import Path

import numpy as np

__version__ = "1.1.1"

ROOT = Path(__file__).resolve().parent.parent
for p in ("config", "experiments", "reservoir"):
    sys.path.insert(0, str(ROOT / p))


def print(*a, **k):                                              # timestamped echo
    _bi.print(f"[{time.strftime('%H:%M:%S')}]", *a, **k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--Q", type=int, default=6, help="total qudits; D=d^Q")
    ap.add_argument("--g", type=float, default=1.5)
    ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--L", type=int, default=22, help="trailing daily-window length")
    ap.add_argument("--K", type=int, default=600, help="shots (local uses max(K,4000) ~ exact)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--v3-npz", dest="v3_npz", default="data/processed/sp500_clean_v3.npz")
    ap.add_argument("--quick", type=int, default=0, help="export only the first N scored months (plumbing test)")
    ap.add_argument("--out", default="data/processed/dirac3_features.npz")
    a = ap.parse_args()
    t0 = time.time()

    print("=" * 86)
    print(f"DIRAC-3 FEATURE EXPORT  v{__version__}   d={a.d} Q={a.Q} g={a.g} tau={a.tau} L={a.L}")
    print("=" * 86)
    print("XAI> builds the SAME daily-stream reservoir features as the 0.176 run (local exact engine)")
    print("XAI> and saves them + the readout state so dirac3_sparse_readout.py can test best-subset faithfully.")

    # ---- mirror cloud_qrc.daily_qlike state construction (so this is faithful by construction) ----
    try:
        import cloud_qrc
        import qrc_bestprep_05_daily as D5
        BASE, RR, qcfg = D5.BASE, D5.RR, D5.qcfg
        import qrc_circuit as QC
    except Exception as e:                                       # noqa: BLE001
        _bi.print("import error (run from repo root, qnn_env active):", e); return

    prep, msg = BASE.load_prep(a.v3_npz, None)
    if prep is None:
        _bi.print(f"load_prep failed: {msg}"); return
    alphas = qcfg.RIDGE_ALPHAS
    st = BASE.build_split_target(prep, alphas)
    flat, month_end, T, dmsg = D5.load_daily(a.v3_npz)
    if flat is None:
        _bi.print("v3 daily stream missing -- build with prep_data.py --v3"); return
    train_cut = month_end[min(int(st["trm"].sum()) + qcfg.WASHOUT, T - 1)]
    mu = float(flat[:train_cut].mean()); sd = float(flat[:train_cut].std()) or 1.0
    flat_std = (flat - mu) / sd
    print(f"  state: {int(st['trm'].sum())} train / {int(st['tem'].sum())} test months; "
          f"daily returns standardized on train (mu={mu:.4f}, sd={sd:.4f}).")

    # scored months with enough daily history (same predicate as daily_qlike --full)
    has_hist = lambda t: month_end[t] >= a.L
    months = [t for t in range(T) if t >= qcfg.WASHOUT and has_hist(t)
              and (st["trm"][t] or st["tem"][t])]
    if a.quick:
        months = months[:a.quick]
        print(f"  QUICK: exporting only the first {len(months)} scored months (plumbing test).")

    # feature width + local engine per month (high-K ~ exact, reproducible)
    Kc = max(a.K, 4000)
    F = cloud_qrc._local_features(a.d, a.Q, a.g, a.tau, Kc,
                                  cloud_qrc._daily_x01(flat_std, month_end, months[0], a.L)).shape[0]
    Fd = np.zeros((T, F), float)
    print(f"  building {len(months)} monthly feature vectors  (F={F} reservoir features; local K={Kc})...")
    n = len(months)
    for i, t in enumerate(months, 1):
        x01 = cloud_qrc._daily_x01(flat_std, month_end, t, a.L)
        Fd[t] = cloud_qrc._local_features(a.d, a.Q, a.g, a.tau, Kc, x01)
        if i == max(1, n // 20) or i % max(1, n // 10) == 0 or i == n:
            el = time.time() - t0
            eta = "estimating..." if i < max(2, n // 20) else f"{el/i*(n-i)/60:.1f}m"
            print(f"    [{i}/{n}] elapsed {el/60:.1f}m  eta {eta}")

    # ---- save the faithful npz ----
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        pool=Fd,
        y_fit=np.asarray(st["y_fit"], float),
        valid=np.asarray(st["valid"], bool),
        trm=np.asarray(st["trm"], bool),
        tem=np.asarray(st["tem"], bool),
        fit_norm=np.asarray(st["fit_norm"], float),
        rv_true=np.asarray(st["rv_true"], float),
        mult=np.asarray(st["mult"]),
        months=np.asarray(months, int),
        d=a.d, Q=a.Q, g=a.g, tau=a.tau, L=a.L, K=a.K, seed=a.seed,
    )
    print("-" * 86)
    print(f"  wrote {out}  (pool {Fd.shape[0]}x{F}; {len(months)} months; "
          f"{int(st['trm'].sum())}tr/{int(st['tem'].sum())}te)")
    print(f"  NEXT -> test best-subset on the RICH readout (where Dirac-3 earns its keep):")
    print(f"          python experiments/dirac3_sparse_readout.py --features {out} --expand pairwise --k 12")

    # ---- XAI companion ----
    try:
        from xai_report import write_xai
        write_xai(
            __file__,
            title="Dirac-3 feature export -- real daily-stream reservoir features",
            purpose=("Dump the real daily-stream reservoir feature matrix + readout state into one npz "
                     "so dirac3_sparse_readout.py can test a best-subset (Dirac-3) readout faithfully."),
            inputs=f"{a.v3_npz}; d={a.d} Q={a.Q} g={a.g} tau={a.tau} L={a.L}; local engine K={Kc}",
            method=("mirrors cloud_qrc.daily_qlike state-build (load_prep, build_split_target, load_daily, "
                    "per-month high-K local features); saves pool+y_fit+masks+fit_norm+rv_true+mult+months."),
            outputs=str(out),
            results_table=f"pool {Fd.shape[0]}x{F}; {len(months)} months; "
                          f"{int(st['trm'].sum())}tr/{int(st['tem'].sum())}te; base F={F}",
            interpretation=("Base F is small (no over-fit at ~569 months), so feed this to "
                            "dirac3_sparse_readout.py --expand pairwise to build the rich readout where "
                            "best-subset selection (and Dirac-3) matters."),
            caveats=["Local exact engine -- reproducible, no cloud/credits.",
                     "Faithful by construction: same state calls as cloud_qrc.daily_qlike."],
        )
        print(f"  wrote dirac3_export_features_xai.txt")
    except Exception as e:                                       # noqa: BLE001
        _bi.print("  (xai_report unavailable:", e, ")")

    print("=" * 86)
    print(f"DONE in {(time.time()-t0)/60:.1f}m")


if __name__ == "__main__":
    main()
