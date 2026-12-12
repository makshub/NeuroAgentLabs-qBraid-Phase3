#!/usr/bin/env python3
"""
t1_financial/T1_02_regime_labels.py
-----------------------------------
STEP T1-2 of the frozen regime-change spec (T1_regime_task_spec.txt).
Builds the ground-truth CALM(0) / TURBULENT(1) regime labels for monthly S&P 500
log realized volatility. NO MODELLING here -- just the labels, so we can eyeball
them against known history (2008, 2011, 2015-16) before building anything on top.

Definitions (frozen):
  - PRIMARY: turbulent if logRV_t > theta70, where theta70 = 70th percentile of
    logRV on TRAIN months only (fixed; no look-ahead onto test).
  - HYSTERESIS variant: enter turbulent above theta75, exit only below theta60
    (removes 1-month flicker -> persistent regimes).
  - ROBUSTNESS: also label at theta60 / theta80, and a causal trailing-3-month
    smoothed-logRV variant. Primary is reported; variants confirm stability.

Run:  python t1_financial/T1_02_regime_labels.py
Out:  data/processed/T1_regime_labels.npz, T1_02_regime_labels_xai.txt
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
import forecast_lib as F
S = F.S; qcfg = F.qcfg; dcfg = F.dcfg


def trailing_mean(x, k=3):
    """Causal trailing k-month mean (uses only months <= t)."""
    out = np.full_like(x, np.nan, dtype=float)
    for i in range(len(x)):
        lo = max(0, i - k + 1)
        seg = x[lo:i + 1]
        seg = seg[np.isfinite(seg)]
        if seg.size:
            out[i] = seg.mean()
    return out


def hysteresis(x, enter, exit_):
    """Enter TURBULENT when x>enter; stay until x<exit_; else CALM. Causal."""
    state = 0; out = np.zeros(len(x), dtype=int)
    for i, v in enumerate(x):
        if not np.isfinite(v):
            out[i] = state; continue
        if state == 0 and v > enter:
            state = 1
        elif state == 1 and v < exit_:
            state = 0
        out[i] = state
    return out


def runs(mask, months):
    """Return list of (start_month, end_month, length) for consecutive True runs."""
    out = []; i = 0; n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((months[i], months[j], j - i + 1)); i = j + 1
        else:
            i += 1
    return out


def main():
    task = S.load_task()
    nm, ns = task["norm"]; y = task["y"]
    logrv = y * ns + nm                      # log realized volatility, original scale
    train = task["train"].astype(bool); test = task["test"].astype(bool)
    T = len(logrv)

    # month dates (aligned to logrv) from the exog panel
    exz = dcfg.PROCESSED_DIR / "sp500_exog.npz"
    if exz.exists():
        months = np.load(exz, allow_pickle=True)["months"].astype(str)
        if len(months) != T:
            months = np.array([f"idx{i:04d}" for i in range(T)])
    else:
        months = np.array([f"idx{i:04d}" for i in range(T)])
        print("  [warn] sp500_exog.npz not found; using index labels for months.")

    finite = np.isfinite(logrv)
    tr_fin = finite & train
    # thresholds from TRAIN only (no leakage)
    th = {p: float(np.percentile(logrv[tr_fin], p)) for p in (60, 70, 75, 80)}

    # primary + robustness labels
    reg_primary = (logrv > th[70]).astype(int)
    reg_60 = (logrv > th[60]).astype(int)
    reg_80 = (logrv > th[80]).astype(int)
    reg_hyst = hysteresis(logrv, enter=th[75], exit_=th[60])
    sm = trailing_mean(logrv, 3)
    th_sm70 = float(np.percentile(sm[tr_fin], 70))
    reg_smooth = (sm > th_sm70).astype(int)
    # undefined where logrv is NaN
    for arr in (reg_primary, reg_60, reg_80, reg_smooth):
        arr[~finite] = -1

    def counts(reg, mask):
        m = mask & (reg >= 0)
        turb = int(np.sum(reg[m] == 1)); tot = int(np.sum(m))
        return turb, tot, (100.0 * turb / tot if tot else 0.0)

    tr_turb, tr_tot, tr_pct = counts(reg_primary, train)
    te_turb, te_tot, te_pct = counts(reg_primary, test)

    # transitions (label changes) among finite consecutive months
    def n_transitions(reg, mask):
        idx = np.where(mask & (reg >= 0))[0]
        c = 0
        for a, b in zip(idx[:-1], idx[1:]):
            if b == a + 1 and reg[a] != reg[b]:
                c += 1
        return c
    te_trans = n_transitions(reg_primary, test)
    all_trans = n_transitions(reg_primary, finite)
    # onsets (calm->turbulent) in test
    def onsets(reg, mask):
        idx = np.where(mask & (reg >= 0))[0]; o = []
        for a, b in zip(idx[:-1], idx[1:]):
            if b == a + 1 and reg[a] == 0 and reg[b] == 1:
                o.append(months[b])
        return o
    te_onsets = onsets(reg_primary, test)

    # turbulent periods (primary) for eyeballing
    turb_mask = reg_primary == 1
    periods = runs(turb_mask, months)
    big = [p for p in periods if p[2] >= 2]   # drop single-month flickers for the eyeball list

    out = dcfg.PROCESSED_DIR / "T1_regime_labels.npz"
    np.savez(out, months=months, logrv=logrv, train=train, test=test,
             regime_primary=reg_primary, regime_60=reg_60, regime_80=reg_80,
             regime_hyst=np.array(reg_hyst), regime_smooth=reg_smooth,
             theta60=th[60], theta70=th[70], theta75=th[75], theta80=th[80], theta_sm70=th_sm70)

    # ---- console summary ----
    print(f"[T1 labels] threshold theta70 (train-only) = {th[70]:.4f} log-RV units")
    print(f"[T1 labels] TRAIN: {tr_turb}/{tr_tot} turbulent ({tr_pct:.1f}%)  | "
          f"TEST: {te_turb}/{te_tot} turbulent ({te_pct:.1f}%)")
    print(f"[T1 labels] transitions: {all_trans} total, {te_trans} in test | "
          f"calm->turbulent onsets in test: {len(te_onsets)}")
    print(f"[T1 labels] test onsets at: {', '.join(te_onsets) if te_onsets else '(none)'}")
    print(f"[T1 labels] turbulent PERIODS (primary, length>=2) -- eyeball vs history:")
    for s, e, n in big:
        print(f"    {s} .. {e}  ({n} mo)")
    print(f"[T1 labels] saved {out.name}")

    # ---- XAI companion ----
    tbl = (f"  threshold theta70 (train-only) : {th[70]:.4f}\n"
           f"  train turbulent                : {tr_turb}/{tr_tot} ({tr_pct:.1f}%)\n"
           f"  test  turbulent                : {te_turb}/{te_tot} ({te_pct:.1f}%)\n"
           f"  transitions (total / test)     : {all_trans} / {te_trans}\n"
           f"  calm->turbulent onsets (test)  : {len(te_onsets)}\n"
           f"  turbulent periods (len>=2)     : {len(big)}\n")
    period_lines = "\n".join(f"    {s}..{e} ({n}mo)" for s, e, n in big[:30])

    S.write_xai(
        script_file=str(Path(__file__)),
        title="T1 regime labels (calm / turbulent)",
        headline=f"Built CALM/TURBULENT labels: {te_turb}/{te_tot} test months turbulent "
                 f"({te_pct:.1f}%), {len(te_onsets)} calm->turbulent onsets in test.",
        practical_use="These are the ground-truth regime labels the QRC will learn to predict and to "
                      "warn about in advance -- the target a risk desk cares about (calm vs turbulent).",
        quantum_advantage={"claim": "No quantum step here yet -- this is label preparation only.",
                           "evidence": "Labels derived purely from realized volatility levels.",
                           "verdict": "Eyeball the turbulent periods against known history before modelling."},
        purpose="Create binary volatility-regime labels per the frozen spec, with no look-ahead "
                "(threshold from TRAIN only), plus hysteresis/60/80/smoothing robustness variants.",
        inputs={"logRV": "monthly S&P 500 log realized volatility (load_task)",
                "split": "train 1950-2000 / test 2000-2017 (proposal split)",
                "threshold": "70th percentile of TRAIN logRV (primary)"},
        method=["theta_p = p-th percentile of logRV on TRAIN months only (no leakage).",
                "PRIMARY label: turbulent if logRV_t > theta70.",
                "HYSTERESIS: enter above theta75, exit below theta60 (persistent regimes).",
                "ROBUSTNESS: theta60, theta80, and a causal trailing-3-month smoothed variant.",
                "Months with non-finite logRV are labelled -1 (undefined)."],
        outputs={str(out): "all label variants + thresholds + months",
                 "T1_02_regime_labels_xai.txt": "this file"},
        results_table=tbl + "\n  TURBULENT PERIODS (primary, len>=2):\n" + period_lines,
        interpretation=[
            "Turbulent periods should line up with known stress episodes (e.g. 2000-02 dotcom, "
            "2008-09 GFC, 2011 euro/US-downgrade, 2015-16 selloff). If they do, labels are sound.",
            f"Test set has {len(te_onsets)} calm->turbulent onsets -- these are the early-warning "
            "events Task B must catch; few positives means class imbalance (use balanced metrics).",
            "The threshold uses TRAIN only, so test labels carry no look-ahead."],
        glossary=["CALM=0, TURBULENT=1, UNDEFINED=-1 (non-finite logRV).",
                  "onset = a calm month immediately followed by a turbulent month."],
        caveats=["Labels depend on the threshold choice; we pre-registered 60/70/80 + hysteresis + "
                 "smoothing to show the conclusion is not an artifact of one cutoff.",
                 "Single-month flickers are expected near the threshold; the hysteresis variant is the "
                 "anti-flicker version for persistent-regime analysis."])
    print("[T1 labels] wrote T1_02_regime_labels_xai.txt")


if __name__ == "__main__":
    main()
