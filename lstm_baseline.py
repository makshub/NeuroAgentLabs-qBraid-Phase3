#!/usr/bin/env python3
"""
lstm_baseline.py  --  LSTM neural-network baseline for finance.
version: 1.2.1

CHANGELOG
  1.2.1  (2026-06-25)  PATCH: writes verified fixed-split LSTM result to the single
         source of truth (config/config_baseline_db.py record()), fixed mode only (the
         wall number; rolling is a cross-check). No model change; number unchanged.
  1.2.0  (2026-06-21)  MINOR: added --rolling cross-check mode. Same model + same Li et al.
         spec; the ONLY change is re-estimation. Fixed mode (default) trains once on the
         train window (apples-to-apples with ESN/QRC). Rolling mode re-fits the LSTM from
         scratch on an expanding window every K months (Li et al.'s protocol; K via
         --refit-every) and forecasts one step ahead -- isolating whether the fixed-split
         shortfall vs HAR is a protocol effect (it is, if rolling beats HAR like Li et al.).
         Wall-time is calibrated after the first fit + live ETA (rolling can be minutes).
  1.1.1  (2026-06-21)  Initial. Faithful replication of Li et al. (2026) PRR 8 023028 LSTM:
         2 layers, hidden 60, ADAM lr=0.001, batch=64, 100 epochs, linear readout. FIXED.
         RV-only, 3-lag input (qrc_config.LAGS); 8 seeds; mean/CI + median/IQR; variance-QLIKE.

REFERENCES (kept in sync with config/baselines.py)
  - Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. Neural Comput. 9, 1735-1780.
  - Bucci, A. (2020). Realized volatility forecasting with neural networks. JFE 18(3), 502-531.
  - Li, Q., Mukhopadhyay, C., Bayat, A., & Habibnia, A. (2026). Quantum reservoir computing
    for realized volatility forecasting. Phys. Rev. Research 8, 023028.  -> LSTM spec + rolling protocol.
  - Patton, A.J. (2011). Volatility forecast comparison using imperfect proxies. J. Econometrics 160, 246-256.

RUN:
    python lstm_baseline.py                              # fixed split, 8 seeds (apples-to-apples)
    python lstm_baseline.py --rolling                    # rolling cross-check, quarterly re-fit, 1 seed
    python lstm_baseline.py --rolling --refit-every 1    # exact monthly re-fit (Li et al.; ~30 min)
"""
from __future__ import annotations
import sys, time, argparse
import builtins as _bi
import numpy as np
from pathlib import Path

__version__ = "1.2.1"


def print(*a, **k):
    _bi.print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}]", *a, **k)


ROOT = Path(__file__).resolve().parent
for p in (".", "experiments", "config", "reservoir"):
    sys.path.insert(0, str(ROOT / p))
import scaling_lib as S
import baselines as B
try:
    import qrc_config as qcfg
    LAGS = int(getattr(qcfg, "LAGS", 3))
except Exception:
    LAGS = 3

# --- Li et al. (2026) LSTM design (fixed, published) ---------------------------
LSTM_HIDDEN, LSTM_LAYERS, LSTM_LR, LSTM_BATCH, LSTM_EPOCHS = 60, 2, 1e-3, 64, 100
SEED_BASE = 42
FIXED_SPLIT_QLIKE = 0.3694   # our fixed-split result, for the rolling comparison message


def build_sequences(y, lags):
    """X[t]=[y[t-lags..t-1]] (lags,1); target=y[t]; idx=predicted month t (finite only)."""
    T = len(y); Xs, ys, idx = [], [], []
    for t in range(lags, T):
        win = y[t-lags:t]
        if np.all(np.isfinite(win)) and np.isfinite(y[t]):
            Xs.append(win); ys.append(y[t]); idx.append(t)
    return (np.asarray(Xs, np.float32)[:, :, None], np.asarray(ys, np.float32), np.asarray(idx, int))


def _make_model():
    import torch.nn as nn

    class LSTMReg(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(1, LSTM_HIDDEN, num_layers=LSTM_LAYERS, batch_first=True)
            self.head = nn.Linear(LSTM_HIDDEN, 1)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.head(out[:, -1, :]).squeeze(-1)
    return LSTMReg()


def train_model(Xtr, ytr, seed, verbose=False):
    import torch, torch.nn as nn
    torch.manual_seed(seed); np.random.seed(seed)
    model = _make_model(); opt = torch.optim.Adam(model.parameters(), lr=LSTM_LR); lossf = nn.MSELoss()
    Xt = torch.tensor(Xtr); yt = torch.tensor(ytr); n = len(Xt)
    for ep in range(LSTM_EPOCHS):
        model.train(); perm = torch.randperm(n); tot = 0.0; nb = 0
        for i in range(0, n, LSTM_BATCH):
            b = perm[i:i+LSTM_BATCH]
            opt.zero_grad(); loss = lossf(model(Xt[b]), yt[b]); loss.backward(); opt.step()
            tot += float(loss.detach()) * len(b); nb += len(b)
        if verbose and (ep + 1) % 25 == 0:
            print(f"        epoch {ep+1:3d}/{LSTM_EPOCHS}  train-MSE={tot/nb:.4f} (epoch avg, should trend down)")
    return model


def predict_model(model, X):
    import torch
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X)).numpy()


def _stats(v):
    a = np.asarray(v, float); n = len(a); m = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0
    try:
        from scipy.stats import t as _t
        ci = float(_t.ppf(0.975, n-1) * sd / np.sqrt(n)) if n > 1 else 0.0
    except Exception:
        ci = 1.96 * sd / np.sqrt(n) if n > 1 else 0.0
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return m, sd, ci, float(med), float(q1), float(q3)


def run_fixed(task, n_seeds):
    nm, ns = task["norm"]; y = task["y"].astype(float)
    X, yt, idx = build_sequences(y, LAGS)
    in_tr = task["train"][idx]; in_te = task["test"][idx]
    Xtr, ytr, Xte = X[in_tr], yt[in_tr], X[in_te]
    rv_true = np.exp(y * ns + nm); te_idx = idx[in_te]
    print(f"  data: {in_tr.sum()} train / {in_te.sum()} test sequences (months {te_idx.min()}..{te_idx.max()}).\n")
    seeds = [SEED_BASE + i for i in range(n_seeds)]; qs, cors = [], []; last = None; per = None
    for i, s in enumerate(seeds, 1):
        ts = time.time(); eta = "" if per is None else f"  (~{per*(len(seeds)-i+1):.0f}s left)"
        print(f"  seed {i}/{len(seeds)} (seed={s}) training {LSTM_EPOCHS} epochs...{eta}")
        m = train_model(Xtr, ytr, s, verbose=True)
        rv_pred = np.exp(predict_model(m, Xte) * ns + nm)
        q = S.qlike(rv_true[te_idx], rv_pred); c = float(np.corrcoef(rv_true[te_idx], rv_pred)[0, 1])
        qs.append(q); cors.append(c); last = rv_pred; per = time.time() - ts
        print(f"      -> test QLIKE={q:.4f}  corr={c:.3f}   ({per:.0f}s)")
    return qs, cors, last, rv_true[te_idx]


def run_rolling(task, seed, refit_every):
    nm, ns = task["norm"]; y = task["y"].astype(float)
    X, yt, idx = build_sequences(y, LAGS)
    rv_true = np.exp(y * ns + nm)
    is_test = task["test"][idx] & np.isfinite(rv_true[idx])
    test_pos = np.where(is_test)[0]
    blocks = [test_pos[i:i+refit_every] for i in range(0, len(test_pos), refit_every)]
    print(f"  rolling: {len(test_pos)} test months, re-fit every {refit_every} -> {len(blocks)} from-scratch fits (seed={seed}).")
    preds = np.full(len(idx), np.nan); first = None; t0 = time.time()
    for bi, block in enumerate(blocks, 1):
        m0 = block[0]
        tr = (np.arange(len(idx)) < m0) & np.isfinite(yt)        # expanding window up to this block
        ts = time.time()
        model = train_model(X[tr], yt[tr], seed, verbose=False)
        for pos in block:
            preds[pos] = predict_model(model, X[pos:pos+1])[0]
        if first is None:
            first = time.time() - ts
            print(f"  calibration: first fit {first:.0f}s on {int(tr.sum())} samples x {len(blocks)} fits "
                  f"-> projected ~{first*len(blocks)/60:.1f} min total. (Ctrl-C + raise --refit-every if too slow.)")
        if bi % 5 == 0 or bi == len(blocks):
            el = time.time() - t0; eta = el / bi * (len(blocks) - bi)
            print(f"      fit {bi}/{len(blocks)}  (~{eta:.0f}s left)")
    rv_pred = np.exp(preds[test_pos] * ns + nm); rv_t = rv_true[idx[test_pos]]
    q = S.qlike(rv_t, rv_pred); c = float(np.corrcoef(rv_t, rv_pred)[0, 1])
    return q, c, rv_pred, rv_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--rolling", action="store_true")
    ap.add_argument("--refit-every", type=int, default=3, help="rolling: re-fit every K months (1=monthly, ~30min)")
    a = ap.parse_args()
    t0 = time.time()

    mode = "ROLLING cross-check" if a.rolling else "FIXED split"
    print(f"LSTM BASELINE v{__version__} -- {mode} -- Li et al. (2026) spec.")
    print(f"  DESIGN (fixed, published): {LSTM_LAYERS} layers, hidden {LSTM_HIDDEN}, ADAM lr {LSTM_LR}, "
          f"batch {LSTM_BATCH}, {LSTM_EPOCHS} epochs. INPUT: {LAGS} lags. RV-only.")
    try:
        import torch  # noqa
    except Exception:
        _bi.print("[lstm_baseline] PyTorch required. In qnn_env: pip install torch\n"); sys.exit(1)

    task = S.load_task(); b = task["baselines"]; har = b["har"]
    print(f"  Ladder: persistence={b['persistence']:.4f}, HAR-RV={har:.4f} (benchmark), Li-target={B.li_target(har):.4f}.\n")

    if a.rolling:
        seed = SEED_BASE + (a.seeds - 1 if a.seeds else 0)
        q, c, rv_pred, rv_t = run_rolling(task, SEED_BASE, a.refit_every)
        bm = float(np.polyfit(rv_pred, rv_t, 1)[0]) if np.std(rv_pred) > 1e-12 else float("nan")
        calib = "well-calibrated" if 0.7 < bm < 1.3 else "biased (mis-scaled)"
        ladder = B.ordered_ladder(har, b["persistence"], b["train_mean"]); st = B.standing(q, har, b["persistence"], b["train_mean"])
        print("\n" + "=" * 78); print("LSTM ROLLING cross-check RESULT"); print("=" * 78)
        print(f"  QLIKE = {q:.4f}   corr={c:.3f}   MZ b={bm:.2f} -> {calib}\n")
        print(B.render_ladder(q, ladder))
        beats = "BEATS HAR" if q < har else "still below HAR"
        print(f"\n  OVERALL: {st['status']}  ({st['vs_har_pct']:+.1f}% vs HAR)")
        print(f"  CROSS-CHECK: fixed-split LSTM was {FIXED_SPLIT_QLIKE:.4f} (below HAR); rolling LSTM is {q:.4f} -> {beats}.")
        if q < har:
            print("  => Confirms the fixed-split shortfall is a PROTOCOL effect (re-estimation), not an under-built")
            print("     model -- our LSTM is faithful (matches Li et al.'s 'LSTM beats HAR' under their rolling setup).")
        else:
            print("  => Even with re-estimation the LSTM does not beat HAR here; report honestly and discuss.")
        print("=" * 78)
        verdict = (f"LSTM rolling cross-check (refit every {a.refit_every} mo): QLIKE={q:.4f}, {st['vs_har_pct']:+.1f}% vs HAR, "
                   f"{beats}. vs fixed-split {FIXED_SPLIT_QLIKE:.4f}. corr={c:.2f}, MZ {bm:.2f}. "
                   f"Tests whether the fixed-split shortfall is a re-estimation protocol effect.")
        table = f"LSTM rolling v{__version__} (refit every {a.refit_every} mo)\n" + B.render_ladder(q, ladder) + f"\n  corr {c:.3f} MZ {bm:.3f} vs fixed-split {FIXED_SPLIT_QLIKE:.4f}"
        xtitle = "LSTM rolling-window cross-check"
    else:
        n_seeds = a.seeds or 8
        qs, cors, last, rv_t = run_fixed(task, n_seeds)
        qm, qsd, qci, med, q1, q3 = _stats(qs); cm = float(np.mean(cors))
        bm = float(np.polyfit(last, rv_t, 1)[0]) if np.std(last) > 1e-12 else float("nan")
        calib = "well-calibrated" if 0.7 < bm < 1.3 else "biased (mis-scaled)"
        ladder = B.ordered_ladder(har, b["persistence"], b["train_mean"]); st = B.standing(qm, har, b["persistence"], b["train_mean"])
        print("\n" + "=" * 78); print("LSTM RESULT -- in plain language"); print("=" * 78)
        print(f"  QLIKE mean   = {qm:.4f} +/- {qsd:.4f}   (95% CI +/- {qci:.4f})")
        print(f"  QLIKE median = {med:.4f}   (IQR {q1:.4f} - {q3:.4f})   corr={cm:.3f}   MZ b={bm:.2f} -> {calib}\n")
        print(B.render_ladder(qm, ladder))
        print(f"\n  OVERALL: {st['status']}  ({st['vs_har_pct']:+.1f}% vs HAR benchmark)")
        print("  literature anchor: Li et al.'s LSTM beat HAR ~12% -- but under ROLLING re-estimation;")
        print("  try `--rolling` to confirm our LSTM matches that under their protocol.")
        print("=" * 78)
        verdict = (f"Faithful Li et al. LSTM (fixed split): QLIKE mean={qm:.4f} +/- {qsd:.4f}, median={med:.4f}, "
                   f"{st['vs_har_pct']:+.1f}% vs HAR, {st['status']}. corr={cm:.2f}, MZ {bm:.2f} ({calib}).")
        table = f"LSTM fixed v{__version__} (lags={LAGS})\n" + B.render_ladder(qm, ladder) + f"\n  median {med:.4f} (IQR {q1:.4f}-{q3:.4f}) corr {cm:.3f} MZ {bm:.3f}"
        xtitle = "LSTM baseline -- Li et al. (2026) replication"

        # --- record verified fixed-split result into the SINGLE SOURCE OF TRUTH ---
        from config_baseline_db import record
        _X, _yt, _idx = build_sequences(task["y"].astype(float), LAGS)
        _ntr = int(task["train"][_idx].sum()); _nte = int(task["test"][_idx].sum())
        record("LSTM-fixed", qlike=qm, ci95=qci, n_train=_ntr, n_test=_nte,
               role="trained network", source=__file__,
               notes=f"Li et al. spec, fixed split, {n_seeds} seeds")

    print(f"\n[lstm_baseline] SO WHAT: {verdict}")
    try:
        from xai_report import write_xai
        write_xai(__file__, xtitle, headline=verdict,
                  purpose="Strongest trained classical baseline (LSTM); the QRC must beat it. Rolling mode validates faithfulness vs Li et al.",
                  inputs=f"scaling_lib.load_task(); lags={LAGS}; mode={'rolling' if a.rolling else 'fixed'}",
                  method=(f"2-layer LSTM hidden {LSTM_HIDDEN}, ADAM lr {LSTM_LR}, batch {LSTM_BATCH}, {LSTM_EPOCHS} epochs "
                          f"(Li et al. 2026, FIXED); RV-only 3-lag input; variance-QLIKE; ladder from config/baselines.py."),
                  outputs="lstm_baseline_xai.txt", results_table=table, interpretation=verdict)
        print("[lstm_baseline] wrote lstm_baseline_xai.txt")
    except Exception as e:
        _bi.print("   (xai_report unavailable:", e, ")")
    print(f"\nDONE in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
