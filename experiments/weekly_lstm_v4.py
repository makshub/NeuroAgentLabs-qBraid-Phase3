#!/usr/bin/env python3
"""
experiments/weekly_lstm_v4.py -- LSTM baseline for the weekly-RV track (v4, S2 completeness).

A recurrent neural net trained end-to-end (Hochreiter & Schmidhuber 1997): reads the last L weeks of
log-variance and predicts next week's log-variance; evaluated with the project's variance-QLIKE.
FIXED-SPLIT protocol (train once on the canonical training weeks, predict the canonical test weeks) so
it is directly comparable to HAR/ESN/GARCH on the same test set. (On the monthly track the fixed-split
LSTM was 0.3694; a rolling re-estimation protocol was stronger at 0.3308 -- a protocol effect, recorded
as a finding; here we use fixed-split for wall comparability.)

Leak-free: input standardisation uses TRAIN-era weeks only; for target week w the input window is weeks
[w-L, w-1]. 8 seeds (42-49) with a 95% CI (Student-t). Same canonical test weeks as every weekly model.

CITATION: Hochreiter, S. & Schmidhuber, J. (1997), Long Short-Term Memory, Neural Computation 9(8),
1735-1780.

RUN:
  python experiments/weekly_lstm_v4.py --npz data/processed/sp500_clean_v4.npz

CHANGELOG
  4.1.1  initial weekly LSTM: L=13-week input window, hidden=32, fixed-split, 8-seed CI; log-variance
         target, variance-QLIKE eval; canonical split; upsert into weekly_wall_v4.csv.
"""
import argparse
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "config"))

from robust_readout import qlike
from weekly_split_v4 import canonical_split, upsert_wall_row
try:
    from xai_report import write_xai
except Exception:                            # noqa: BLE001
    write_xai = None

__version__ = "4.1.1"
LSTM_CITE = ("Hochreiter, S. & Schmidhuber, J. (1997), Long Short-Term Memory, Neural Computation "
             "9(8), 1735-1780")


def log(msg, indent=0):
    print(f"[{time.strftime('%H:%M:%S')}] {'  ' * indent}{msg}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Weekly LSTM baseline on the v4 track.")
    ap.add_argument("--npz", default="data/processed/sp500_clean_v4.npz")
    ap.add_argument("--train-frac", dest="train_frac", type=float, default=0.735)
    ap.add_argument("--target", default="rv_var")
    ap.add_argument("--L", type=int, default=13, help="input window (weeks); 13 = HAR quarter")
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46, 47, 48, 49])
    ap.add_argument("--out-dir", dest="out_dir", default=str(Path(__file__).resolve().parent))
    a = ap.parse_args()

    log("=" * 84); log(f"WEEKLY LSTM  v{__version__}  (v4 track, completeness baseline)"); log("=" * 84)
    try:
        import torch
        import torch.nn as nn
    except Exception as e:                   # noqa: BLE001
        log(f"[ERROR] torch is required (pip install torch). {type(e).__name__}: {e}", 1); return 1

    z = np.load(a.npz, allow_pickle=True)
    rv = np.asarray(z[a.target], float); logrv = np.asarray(z["log_rv_var"], float)
    T = rv.size
    tr_w, te_w = canonical_split(a.npz, a.train_frac, target=a.target)
    split_time = int(te_w[0])
    s = np.where(np.isfinite(logrv), logrv, np.nan)
    fin_tr = np.isfinite(s) & (np.arange(T) < split_time)
    mu = float(np.mean(s[fin_tr])); sd = float(np.std(s[fin_tr])) or 1.0
    s_std = np.where(np.isfinite(s), (s - mu) / sd, 0.0)
    L = a.L
    log(f"loaded {a.npz}: {T} weeks; CANONICAL split train={tr_w.size}/test={te_w.size} (same test weeks "
        f"as HAR/ESN/GARCH); input window L={L} weeks", 1)
    log(f"net: LSTM hidden={a.hidden}, {a.epochs} epochs, Adam lr={a.lr}; fixed-split protocol", 1)

    def make_seqs(weeks):
        X = np.stack([s_std[w - L:w] for w in weeks])[:, :, None].astype("float32")  # (N,L,1)
        y = s_std[weeks].astype("float32")                                           # standardized target
        rvt = rv[weeks].astype("float64")                                            # raw variance target
        return X, y, rvt

    Xtr, ytr, _ = make_seqs(tr_w)
    Xte, _, rv_te = make_seqs(te_w)
    pers = qlike(rv[te_w], rv[te_w - 1])

    class LSTMReg(nn.Module):
        def __init__(self, hidden):
            super().__init__()
            self.lstm = nn.LSTM(1, hidden, batch_first=True)
            self.fc = nn.Linear(hidden, 1)

        def forward(self, x):
            o, _ = self.lstm(x)
            return self.fc(o[:, -1, :]).squeeze(-1)

    Xtr_t = torch.from_numpy(Xtr); ytr_t = torch.from_numpy(ytr); Xte_t = torch.from_numpy(Xte)
    t0 = time.time(); per_seed = []
    for i, seed in enumerate(a.seeds):
        torch.manual_seed(seed); np.random.seed(seed)
        net = LSTMReg(a.hidden)
        opt = torch.optim.Adam(net.parameters(), lr=a.lr)
        lossf = nn.MSELoss()
        net.train()
        for _ in range(a.epochs):
            opt.zero_grad(); out = net(Xtr_t); loss = lossf(out, ytr_t); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            pred_std = net(Xte_t).numpy()
        h = np.exp(np.clip(pred_std * sd + mu, -30, 30))         # back to variance
        q = qlike(rv_te, h); per_seed.append(q)
        log(f"seed {seed}: QLIKE {q:.4f}  [{i+1}/{len(a.seeds)}, {time.time()-t0:.1f}s]", 1)

    per_seed = np.array(per_seed); n = per_seed.size
    mean = float(per_seed.mean()); std = float(per_seed.std(ddof=1)) if n > 1 else 0.0
    tcrit = {2: 12.71, 3: 4.303, 4: 3.182, 8: 2.365, 16: 2.131}.get(n, 2.365)
    ci = tcrit * std / np.sqrt(n)
    log("-" * 84)
    log(f"LSTM-weekly: QLIKE {mean:.4f} +/- {ci:.4f} (95% CI, n={n}); per-seed "
        f"[{per_seed.min():.4f}, {per_seed.max():.4f}]", 1)
    log(f"  vs persistence {pers:.4f}: {(mean/pers-1)*100:+.1f}%   beats persistence? "
        f"{'YES' if mean < pers else 'NO'}", 1)
    log("XAI> fixed-split LSTM (comparable to the wall). A rolling-re-estimation protocol is typically "
        "stronger but not wall-comparable; we report the fixed-split number here.", 1)

    run_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    row = {"run_utc": run_utc, "track": "weekly_v4", "model": "LSTM_weekly", "qlike": f"{mean:.6f}",
           "qlike_ci95": f"{ci:.6f}", "n_seeds": str(n), "vs_persistence_pct": f"{(mean/pers-1)*100:.2f}",
           "beats_persistence": ("yes" if mean < pers else "no"), "n_train": tr_w.size, "n_test": te_w.size,
           "target": a.target, "citation": LSTM_CITE}
    csv_p = Path(a.out_dir) / "weekly_wall_v4.csv"
    upsert_wall_row(csv_p, row)
    log(f"upserted LSTM_weekly into {csv_p}", 1)

    if write_xai is not None:
        try:
            write_xai(__file__, "Weekly LSTM baseline (v4 track)",
                      "Recurrent-net completeness baseline for the weekly wall (fixed-split protocol).",
                      inputs=f"{a.npz}: weekly log-variance; L={L}-week windows; canonical "
                             f"train={tr_w.size}/test={te_w.size}.",
                      method=f"LSTM hidden={a.hidden}, {a.epochs} epochs Adam lr={a.lr}; log-variance target; "
                             "variance-QLIKE; 8 seeds (42-49).",
                      outputs="LSTM_weekly row in weekly_wall_v4.csv.",
                      results_table=f"  LSTM_weekly  QLIKE {mean:.4f} +/- {ci:.4f} (n={n})",
                      interpretation=f"LSTM-weekly {mean:.4f} vs persistence {pers:.4f} ({(mean/pers-1)*100:+.1f}%). "
                                     "Fixed-split protocol for comparability with the wall.",
                      caveats="Fixed-split (not rolling). Weekly QLIKE has its own scale (not vs monthly/Li). "
                              "log-variance modelling guarantees positive h.")
            log("wrote weekly_lstm_v4_xai.txt", 1)
        except Exception as e:               # noqa: BLE001
            log(f"[xai skipped] {type(e).__name__}: {e}", 1)
    log("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
