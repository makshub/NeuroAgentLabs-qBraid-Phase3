#!/usr/bin/env python3
"""
experiments/li_replicate.py
===========================
FALL BACK TO LI, THEN ADD QUDITS. A faithful replication of Li et al. (PRR 8, 023028) on our data,
with the qudit reservoir as the on-top innovation. This is the "stop probing piecemeal, build the
whole recipe" harness. It assembles the FOUR ingredients we had been missing one at a time:

  1. RICH feature pool (Li's Table I, not just 3 HAR horizons):
        RV lags {1,2,3,6,12}, RV averages {1,3,12} (HAR), and -- the piece we never had --
        the lagged MONTHLY RETURN and |return| (the leverage effect: the most predictive exogenous
        signal for volatility), plus optional FRED macros.
  2. FORWARD-SELECTION readout (Li's wrapper), not abs-corr top-k.
  3. ROLLING window (re-fit the linear readout each test month), Li's protocol.
  4. The QUDIT reservoir on the SELECTED feature set (our novelty; Li is qubit-only).

Stages (each prints a QLIKE vs the wall HAR=0.3209 / HAR-rolling=0.3119 / ESN=0.3080 / Li=0.2198):
  S1 classical HAR (fixed + rolling)                  -- reference
  S2 classical RICH + forward-selection + rolling     -- the new CLASSICAL floor
  S3 reservoir on the selected features (rolling readout) + four-column anti-spoofing   [--with-reservoir]

Leak-free throughout: every feature at month t uses values known at <= t-1; forward selection uses
only the initial training window; the rolling readout for test month t is fit only on months < t.

DATA (NETWORK -> run on the real machine): returns via yfinance ^GSPC monthly; macros via FRED.
  --no-returns / --no-macro to skip either;  --csv-dir for offline FRED.

RUN
  python experiments/li_replicate.py                          # classical floor (S1,S2)
  python experiments/li_replicate.py --with-reservoir --d 2   # + reservoir (Li-faithful qubit)
  python experiments/li_replicate.py --with-reservoir --d 4   # + qudit upgrade

CHANGELOG
  1.1.2  robust returns fetch (stooq primary -> yfinance retry/backoff -> --returns-csv); hard
         abort if returns coverage <50% so the leverage feature can never be silently dropped.
  1.1.1  initial: rich-feature pool (incl. returns), forward-selection readout, rolling evaluation,
         classical floor (S1,S2) + reservoir-on-selected-features four-column under rolling (S3).
         Reuses robust_readout (forward_select/ridge/qlike/har_features), rolling_probe (eval_*,
         build_macro), dsweep (HAR_NI), qudit_engine. Returns fetched via yfinance.
"""
from __future__ import annotations

__version__ = "1.1.2"

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "config"))
import qrc_config as qcfg                       # noqa: E402
import scaling_lib as S                         # noqa: E402
import robust_readout as RR                     # noqa: E402
import rolling_probe as RPb                     # noqa: E402  (eval_fixed, eval_rolling, build_macro)
from qudit_engine import QuditReservoir, QuditParams   # noqa: E402

try:
    import pandas as pd
except Exception:                               # noqa: BLE001
    pd = None


def _ts(): return time.strftime("%H:%M:%S")
def log(m="", i=0): print(f"[{_ts()}] {'  '*i}{m}", flush=True)
def xai(m, i=1): log(f"XAI> {m}", i)


def fetch_returns(index, start="1949-12-01", end="2018-02-01", csv=None):
    """Monthly S&P log return aligned to `index` (month-end). Tries, in order: a local CSV
    (--returns-csv), stooq (^SPX, keyless, no rate limit), then yfinance ^GSPC with retry/backoff.
    Returns a (T,) array (NaN where unavailable). Raises if every source fails."""
    import io
    import urllib.request

    def _to_returns(close):
        close = close.resample("ME").last()
        return np.log(close).diff().reindex(index).to_numpy(dtype=float)

    errs = []
    # 1) local CSV (Date + Close columns)
    if csv:
        try:
            df = pd.read_csv(csv)
            dc = [c for c in df.columns if c.lower().startswith("date")][0]
            cc = [c for c in df.columns if c.lower().startswith("close")][0]
            df[dc] = pd.to_datetime(df[dc])
            return _to_returns(df.set_index(dc)[cc].astype(float))
        except Exception as e:                              # noqa: BLE001
            errs.append(f"csv:{e}")
    # 2) stooq monthly (keyless, reliable)
    try:
        url = "https://stooq.com/q/d/l/?s=^spx&i=m"
        with urllib.request.urlopen(url, timeout=30) as r:
            raw = r.read().decode("utf-8")
        df = pd.read_csv(io.StringIO(raw))
        df["Date"] = pd.to_datetime(df["Date"])
        return _to_returns(df.set_index("Date")["Close"].astype(float))
    except Exception as e:                                  # noqa: BLE001
        errs.append(f"stooq:{e}")
    # 3) yfinance with retry/backoff
    try:
        import yfinance as yf
        for attempt in range(4):
            try:
                df = yf.download("^GSPC", start=start, end=end, interval="1mo",
                                 progress=False, auto_adjust=True)
                if df is not None and len(df):
                    close = df["Close"]
                    if hasattr(close, "columns"):
                        close = close.iloc[:, 0]
                    return _to_returns(close)
            except Exception as ee:                         # noqa: BLE001
                errs.append(f"yf{attempt}:{ee}")
            time.sleep(5 * (attempt + 1))                   # backoff for rate limits
    except Exception as e:                                  # noqa: BLE001
        errs.append(f"yfimport:{e}")
    raise RuntimeError("returns fetch failed from all sources -> " + " | ".join(errs[-3:]))


def build_rich(y, index, use_returns, use_macro, trm, csv_dir, returns_csv=None):
    """Build Li's rich feature pool (T, F) leak-free; return (M, names). Imputation done by caller."""
    T = len(y); cols, names = [], []
    for L in (1, 2, 3, 6, 12):                              # RV lags (strictly past)
        c = np.full(T, np.nan); c[L:] = y[:-L]; cols.append(c); names.append(f"RVlag{L}")
    har = RR.har_features(y, (1, 3, 12))                    # RV averages (already strictly past)
    for j, L in enumerate((1, 3, 12)):
        cols.append(har[:, j]); names.append(f"RVavg{L}")
    if use_returns:
        r = fetch_returns(index, csv=returns_csv)
        rl = np.full(T, np.nan); rl[1:] = r[:-1]
        al = np.full(T, np.nan); al[1:] = np.abs(r[:-1])
        cov = np.isfinite(rl).mean()
        log(f"  returns: coverage all={cov*100:.0f}%  (the leverage feature -- the point of this run)", 1)
        if cov < 0.5:
            raise RuntimeError(f"returns coverage only {cov*100:.0f}% -- ABORTING rather than running "
                               f"without the leverage feature. Provide --returns-csv <file with Date,Close> "
                               f"or re-run when the data source is reachable.")
        cols.append(rl); names.append("ret_lag1")
        cols.append(al); names.append("absret_lag1")
    if use_macro:
        valid = np.isfinite(y)
        Mz, labels, _ = RPb.build_macro(index, trm, np.zeros(T, bool), valid, csv_dir)
        for i, lab in enumerate(labels):
            cols.append(Mz[:, i]); names.append(lab)
    M = np.column_stack(cols)
    return M, names


def standardize_impute(M, trm):
    """Standardize on train rows, impute missing with 0 (=train mean). Returns Mz."""
    mu = np.nanmean(M[trm], axis=0); sd = np.nanstd(M[trm], axis=0)
    sd[~np.isfinite(sd) | (sd < 1e-12)] = 1.0
    Mz = (M - mu) / sd; Mz[~np.isfinite(Mz)] = 0.0
    return Mz


def inject_reservoir(Mz_sel, d, n_memory, g, tau, K, seed, scored):
    """Parallel single-step injection of the selected feature columns into a d-qudit reservoir.
    n_input = #selected columns; Q = n_input + n_memory. Returns (T, F) reservoir features."""
    k = Mz_sel.shape[1]
    # map standardized features to [0, pi] encoding range via a squashing function, then scale=1/pi
    ang = (np.tanh(Mz_sel) * 0.5 + 0.5) * np.pi                # tanh squash -> (0,pi)
    p = QuditParams(n_input=k, n_memory=n_memory, d=d, J=qcfg.ISING["J"], h=g, tau=tau,
                    trotter_steps=2, washout=qcfg.WASHOUT, K=K, seed=int(seed))
    eng = QuditReservoir(p); scale = 1.0 / np.pi
    probe = eng.run((ang[scored[0]] * scale).reshape(1, k), init="zero", apply_washout=False,
                    correlators=True)[-1]
    feats = np.zeros((Mz_sel.shape[0], probe.shape[0]))
    for t in scored:
        feats[t] = eng.run((ang[t] * scale).reshape(1, k), init="zero", apply_washout=False,
                           correlators=True)[-1]
    return feats


def main():
    ap = argparse.ArgumentParser(description="Faithful Li replication + qudit reservoir.")
    ap.add_argument("--no-returns", dest="no_returns", action="store_true")
    ap.add_argument("--no-macro", dest="no_macro", action="store_true")
    ap.add_argument("--csv-dir", dest="csv_dir", default=None)
    ap.add_argument("--returns-csv", dest="returns_csv", default=None,
                    help="local CSV with Date,Close columns (offline S&P returns)")
    ap.add_argument("--max-feats", dest="max_feats", type=int, default=8)
    ap.add_argument("--with-reservoir", dest="with_res", action="store_true")
    ap.add_argument("--d", type=int, default=2)
    ap.add_argument("--n-memory", dest="n_memory", type=int, default=3)
    ap.add_argument("--g", type=float, default=1.5); ap.add_argument("--tau", type=float, default=0.3)
    ap.add_argument("--K", type=int, default=600); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--res-max-inputs", dest="res_max_inputs", type=int, default=6,
                    help="cap #selected features injected into the reservoir (Q=inputs+n_memory)")
    ap.add_argument("--start", default="1950-01-31"); ap.add_argument("--n-months", dest="n_months", type=int, default=816)
    a = ap.parse_args()

    log("=" * 88); log(f"LI REPLICATION + QUDIT  v{__version__}  (rich features + forward-select + rolling)")
    log("=" * 88)
    xai("the full recipe: Li's rich feature pool (incl. the RETURNS/leverage signal we were missing) "
        "+ forward-selection readout + rolling window, then the qudit reservoir on the selected set. "
        "Wall: HAR=0.3209  HAR-rolling=0.3119  ESN=0.3080  Li QR2=0.2198.", 0)

    task = S.load_task()
    y, norm = task["y"], task["norm"]
    T = len(y); wash = qcfg.WASHOUT; ar = np.arange(T)
    valid = (ar >= wash) & np.isfinite(y)
    trm = task["train"] & valid; tem = task["test"] & valid
    alphas = qcfg.RIDGE_ALPHAS
    if pd is None:
        log("  [ERROR] pandas required.", 1); return 1
    index = pd.date_range(a.start, periods=a.n_months, freq="ME")
    log(f"  task: T={T} train={int(trm.sum())} test={int(tem.sum())} "
        f"HAR(locked)={task['har_qlike']:.4f}", 1)
    log("-" * 88)

    # S1 -- HAR reference (fixed + rolling)
    har = RR.har_features(y, (1, 3, 12))
    a_har = RPb.select_alpha(har, y, np.where(trm)[0], alphas)
    q_har_fix = RPb.eval_fixed(har, y, trm, tem, a_har, norm)
    q_har_roll = RPb.eval_rolling(har, y, valid, tem, a_har, norm)
    log(f"  S1  HAR fixed={q_har_fix:.4f}   HAR rolling={q_har_roll:.4f}", 1)

    # S2 -- rich features + forward selection + rolling (the new CLASSICAL floor)
    try:
        M, names = build_rich(y, index, not a.no_returns, not a.no_macro, trm, a.csv_dir, a.returns_csv)
    except Exception as e:                                  # noqa: BLE001
        log(f"  [data fetch failed] {type(e).__name__}: {e}", 1)
        log("  -> run on the real machine (needs yfinance/FRED), or use --no-returns/--no-macro/--csv-dir.", 1)
        return 1
    Mz = standardize_impute(M, trm)
    sel, a_sel = RR.forward_select(Mz, y, np.where(trm)[0], alphas, max_feats=a.max_feats)
    sel_names = [names[i] for i in sel]
    q_rich_roll = RPb.eval_rolling(Mz[:, sel], y, valid, tem, a_sel, norm)
    q_rich_fix = RPb.eval_fixed(Mz[:, sel], y, trm, tem, a_sel, norm)
    log(f"  S2  forward-selected {len(sel)} feats: {sel_names}", 1)
    log(f"      RICH fixed={q_rich_fix:.4f}   RICH rolling={q_rich_roll:.4f}   "
        f"(vs HAR-rolling {q_har_roll:.4f}, ESN 0.3080, Li 0.2198)", 1)
    best_classical = min(q_rich_roll, q_rich_fix)
    if best_classical < 0.3080:
        log(f"      -> RICH+rolling BEATS ESN (0.3080). New classical floor = {best_classical:.4f}.", 1)
    elif best_classical < q_har_roll - 1e-3:
        log(f"      -> RICH+rolling beats HAR-rolling. Progress; floor = {best_classical:.4f}.", 1)
    else:
        log(f"      -> RICH features do not beat HAR-rolling on our data (floor stays ~{q_har_roll:.4f}).", 1)

    # S3 -- reservoir on the selected features (rolling readout) + four-column
    if a.with_res:
        log("-" * 88)
        scored = np.where(trm | tem)[0]
        k = min(len(sel), a.res_max_inputs)
        sel_res = sel[:k]
        Q = k + a.n_memory; dim = a.d ** Q
        log(f"  S3  reservoir d={a.d} inject {k} feats {[names[i] for i in sel_res]}  "
            f"n_memory={a.n_memory} Q={Q} D={dim}", 1)
        if dim > 70000:
            log(f"      [skip] D={dim} too large here; lower --res-max-inputs or use d=2.", 1)
        else:
            res = inject_reservoir(Mz[:, sel_res], a.d, a.n_memory, a.g, a.tau, a.K, a.seed, scored)
            # rolling readout on reservoir features (forward-select reservoir features on initial train)
            rsel, r_al = RR.forward_select(res, y, np.where(trm)[0], alphas, max_feats=12)
            q_res_roll = RPb.eval_rolling(res[:, rsel], y, valid, tem, r_al, norm)
            # hybrid: classical rich (selected) + reservoir, forward-selected together, rolling
            hyb = np.column_stack([Mz[:, sel], res])
            hsel, h_al = RR.forward_select(hyb, y, np.where(trm)[0], alphas, max_feats=12)
            q_hyb_roll = RPb.eval_rolling(hyb[:, hsel], y, valid, tem, h_al, norm)
            log(f"      reservoir-alone rolling = {q_res_roll:.4f}   hybrid(rich+res) rolling = {q_hyb_roll:.4f}", 1)
            log(f"      FOUR-COLUMN (rolling): HARclassic={q_rich_roll:.4f}  reservoir={q_res_roll:.4f}  "
                f"hybrid={q_hyb_roll:.4f}", 1)
            best = min(q_rich_roll, q_res_roll, q_hyb_roll)
            tag = ("BEATS Li 0.2198!!" if best < 0.2198 else "beats ESN" if best < 0.3080
                   else "beats HAR-rolling" if best < q_har_roll else "no gain")
            if q_hyb_roll < q_rich_roll - 1e-3 and q_res_roll < 0.375:
                log(f"      VERDICT: GENUINE quantum value (hybrid<classical AND reservoir is real). best={best:.4f} ({tag})", 1)
            elif q_hyb_roll < q_rich_roll - 1e-3:
                log(f"      VERDICT: SPOOFED (hybrid<classical but reservoir-alone weak). best={best:.4f} ({tag})", 1)
            else:
                log(f"      VERDICT: reservoir adds nothing over classical here. best={best:.4f} ({tag})", 1)

    log("=" * 88)
    log("READ: S2 is the new classical floor (the number to beat with the reservoir). If S2 already "
        "beats ESN, the headline shifts: replicate-first WORKED and the reservoir must beat the "
        "stronger floor. 8-seed confirm any reservoir win before claiming it.", 1)
    log("=" * 88)
    return 0


if __name__ == "__main__":
    sys.exit(main())
