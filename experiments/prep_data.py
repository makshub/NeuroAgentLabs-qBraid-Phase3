#!/usr/bin/env python3
"""
experiments/prep_data.py
========================
Canonical, well-organized data preparation for the S&P 500 RV task -- rebuilt from the DAILY price
file (the same construction Li et al. use), with a fidelity check against our current processed
task so we catch any silent data discrepancy that could be capping us.

WHAT IT BUILDS (all monthly, date-aligned to 1950-01..2017-12 = 816 months, leak-free):
  rv_var      realized VARIANCE  = sum of squared daily log-returns in the month
  rv_vol      realized VOLATILITY= sqrt(rv_var)                 (Li models log of THIS)
  log_rv_var  log(rv_var)        -- our variance-QLIKE target
  log_rv_vol  log(rv_vol) = 0.5*log_rv_var  -- Li's target form
  rvq, rva    quarterly (3-mo) and annual (12-mo) trailing means of rv_var  (Li's RVq/RVa)
  ret, absret monthly signed log-return and |return| from daily closes (the leverage feature)
  dates, train_mask, test_mask
Plus a printed MANIFEST documenting each field's exact construction.

FIDELITY CHECK: rebuilds RV from daily and compares against the current task's y (load_task). If
they disagree, our pipeline's RV differs from the canonical daily construction -- a data bug worth
fixing before any more modeling. Also reports whether our y is log-VARIANCE or log-VOLATILITY (the
factor-of-2 question vs Li).

NO NETWORK (uses the local daily CSV). 

RUN
  python experiments/prep_data.py --daily-csv data\\raw\\spx_daily.csv
  python experiments/prep_data.py --daily-csv data\\raw\\spx_daily.csv --write   # also writes the npz

CHANGELOG
  1.2.2  build_weekly: DATE-CAP to [start_year,end_year] (default 1950-2017, MATCH monthly) +
         dedup dates -- fixes the uncapped full-history weeks (8504) & n_days=7 artifacts.
  1.2.1  add build_weekly() + --v4: WEEKLY RV track (~3,400 ISO weeks) from the same daily
         CSV; weekly HAR lags (4wk/13wk), within-week daily_ret stream, sum-of-squares sanity.
  1.1.1  initial: daily->monthly RV (var+vol), RVq/RVa, returns; fidelity check vs load_task;
         log-variance-vs-volatility diagnosis; optional clean npz writer with manifest.
"""
from __future__ import annotations

__version__ = "1.2.2"

import argparse
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "config"))
import qrc_config as qcfg                       # noqa: E402

try:
    import pandas as pd
except Exception:                               # noqa: BLE001
    pd = None


def _ts(): return time.strftime("%H:%M:%S")
def log(m="", i=0): print(f"[{_ts()}] {'  '*i}{m}", flush=True)


def build_monthly(daily_csv, start_year=1950, end_year=2017, with_daily=False):
    """Daily price CSV (Date,Close) -> monthly RV variance/vol + RVq/RVa + returns, 816 months.
    with_daily=True (v3): ALSO returns `daily_ret` (T, max_days) -- the signed daily log-returns
    WITHIN each month, NaN-padded to the longest month, leak-free (row t holds only month t's days;
    use n_days for the valid length). This is the stream the daily-input reservoir consumes."""
    df = pd.read_csv(daily_csv)
    dc = [c for c in df.columns if c.lower().startswith("date")][0]
    cc = [c for c in df.columns if c.lower().startswith("close")][0]
    df[dc] = pd.to_datetime(df[dc]); df = df.set_index(dc).sort_index()
    close = df[cc].astype(float)
    r = np.log(close).diff()                                # daily log returns
    # comprehensive monthly stats in one pass (v2: semivariance, bipower/jump, trading days)
    rv_d, rsp_d, rsm_d, bv_d, nd_d = {}, {}, {}, {}, {}
    daily_d = {}                                            # v3: keep the within-month daily return path
    for (yy, mm), gseg in r.groupby([r.index.year, r.index.month]):
        x = gseg.dropna().to_numpy()
        if x.size == 0:
            continue
        rv_d[(yy, mm)] = float(np.sum(x ** 2))                          # realized variance
        rsp_d[(yy, mm)] = float(np.sum(x[x > 0] ** 2))                  # upside semivariance
        rsm_d[(yy, mm)] = float(np.sum(x[x < 0] ** 2))                  # downside semivariance
        bv_d[(yy, mm)] = float((np.pi / 2) * np.sum(np.abs(x[1:]) * np.abs(x[:-1]))) if x.size > 1 else float(np.sum(x ** 2))
        nd_d[(yy, mm)] = int(x.size)                                    # trading days in the month
        daily_d[(yy, mm)] = x                                           # v3: signed daily returns, in order
    rv_var_series = pd.Series(rv_d)
    mret = np.log(close).groupby([close.index.year, close.index.month]).last().diff()  # monthly return
    idx = pd.date_range(f"{start_year}-01-31", f"{end_year}-12-31", freq="ME")
    keys = [(d.year, d.month) for d in idx]
    rvv = np.array([rv_d.get(k, np.nan) for k in keys], float)
    rsp = np.array([rsp_d.get(k, np.nan) for k in keys], float)
    rsm = np.array([rsm_d.get(k, np.nan) for k in keys], float)
    bv = np.array([bv_d.get(k, np.nan) for k in keys], float)
    ndays = np.array([nd_d.get(k, np.nan) for k in keys], float)
    ret = np.array([mret.get(k, np.nan) for k in keys], float)
    rvv[rvv <= 0] = np.nan
    rv_vol = np.sqrt(rvv)
    log_var = np.log(rvv); log_vol = np.log(rv_vol)
    # v2 derived
    jump = np.maximum(rvv - bv, 0.0)                        # jump variation (RV - BV, floored)
    cont = np.clip(bv, 1e-12, None)                         # continuous component ~ BV
    rsm = np.clip(rsm, 1e-12, None); rsp = np.clip(rsp, 1e-12, None)
    signed_jump = rsp - rsm                                 # signed jump (good - bad)
    rv_per_day = rvv / np.where(ndays > 0, ndays, np.nan)   # trading-day-normalized variance
    def trailing_mean(a, w):                                # leak-free trailing mean of past w months
        out = np.full(len(a), np.nan)
        for t in range(len(a)):
            lo = max(0, t - w + 1); seg = a[lo:t + 1]
            if np.isfinite(seg).any(): out[t] = np.nanmean(seg)
        return out
    rvq = trailing_mean(rvv, 3); rva = trailing_mean(rvv, 12)
    out = {"dates": idx, "rv_var": rvv, "rv_vol": rv_vol, "log_rv_var": log_var,
           "log_rv_vol": log_vol, "rvq": rvq, "rva": rva, "ret": ret, "absret": np.abs(ret),
           # ---- v2 fields ----
           "rs_plus": rsp, "rs_minus": rsm, "bv": bv, "cont": cont, "jump": jump,
           "signed_jump": signed_jump, "n_days": ndays, "rv_per_day": rv_per_day}
    if with_daily:
        # v3: pad the within-month daily return path to (T, max_days), NaN where the month is shorter.
        # leak-free by construction: row t contains ONLY month t's realized daily returns.
        max_days = max((len(daily_d[k]) for k in keys if k in daily_d), default=0)
        daily_ret = np.full((len(keys), max_days), np.nan)
        for ti, k in enumerate(keys):
            x = daily_d.get(k)
            if x is not None and x.size:
                daily_ret[ti, :x.size] = x
        out["daily_ret"] = daily_ret
        out["max_days"] = np.array([max_days])
    return out


def build_weekly(daily_csv, start_year=1950, end_year=2017, with_daily=True):
    """Daily price CSV (Date,Close) -> WEEKLY RV by ISO calendar week, the higher-frequency companion
    to the monthly build. DATE-CAPPED to [start_year, end_year] to MATCH the monthly build (1950-2017)
    so the two tracks are apples-to-apples and exclude pre-1950 reconstructed/Saturday-trading data.
    Same realized measures as v2 + the within-week daily_ret stream (v3-style). Leak-free."""
    df = pd.read_csv(daily_csv)
    dc = [c for c in df.columns if c.lower().startswith("date")][0]
    cc = [c for c in df.columns if c.lower().startswith("close")][0]
    df[dc] = pd.to_datetime(df[dc]); df = df.set_index(dc).sort_index()
    df = df[~df.index.duplicated(keep="last")]             # defensive: one row per date
    df = df[(df.index.year >= start_year) & (df.index.year <= end_year)]   # SAME window as monthly
    close = df[cc].astype(float)
    r = np.log(close).diff()                                # daily log returns
    iso = r.index.isocalendar()                            # year, week, day (aligned to r.index)
    wkey = pd.Series(list(zip(iso["year"].to_numpy(), iso["week"].to_numpy())), index=r.index)
    rows = []                                              # one tuple per ISO week
    for _, gseg in r.groupby(wkey, sort=False):
        x = gseg.dropna().to_numpy()
        if x.size == 0:
            continue
        rows.append((gseg.index.min(), gseg.index.max(),
                     float(np.sum(x ** 2)),                                    # rv_var
                     float(np.sum(x[x > 0] ** 2)), float(np.sum(x[x < 0] ** 2)),  # rs_plus/minus
                     float((np.pi / 2) * np.sum(np.abs(x[1:]) * np.abs(x[:-1]))) if x.size > 1 else float(np.sum(x ** 2)),  # bv
                     int(x.size), x, float(np.nansum(x))))                     # n_days, daily path, week return
    rows.sort(key=lambda z: z[0])                          # chronological by week-start date
    idx = pd.DatetimeIndex([w[1] for w in rows])           # week-ENDING dates
    rvv = np.array([w[2] for w in rows], float)
    rsp = np.array([w[3] for w in rows], float); rsm = np.array([w[4] for w in rows], float)
    bv = np.array([w[5] for w in rows], float)
    ndays = np.array([w[6] for w in rows], float); ret = np.array([w[8] for w in rows], float)
    rvv[rvv <= 0] = np.nan
    rv_vol = np.sqrt(rvv); log_var = np.log(rvv); log_vol = np.log(rv_vol)
    jump = np.maximum(rvv - bv, 0.0); cont = np.clip(bv, 1e-12, None)
    rsm = np.clip(rsm, 1e-12, None); rsp = np.clip(rsp, 1e-12, None)
    signed_jump = rsp - rsm
    rv_per_day = rvv / np.where(ndays > 0, ndays, np.nan)
    def trailing_mean(a, w):                                # leak-free trailing mean of past w weeks
        out = np.full(len(a), np.nan)
        for t in range(len(a)):
            lo = max(0, t - w + 1); seg = a[lo:t + 1]
            if np.isfinite(seg).any(): out[t] = np.nanmean(seg)
        return out
    rvq = trailing_mean(rvv, 4); rva = trailing_mean(rvv, 13)   # weekly: month(4wk) / quarter(13wk)
    out = {"dates": idx, "rv_var": rvv, "rv_vol": rv_vol, "log_rv_var": log_var,
           "log_rv_vol": log_vol, "rvq": rvq, "rva": rva, "ret": ret, "absret": np.abs(ret),
           "rs_plus": rsp, "rs_minus": rsm, "bv": bv, "cont": cont, "jump": jump,
           "signed_jump": signed_jump, "n_days": ndays, "rv_per_day": rv_per_day,
           "cadence": np.array(["weekly"])}
    if with_daily:
        max_days = max((len(w[7]) for w in rows), default=0)
        daily_ret = np.full((len(rows), max_days), np.nan)
        for ti, w in enumerate(rows):
            x = w[7]
            if x.size:
                daily_ret[ti, :x.size] = x
        out["daily_ret"] = daily_ret
        out["max_days"] = np.array([max_days])
    return out


def main():
    ap = argparse.ArgumentParser(description="Canonical RV data prep + fidelity check.")
    ap.add_argument("--daily-csv", dest="daily_csv", required=True)
    ap.add_argument("--write", action="store_true", help="write data/processed/sp500_clean.npz")
    ap.add_argument("--v2", action="store_true", help="name the output sp500_clean_v2.npz")
    ap.add_argument("--v3", action="store_true", help="v3: also store within-month daily_ret stream; name the output sp500_clean_v3.npz")
    ap.add_argument("--v4", action="store_true", help="v4: WEEKLY RV track from the same daily CSV (date-capped to match monthly); output sp500_clean_v4.npz")
    ap.add_argument("--start-year", dest="start_year", type=int, default=1950, help="weekly build window start (match monthly)")
    ap.add_argument("--end-year", dest="end_year", type=int, default=2017, help="weekly build window end (match monthly)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if pd is None:
        log("[ERROR] pandas required."); return 1

    if a.v4:
        log("=" * 84); log(f"DATA PREP (WEEKLY v4)  v{__version__}  window={a.start_year}-{a.end_year}"); log("=" * 84)
        d = build_weekly(a.daily_csv, start_year=a.start_year, end_year=a.end_year, with_daily=True)
        T = len(d["dates"]); cov = np.isfinite(d["rv_var"]).mean()
        log(f"  built {T} ISO weeks ({a.start_year}-{a.end_year})  RV coverage={cov*100:.0f}%", 1)
        dr = d["daily_ret"]; recon = np.nansum(dr ** 2, axis=1); fin = np.isfinite(d["rv_var"])
        max_err = float(np.nanmax(np.abs(recon[fin] - d["rv_var"][fin]))) if fin.any() else float("nan")
        nd = d["n_days"]
        log("  MANIFEST (weekly analogues of v2/v3):", 1)
        log("    rv_var   = sum of squared daily log-returns IN THE WEEK (realized VARIANCE)", 1)
        log("    rvq/rva  = trailing 4-week / 13-week mean of rv_var (weekly HAR month/quarter lags)", 1)
        log("    rv_per_day = rv_var / n_days (trading-day-normalized; the v2 target trick)", 1)
        log("    daily_ret  = within-week SIGNED daily returns (<=~5/week), NaN-padded; reservoir stream", 1)
        log(f"  SANITY rv_var == sum(daily_ret^2): max|err|={max_err:.2e} (must be ~0; leak-free reconstruction)", 1)
        log(f"  SANITY n_days/week min/median/max = {int(np.nanmin(nd))}/{int(np.nanmedian(nd))}/"
            f"{int(np.nanmax(nd))} (nominal 5)", 1)
        log(f"  split projection (73.5/26.5): train ~{int(T*0.735)} / test ~{T-int(T*0.735)} weeks; "
            f"feature-budget headroom vs monthly 569 ~{int(T*0.735)/569:.1f}x", 1)
        log("  NOTE: weekly RV is noisier than monthly (~5 daily terms vs ~22); its QLIKE scale is its "
            "OWN -- NOT comparable to monthly 0.176 / Li 0.2198.", 1)
        if a.write:
            try:
                import data_config as dcfg; outp = dcfg.PROCESSED_DIR / "sp500_clean_v4.npz"
            except Exception:                              # noqa: BLE001
                outp = _HERE.parent / "sp500_clean_v4.npz"
            outp.parent.mkdir(parents=True, exist_ok=True)
            np.savez(outp, dates=np.array([str(x.date()) for x in d["dates"]]),
                     **{k: v for k, v in d.items() if k != "dates"})
            log("-" * 84); log(f"  wrote weekly npz: {outp}", 1)
            log("  fields: " + ", ".join(k for k in d if k != "dates") + ", dates", 1)
        log("=" * 84)
        return 0

    log("=" * 84); log(f"DATA PREP + FIDELITY CHECK  v{__version__}")
    log("=" * 84)
    d = build_monthly(a.daily_csv, with_daily=a.v3)
    T = len(d["dates"]); cov = np.isfinite(d["rv_var"]).mean()
    log(f"  built {T} months  RV coverage={cov*100:.0f}%", 1)
    log("  MANIFEST:", 1)
    log("    rv_var   = sum of squared daily log-returns per month (realized VARIANCE)", 1)
    log("    rv_vol   = sqrt(rv_var)                                (realized VOLATILITY; Li logs this)", 1)
    log("    rvq/rva  = trailing 3-mo / 12-mo mean of rv_var        (Li's RVq / RVa)", 1)
    log("    ret      = monthly log-return from daily closes; absret=|ret|  (leverage feature)", 1)
    log("    [v2] rs_minus/rs_plus = downside/upside realized semivariance (Patton-Sheppard); "
        "downside is a stronger RV predictor", 1)
    log("    [v2] bv/cont/jump     = bipower variation (jump-robust continuous part) + jump = max(RV-BV,0)", 1)
    log("    [v2] rv_per_day       = RV / trading-days (stationarity); signed_jump = rs_plus-rs_minus", 1)
    if a.v3:
        dr = d["daily_ret"]; md = int(d["max_days"][0])
        valid = np.isfinite(dr).sum(1)
        log(f"    [v3] daily_ret        = within-month SIGNED daily log-returns, shape ({T}, {md}), "
            f"NaN-padded; valid-len per row == n_days (leak-free: row t = month t's days only)", 1)
        log(f"         daily_ret check: rows with data={int((valid>0).sum())}/{T}, "
            f"max valid-len={int(valid.max()) if valid.size else 0} (== max_days {md})", 1)
    log(f"    log_rv_var: mean={np.nanmean(d['log_rv_var']):.3f} std={np.nanstd(d['log_rv_var']):.3f}", 1)
    log(f"    log_rv_vol: mean={np.nanmean(d['log_rv_vol']):.3f} std={np.nanstd(d['log_rv_vol']):.3f}", 1)

    # FIDELITY CHECK vs current task
    log("-" * 84)
    try:
        import scaling_lib as S
        task = S.load_task(); y = task["y"]; nm, ns = task["norm"]
        y_raw = y * ns + nm                                  # un-standardize -> log-RV the pipeline uses
        n = min(len(y_raw), T)
        for name in ("log_rv_var", "log_rv_vol"):
            ours = d[name][:n]; theirs = y_raw[:n]
            m = np.isfinite(ours) & np.isfinite(theirs)
            if m.sum() > 50:
                corr = float(np.corrcoef(ours[m], theirs[m])[0, 1])
                bias = float(np.mean(theirs[m] - ours[m]))
                log(f"  vs current task y: as {name:11s} corr={corr:.4f}  mean(theirs-ours)={bias:+.3f}", 1)
        log(f"  task norm_mean={nm:.3f} -> our y is log-{'VARIANCE' if nm < -5 else 'VOLATILITY (or scaled)'}; "
            f"daily log_rv_var mean={np.nanmean(d['log_rv_var']):.3f}", 1)
        log("  READ: corr~1.0 on log_rv_var with ~0 bias => our RV matches the canonical daily build. "
            "A low corr or large bias => a data discrepancy to fix.", 1)
    except Exception as e:                                  # noqa: BLE001
        log(f"  [fidelity check skipped] {type(e).__name__}: {e} (run where the processed task exists)", 1)

    if a.write:
        out = Path(a.out) if a.out else (qcfg.__dict__.get("DATA_DIR", _HERE.parent / "data") )
        if a.v3:   name = "sp500_clean_v3.npz"
        elif a.v2: name = "sp500_clean_v2.npz"
        else:      name = "sp500_clean.npz"
        try:
            import data_config as dcfg
            outp = dcfg.PROCESSED_DIR / name
        except Exception:                                  # noqa: BLE001
            outp = _HERE.parent / name
        outp.parent.mkdir(parents=True, exist_ok=True)
        np.savez(outp, dates=np.array([str(x.date()) for x in d["dates"]]),
                 **{k: v for k, v in d.items() if k != "dates"})
        log("-" * 84); log(f"  wrote clean npz: {outp}", 1)
        log("  fields: " + ", ".join(k for k in d if k != "dates") + ", dates", 1)
    log("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
