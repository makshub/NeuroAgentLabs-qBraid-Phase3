#!/usr/bin/env python3
"""
data/06_make_returns.py
-----------------------
Build MONTHLY S&P 500 log-returns from the SAME cached daily closes that
01_fetch_sp500.py uses, grouped by the SAME monthly periods, then aligned to the
exact month index of sp500_logRV.npz. This gives an exogenous series perfectly
row-aligned to the RV/angle series for 08_multivariate.py.

Monthly return is the classic leverage-effect driver of volatility: a negative
monthly return tends to precede higher future volatility -- a nonlinear RV x return
interaction that the univariate HAR-RV cannot use, but a multivariate reservoir can.

Inputs : data/raw/spx_daily.csv  (Date, Close)   [same cache as 01_fetch_sp500.py]
         data/sp500_logRV.npz     (months index to align to)
Output : data/processed/sp500_returns.npz   keys: months, ret   (ret length == #months)

    python data/06_make_returns.py
Then   : python experiments/08_multivariate.py --exog_npz data/processed/sp500_returns.npz --exog_key ret
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW  = ROOT / "data" / "raw" / "spx_daily.csv"
LOGRV = ROOT / "data" / "sp500_logRV.npz"
OUT  = ROOT / "data" / "processed" / "sp500_returns.npz"
sys.path.insert(0, str(ROOT / "config"))


def _daily_close(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    if "date" not in cols or "close" not in cols:
        sys.exit(f"need Date+Close columns in {path}, got {list(df.columns)}")
    s = df[[cols["date"], cols["close"]]].copy(); s.columns = ["Date", "Close"]
    s["Date"] = pd.to_datetime(s["Date"])
    return s.dropna().set_index("Date")["Close"].astype(float).sort_index()


def main():
    if not RAW.exists():
        sys.exit(f"missing {RAW}\n  -> run `python data/01_fetch_sp500.py` first (it caches the CSV).")
    if not LOGRV.exists():
        sys.exit(f"missing {LOGRV}\n  -> run `python data/01_fetch_sp500.py` first.")

    close = _daily_close(RAW)
    log_ret = np.log(close / close.shift(1)).dropna()
    # SAME monthly grouping as 01_fetch_sp500._monthly_log_rv -> rows align to logRV
    monthly = log_ret.groupby(log_ret.index.to_period("M")).sum()
    monthly.index = monthly.index.astype(str)

    months = np.load(LOGRV, allow_pickle=True)["months"].astype(str)
    ret = monthly.reindex(months).to_numpy(dtype=np.float64)   # align + NaN where missing
    n_missing = int(np.isnan(ret).sum())

    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, months=months, ret=ret)
    print(f"[OK] monthly returns -> {OUT}")
    print(f"     months={len(months)}  range {months[0]}..{months[-1]}  "
          f"missing={n_missing}  ret[min/mean/max]="
          f"{np.nanmin(ret):.4f}/{np.nanmean(ret):.4f}/{np.nanmax(ret):.4f}")

    try:
        from xai_report import write_xai
        write_xai(
            script_file=str(Path(__file__)),
            title="Monthly S&P 500 log-returns (exogenous driver for the multivariate reservoir)",
            purpose="Derive monthly log-returns from the cached daily closes, aligned to the RV "
                    "month index, as the exogenous input for 08_multivariate.py.",
            inputs={"daily closes": str(RAW), "align to": str(LOGRV)},
            method=["daily log-returns r_t=log(C_t/C_{t-1}); monthly return = sum of r_t within "
                    "each calendar month (same grouping as monthly RV); reindex to logRV months."],
            outputs={str(OUT): "months + ret (row-aligned to RV/angles)"},
            results_table=f"  months={len(months)}  missing={n_missing}  "
                          f"mean monthly ret={np.nanmean(ret):+.4f}",
            interpretation=["Monthly return is the leverage-effect driver: negative returns tend to "
                            "precede higher volatility. HAR-RV cannot use it (univariate); the "
                            "multivariate reservoir can, via cross-correlators <Z_rv . Z_ret>."],
            glossary=["log-return r=log(C_t/C_{t-1}); monthly return = sum of daily r in the month."],
            caveats=["Return for month m is known at month-end m, so it is a valid predictor for "
                     "month m+1; ensure 08 uses it without look-ahead (lag handled by lag_window)."])
    except Exception as e:
        print(f"   [xai skipped: {e}]")


if __name__ == "__main__":
    main()
