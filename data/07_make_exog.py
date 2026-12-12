#!/usr/bin/env python3
"""
data/07_make_exog.py
--------------------
Build a MULTI-CHANNEL exogenous panel for the multivariate volatility reservoir, all
derived from the SAME cached daily closes (data/raw/spx_daily.csv) and aligned to the
RV month index. Each channel is information the univariate HAR-RV structurally cannot use:

  ret    monthly log-return  = sum of daily log-returns      (leverage: neg ret -> higher vol)
  dsemi  downside semivariance = log(sum of squared NEGATIVE daily returns)
                                 ("bad" volatility; HAR-RV blends up/down moves, this splits it)
  rskew  realized skewness   = sqrt(n) * sum r^3 / (sum r^2)^1.5
                                 (asymmetry; negative skew predicts higher future vol)

Output : data/processed/sp500_exog.npz   keys: months, ret, dsemi, rskew
    python data/07_make_exog.py
Then   : python experiments/08_multivariate.py --exog_npz data/processed/sp500_exog.npz \\
                 --exog_keys ret,dsemi --L_rv 3 --L_ex 1 --M 5 --g 1.5
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "spx_daily.csv"
LOGRV = ROOT / "data" / "sp500_logRV.npz"
OUT = ROOT / "data" / "processed" / "sp500_exog.npz"
sys.path.insert(0, str(ROOT / "config"))


def _daily_close(path: Path) -> pd.Series:
    df = pd.read_csv(path); cols = {c.lower(): c for c in df.columns}
    if "date" not in cols or "close" not in cols:
        sys.exit(f"need Date+Close in {path}, got {list(df.columns)}")
    s = df[[cols["date"], cols["close"]]].copy(); s.columns = ["Date", "Close"]
    s["Date"] = pd.to_datetime(s["Date"])
    return s.dropna().set_index("Date")["Close"].astype(float).sort_index()


def main():
    if not RAW.exists(): sys.exit(f"missing {RAW}\n  -> run `python data/01_fetch_sp500.py` first.")
    if not LOGRV.exists(): sys.exit(f"missing {LOGRV}\n  -> run `python data/01_fetch_sp500.py` first.")
    close = _daily_close(RAW)
    r = np.log(close / close.shift(1)).dropna()
    g = r.groupby(r.index.to_period("M"))

    ret = g.sum()
    def _dsemi(x):
        neg = x[x < 0.0]; return np.log(np.sum(neg**2) + 1e-12)
    dsemi = g.apply(_dsemi)
    def _rskew(x):
        s2 = np.sum(x**2)
        return float(np.sqrt(len(x)) * np.sum(x**3) / (s2**1.5)) if s2 > 1e-18 else 0.0
    rskew = g.apply(_rskew)
    for ser in (ret, dsemi, rskew): ser.index = ser.index.astype(str)

    months = np.load(LOGRV, allow_pickle=True)["months"].astype(str)
    out = {"months": months}
    for name, ser in (("ret", ret), ("dsemi", dsemi), ("rskew", rskew)):
        out[name] = ser.reindex(months).to_numpy(dtype=np.float64)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, **out)
    print(f"[OK] multi-channel exog -> {OUT}")
    for k in ("ret", "dsemi", "rskew"):
        v = out[k]; print(f"     {k:<6} n={len(v)} miss={int(np.isnan(v).sum())} "
                           f"[min/mean/max]={np.nanmin(v):+.3f}/{np.nanmean(v):+.3f}/{np.nanmax(v):+.3f}")

    try:
        from xai_report import write_xai
        write_xai(
            script_file=str(Path(__file__)),
            title="Multi-channel exogenous panel (returns, downside semivariance, realized skew)",
            purpose="Provide several daily-derived monthly drivers HAR-RV cannot use, to push the "
                    "multivariate reservoir's beat of HAR past significance.",
            inputs={"daily closes": str(RAW), "align to": str(LOGRV)},
            method=["ret = sum of daily log-returns per month (leverage driver).",
                    "dsemi = log(sum of squared NEGATIVE daily returns) -- downside 'bad' volatility.",
                    "rskew = sqrt(n)*sum r^3 / (sum r^2)^1.5 -- realized skewness (asymmetry).",
                    "All reindexed to the RV month index (row-aligned to RV/angles)."],
            outputs={str(OUT): "months + ret + dsemi + rskew (each row-aligned to RV)"},
            results_table="  channels: ret, dsemi, rskew  (feed via 08 --exog_keys ret,dsemi[,rskew])",
            interpretation=["Each channel encodes asymmetry/leverage structure HAR-RV (total, "
                            "univariate) cannot represent. Combining channels gives the reservoir "
                            "more signal -> a better, more stable beat of HAR.",
                            "Downside semivariance and negative skew are established predictors of "
                            "higher future volatility (leverage effect)."],
            glossary=["semivariance = variance from one side only; realized skew = third-moment "
                      "asymmetry of intramonth daily returns."],
            caveats=["All channels are known at month-end m (predict RV of m+1); no look-ahead. "
                     "Use 08 --exog_lag 1 to confirm timing robustness."])
    except Exception as e:
        print(f"   [xai skipped: {e}]")


if __name__ == "__main__":
    main()
