"""
data.py -- Data loading, calendar alignment, return construction and the holdout guard.

Conventions (all documented in report/DATA_AUDIT.md and config/prereg.yaml):
  * Calendar   : trading days = (factor-file dates) INTERSECT (stock-file dates that are not stale
                 holiday fills).  Stock rows absent from the factor file are exchange holidays with
                 forward-filled prices and are dropped BEFORE returns are computed.
  * Returns    : simple returns between consecutive retained trading dates (no log returns).
  * RF         : the file gives percent per *calendar day accrued since the previous factor date*
                 (Mondays ~3x).  The accrual over the return interval (prev_kept, d] is the SUM of
                 RF/100 over all factor-file dates falling in that interval.  This keeps the
                 risk-free accrual consistent with the stock return horizon even when a special
                 weekend session (present in the factor file, absent in the stock file) is skipped.
  * MF         : percent, excess return of a market proxy; compounded across skipped sessions.
  * Holdout    : any panel request that reaches beyond DEV_END is truncated unless the one-shot
                 lock file `.holdout_unlocked` exists (created only by scripts/run_holdout.py).
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
PROC = os.path.join(ROOT, "data", "processed")
DEV_END = pd.Timestamp("2018-12-31")
HOLDOUT_LOCK = os.path.join(ROOT, ".holdout_unlocked")


# ------------------------------------------------------------------ raw loaders
def load_raw_stocks() -> pd.DataFrame:
    df = pd.read_csv(os.path.join(RAW, "stocks_prices_from_pdf.csv"), index_col=0, parse_dates=True)
    return df.sort_index()


def load_factor_reconciled() -> pd.DataFrame:
    """Reconciled OCR factor file (see data audit for the reconciliation log)."""
    return pd.read_csv(os.path.join(PROC, "factor_reconciled.csv"), index_col=0, parse_dates=True)


# ------------------------------------------------------------------ calendar
def common_calendar(stocks: pd.DataFrame, factor: pd.DataFrame) -> pd.DatetimeIndex:
    return stocks.index.intersection(factor.index)


def accrue_to_calendar(factor: pd.DataFrame, kept: pd.DatetimeIndex):
    """Aggregate RF (sum, decimal) and MF (compounded, decimal) over (prev_kept, d] for each kept d.
    The first kept date has no preceding interval and gets NaN."""
    f = factor.reindex(factor.index.union(kept)).loc[factor.index]       # factor dates only
    rf = f["RF"] / 100.0
    mf = f["MF"] / 100.0
    # bucket each factor date to the first kept date >= it
    pos = kept.searchsorted(f.index, side="left")
    ok = pos < len(kept)
    bucket = pd.Series(kept[pos[ok]], index=f.index[ok])
    rf_p = rf[ok].groupby(bucket).sum()
    mf_p = (1 + mf[ok]).groupby(bucket).prod() - 1
    out = pd.DataFrame({"rf": rf_p, "mf": mf_p}).reindex(kept)
    out.iloc[0] = np.nan
    return out


# ------------------------------------------------------------------ panel
def build_panel(allow_holdout: bool = False, for_audit: bool = False) -> dict:
    """Return dict(prices, ret, excess, mkt, mkt_excess, rf, mf, calendar).

    ret      : stock simple returns on kept dates (NaN before first listing)
    mkt      : NIFTY simple return;  mkt_excess = mkt - rf
    excess   : stock excess returns = ret - rf
    """
    stocks = load_raw_stocks()
    factor = load_factor_reconciled()
    cal = common_calendar(stocks, factor)
    px = stocks.loc[cal]
    acc = accrue_to_calendar(factor, cal)
    stk = px.drop(columns="NIFTY")
    ret = stk.pct_change(fill_method=None)
    mkt = px["NIFTY"].pct_change()
    rf = acc["rf"]
    panel = dict(prices=stk, nifty=px["NIFTY"], ret=ret, mkt=mkt, rf=rf, mf=acc["mf"],
                 excess=ret.sub(rf, axis=0), mkt_excess=mkt - rf, calendar=cal)
    if not (allow_holdout or for_audit):
        if allow_holdout is False and not os.path.exists(HOLDOUT_LOCK):
            panel = {k: (v[v.index <= DEV_END] if hasattr(v, "index") else v[v <= DEV_END])
                     for k, v in panel.items()}
    return panel


def month_end_dates(cal: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last common trading date of each calendar month."""
    s = pd.Series(cal, index=cal)
    return pd.DatetimeIndex(s.groupby([cal.year, cal.month]).max().values)
