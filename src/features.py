"""
features.py -- Pre-registered signals (S01-S10) and ML extra features.

All rolling windows are in common-calendar trading days and use data up to and including date t only.
A stock is eligible at t only if it has a full trailing 252-day return window (so every window-252
quantity is non-NaN); NaN therefore doubles as "ineligible".
"""
import numpy as np
import pandas as pd

W = 252
SIGNAL_IDS = ["S01_MOM_12_1", "S02_MOM_6_1", "S03_MOM_3_1", "S04_REV_1M", "S05_LOWVOL",
              "S06_DOWNVOL", "S07_LOWBETA", "S08_LOWIVOL", "S09_HIGH52", "S10_MAX21"]
EXTRA_IDS = ["SKEW_252", "MDD_252", "VOLRATIO_63_252"]


def rolling_beta_ivol(ex: pd.DataFrame, mx: pd.Series, window: int = W):
    """OLS (with intercept) of stock excess return on market excess return, rolling.
    beta = cov/var ; resid variance = var_i - beta^2 var_m (exact for OLS with intercept)."""
    cov = ex.rolling(window).cov(mx)
    vm = mx.rolling(window).var()
    beta = cov.div(vm, axis=0)
    vi = ex.rolling(window).var()
    resid_var = (vi - beta.pow(2).mul(vm, axis=0)).clip(lower=0)
    return beta, np.sqrt(resid_var)


def compute_signals(prices: pd.DataFrame, ret: pd.DataFrame, excess: pd.DataFrame,
                    mkt_excess: pd.Series) -> dict:
    """Return dict id -> DataFrame (all dates x stocks), higher = more attractive."""
    # eligibility mask: full 252-day valid-return window
    valid = ret.notna().astype(float).rolling(W).sum().eq(W)
    P = prices
    out = {}
    out["S01_MOM_12_1"] = P.shift(21) / P.shift(252) - 1
    out["S02_MOM_6_1"] = P.shift(21) / P.shift(126) - 1
    out["S03_MOM_3_1"] = P.shift(21) / P.shift(63) - 1
    out["S04_REV_1M"] = -(P / P.shift(21) - 1)
    out["S05_LOWVOL"] = -ret.rolling(W).std()
    out["S06_DOWNVOL"] = -np.sqrt(ret.clip(upper=0).pow(2).rolling(W).mean())
    beta, ivol = rolling_beta_ivol(excess, mkt_excess)
    out["S07_LOWBETA"] = -beta
    out["S08_LOWIVOL"] = -ivol
    out["S09_HIGH52"] = P / P.rolling(W).max()
    out["S10_MAX21"] = -ret.rolling(21).max()
    for k in out:
        out[k] = out[k].where(valid)
    out["_valid"] = valid
    out["_beta"] = beta.where(valid)
    return out


def mdd_window(P: pd.DataFrame, t_idx: list, window: int = W) -> pd.DataFrame:
    """Max drawdown of the price path over the trailing `window` prices, evaluated only at t_idx."""
    rows = {}
    arr = P.values
    for t in t_idx:
        seg = arr[t - window + 1: t + 1]
        peak = np.maximum.accumulate(seg, axis=0)
        rows[P.index[t]] = np.nanmin(seg / peak - 1, axis=0)
    return pd.DataFrame(rows, index=P.columns).T


def extra_features(prices, ret, mkt_ret, nifty, signal_dates, valid):
    """SKEW_252, MDD_252, VOLRATIO_63_252 at signal dates; MKT_RET_63, MKT_VOL_63 (time series)."""
    idx = [prices.index.get_loc(d) for d in signal_dates]
    skew = ret.rolling(W).skew().loc[signal_dates]
    mdd = mdd_window(prices, idx)
    vr = (ret.rolling(63).std() / ret.rolling(W).std()).loc[signal_dates]
    msk = valid.loc[signal_dates]
    mkt_ret63 = (nifty / nifty.shift(63) - 1).loc[signal_dates]
    mkt_vol63 = mkt_ret.rolling(63).std().loc[signal_dates]
    return (dict(SKEW_252=skew.where(msk), MDD_252=mdd.where(msk), VOLRATIO_63_252=vr.where(msk)),
            mkt_ret63, mkt_vol63)


def cs_zscore(df: pd.DataFrame, clip: float = 3.0) -> pd.DataFrame:
    """Row-wise (cross-sectional) z-score, clipped at +/-clip."""
    mu = df.mean(axis=1)
    sd = df.std(axis=1, ddof=1)
    return df.sub(mu, axis=0).div(sd, axis=0).clip(-clip, clip)


def cs_rank_pct(df: pd.DataFrame) -> pd.DataFrame:
    """Row-wise percentile rank (rank-0.5)/N."""
    r = df.rank(axis=1, method="average")
    n = df.notna().sum(axis=1)
    return (r - 0.5).div(n, axis=0)
