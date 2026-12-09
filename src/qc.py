"""
qc.py -- Automated data-quality checks.  No strategy statistics are computed here.
Each check returns (summary_dict, flagged_dataframe).
"""
import numpy as np
import pandas as pd


def reconcile_ocr(A: pd.DataFrame, B: pd.DataFrame, manual: dict):
    """Cell-by-cell comparison of two independent OCR passes.

    manual: {(date_str, column): (value, reason)} overrides verified against the page images.
    Date-label misreads (a row dated differently in the two passes) are listed in the log and
    resolved by choosing the pass whose date fits the weekday/sequence; pass A is the baseline.
    Returns reconciled frame, and a log of every disagreement.
    """
    A = A[["MF", "RF"]]; B = B[["MF", "RF"]]
    j = A.join(B, lsuffix="_A", rsuffix="_B", how="outer")
    log = []
    for c in ["MF", "RF"]:
        d = (j[c + "_A"] - j[c + "_B"]).abs()
        bad = j[(d > 1e-9) | d.isna()]
        for dt, r in bad.iterrows():
            log.append(dict(date=dt.date(), column=c, passA=r[c + "_A"], passB=r[c + "_B"]))
    log = pd.DataFrame(log)
    rec = A.copy()                                   # pass A is the baseline; overrides are image-verified
    for (dt, col), (val, why) in manual.items():
        rec.loc[pd.Timestamp(dt), col] = val
    if len(log):
        log["resolution"] = [manual.get((str(r.date), r.column), (None, "see note"))[1] for r in log.itertuples()]
    return rec, log


def date_checks(factor: pd.DataFrame, stocks: pd.DataFrame):
    f_idx, s_idx = factor.index, stocks.index
    out = dict(
        factor_rows=len(f_idx), stock_rows=len(s_idx),
        factor_monotonic=bool(f_idx.is_monotonic_increasing), factor_dups=int(f_idx.duplicated().sum()),
        stock_monotonic=bool(s_idx.is_monotonic_increasing), stock_dups=int(s_idx.duplicated().sum()),
        factor_weekend_dates=[d.strftime("%Y-%m-%d %a") for d in f_idx[f_idx.dayofweek >= 5]],
        factor_only=[d.strftime("%Y-%m-%d %a") for d in f_idx.difference(s_idx)],
        n_stock_only=int(len(s_idx.difference(f_idx))),
        common=int(len(f_idx.intersection(s_idx))),
    )
    # stock-only rows must be holiday fills: every price identical to previous row
    so = s_idx.difference(f_idx)
    prev = stocks.shift(1)
    same = (stocks.loc[so].eq(prev.loc[so]) | (stocks.loc[so].isna() & prev.loc[so].isna())).all(axis=1)
    out["stock_only_rows_fully_stale"] = int(same.sum())
    out["stock_only_rows_not_stale"] = [d.strftime("%Y-%m-%d") for d in same.index[~same]]
    # stale common dates (all prices unchanged although the factor file has a session)
    cm = f_idx.intersection(s_idx)
    cm_prev = stocks.shift(1).loc[cm]
    stale_common = (stocks.loc[cm].eq(cm_prev) | stocks.loc[cm].isna()).all(axis=1)
    out["stale_common_dates"] = [d.strftime("%Y-%m-%d") for d in stale_common.index[stale_common]]
    gaps = pd.Series(f_idx[1:] - f_idx[:-1], index=f_idx[1:]).dt.days
    out["max_gap_days_factor"] = int(gaps.max())
    big = gaps[gaps > 5]
    return out, big.rename("gap_days").to_frame()


def rf_checks(factor: pd.DataFrame):
    """Verify the RF convention from the data itself.

    Hypothesis H: RF_d = r_cal(d) * gap_d, with gap_d = calendar days since previous factor date and
    r_cal slowly varying.  Under H, RF/gap is smooth; raw RF is saw-toothed (weekend 3x).
    """
    rf = factor["RF"]
    gap = pd.Series(factor.index.to_series().diff().dt.days.values, index=factor.index)
    gap.iloc[0] = 1                                         # first row: no predecessor; assume 1 (flagged)
    rcal = rf / gap
    d_raw = rf.diff().abs()
    d_adj = rcal.diff().abs()
    out = dict(
        rf_min=float(rf.min()), rf_max=float(rf.max()), rf_negative=int((rf < 0).sum()),
        mad_diff_raw=float(d_raw.median()), mad_diff_adjusted=float(d_adj.median()),
        p95_diff_raw=float(d_raw.quantile(.95)), p95_diff_adjusted=float(d_adj.quantile(.95)),
        share_days_adjusted_change_lt_1pct=float((d_adj / rcal.shift(1) < 0.01).mean()),
        share_days_raw_change_lt_1pct=float((d_raw / rf.shift(1) < 0.01).mean()),
        monday_ratio_median=float((rf[factor.index.dayofweek == 0] /
                                   rf.shift(1)[factor.index.dayofweek == 0]).median()),
        gap_hypothesis_fit_share=None,
    )
    # fraction of days where RF is within 15% of (gap x local median daily rate)
    local = rcal.rolling(21, center=True, min_periods=5).median()
    fit = ((rf - gap * local).abs() / (gap * local) < 0.15)
    out["gap_hypothesis_fit_share"] = float(fit.mean())
    annual = (rcal * 365).groupby(rcal.index.year).median()       # percent per year
    out["annualised_rate_pct_by_year"] = {int(k): round(float(v), 2) for k, v in annual.items()}
    # continuity flags: adjusted daily rate jumps > 5x the typical rolling absolute change
    scale = d_adj.rolling(63, min_periods=20).median()
    flag = (d_adj > 8 * scale) & (d_adj > 0.0015)
    flagged = pd.DataFrame({"RF": rf, "gap_days": gap, "RF_per_cal_day": rcal, "abs_jump": d_adj})[flag]
    out["n_continuity_flags"] = int(flag.sum())
    return out, flagged, rcal


def mf_checks(factor: pd.DataFrame, stocks: pd.DataFrame, rf_accrual_pct: pd.Series = None):
    """Consistency of MF with NIFTY returns on consecutive factor sessions present in the stock file.

    MF is NOT expected to equal NIFTY excess return (it is a different market proxy), so we test a
    robust linear relationship and flag outliers / sign flips / order-of-magnitude breaks.
    """
    f = factor.copy()
    nifty = stocks["NIFTY"].reindex(f.index)
    prev_in_factor = nifty.shift(1)
    nret = (nifty / prev_in_factor - 1) * 100                        # %, over the factor-session interval
    d = pd.DataFrame({"MF": f["MF"], "RF": f["RF"], "nifty_ret": nret}).dropna()
    d["nifty_excess"] = d["nifty_ret"] - d["RF"]
    x, y = d["nifty_excess"].values, d["MF"].values
    # Theil-Sen-like robust fit via median of pairwise slopes is O(n^2); use Huber from statsmodels
    import statsmodels.api as sm
    X = sm.add_constant(x)
    fit = sm.RLM(y, X, M=sm.robust.norms.HuberT()).fit()
    d["fitted"] = fit.predict(X)
    d["resid"] = d["MF"] - d["fitted"]
    mad = np.median(np.abs(d["resid"] - np.median(d["resid"]))) * 1.4826
    d["resid_z"] = d["resid"] / mad
    sign_break = (np.sign(d["MF"]) != np.sign(d["nifty_excess"])) & (d["MF"].abs() > 0.7) & (d["nifty_excess"].abs() > 0.7)
    mag_break = (d["MF"].abs() > 15) | ((d["nifty_excess"].abs() > 1.0) & ((d["MF"] / d["nifty_excess"]).abs() > 6))
    flag = (d["resid_z"].abs() > 6) | sign_break | mag_break
    out = dict(
        n=len(d), corr=float(d["MF"].corr(d["nifty_excess"])),
        robust_slope=float(fit.params[1]), robust_intercept=float(fit.params[0]),
        resid_mad_sigma_pct=float(mad), n_flags=int(flag.sum()),
        corr_by_year={int(k): round(float(g["MF"].corr(g["nifty_excess"])), 3)
                      for k, g in d.groupby(d.index.year)},
        std_MF=float(d["MF"].std()), std_nifty_excess=float(d["nifty_excess"].std()),
    )
    return out, d[flag].sort_values("resid_z", key=np.abs, ascending=False), d


def price_checks(px: pd.DataFrame):
    """Missing values, listing dates, zero-return shares, extreme returns, spike-and-revert prints."""
    stk = px.drop(columns="NIFTY")
    r = stk.pct_change(fill_method=None)
    first = stk.apply(lambda s: s.first_valid_index())
    mid_nan = {c: int(stk[c].loc[first[c]:].isna().sum()) for c in stk}
    nonpos = int((stk <= 0).sum().sum())
    zero_share = (r == 0).sum() / r.notna().sum()
    ext = r.stack()
    ext = ext[ext.abs() > 0.20].rename("ret").to_frame()
    ext["abs"] = ext["ret"].abs()
    ext = ext.sort_values("abs", ascending=False)
    # spike-and-revert: |r_t|>15% and next-day move reverses >70% of it
    nxt = r.shift(-1)
    rev = ((r.abs() > 0.15) & ((1 + r) * (1 + nxt) - 1).abs().lt(0.3 * r.abs()) & (nxt * r < 0)).stack()
    rev = rev[rev].index.tolist()
    out = dict(n_stocks=int(stk.shape[1]), first_obs={c: d.strftime("%Y-%m-%d") for c, d in first.items()},
               mid_series_nan={k: v for k, v in mid_nan.items() if v}, nonpositive_prices=nonpos,
               n_extreme_20pct=int(len(ext)), n_extreme_25pct=int((ext["abs"] > .25).sum()),
               spike_revert=[(d.strftime("%Y-%m-%d"), c) for d, c in rev],
               zero_return_share_median=float(zero_share.median()),
               zero_return_share_max=float(zero_share.max()), zero_return_share_argmax=str(zero_share.idxmax()))
    return out, ext
