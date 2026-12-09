"""
risk.py -- Risk model (VaR/ES with backtests, rolling beta/vol, risk contributions, correlation regime),
performance attribution and the volatility-target variant.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.covariance import LedoitWolf
from . import statistics as ST
from . import backtest as bt


def _var_forecasts(r: pd.Series, level: float, window=252, lam=0.94):
    """One-day-ahead VaR (positive loss number) forecasts by three methods; index = forecast target date."""
    x = r.values; n = len(x)
    out = {m: np.full(n, np.nan) for m in ("historical", "student_t", "ewma_fhs")}
    ew_var = np.empty(n); ew_var[0] = x[:20].var() if n > 20 else x.var()
    for t in range(1, n):
        ew_var[t] = lam * ew_var[t - 1] + (1 - lam) * x[t - 1] ** 2
    nu_last = None
    for t in range(window, n):
        w = x[t - window: t]
        out["historical"][t] = -np.quantile(w, 1 - level)
        if (t - window) % 21 == 0 or nu_last is None:
            nu_last = stats.t.fit(w)
        df, loc, sc = nu_last
        out["student_t"][t] = -stats.t.ppf(1 - level, df, loc, sc)
        sig = np.sqrt(ew_var[t - window: t])
        z = w / np.maximum(sig, 1e-8)
        out["ewma_fhs"][t] = -np.sqrt(ew_var[t]) * np.quantile(z, 1 - level)
    return {k: pd.Series(v, index=r.index) for k, v in out.items()}


def var_es_backtest(r: pd.Series):
    res = {}
    for level in (0.95, 0.99):
        f = _var_forecasts(r, level)
        for m, v in f.items():
            ok = v.notna()
            ex = (r[ok] < -v[ok]).values
            es_hist = float(-r[ok][ex].mean()) if ex.any() else np.nan
            kp = ST.kupiec_pof(ex, 1 - level); ch = ST.christoffersen_ind(ex)
            res[f"{m}_{int(level*100)}"] = dict(mean_var=float(v[ok].mean()), exceedances=int(ex.sum()), n=int(ok.sum()),
                                                  expected=float((1 - level) * ok.sum()), kupiec_p=kp["p"], christoffersen_p=ch["p"],
                                                  realised_ES_on_exceedance_days=es_hist)
    # unconditional historical ES over the sample
    for level in (0.95, 0.99):
        q = np.quantile(r.values, 1 - level)
        res[f"sample_VaR_{int(level*100)}"] = float(-q)
        res[f"sample_ES_{int(level*100)}"] = float(-r[r <= q].mean())
    return res


def risk_report(nd: dict, st: dict, daily, per, ex):
    mk = st["mk"]
    cal = mk.cal
    idx = nd["LO"].index
    pos = cal.get_indexer(idx)
    mkt_ex = pd.Series(mk.mkt[pos] - mk.rf[pos], index=idx)
    mf = st["panel"]["mf"].reindex(idx)
    rolling = pd.DataFrame(index=idx)
    for form, r in nd.items():
        cov = r.rolling(252).cov(mkt_ex); var = mkt_ex.rolling(252).var()
        rolling[f"{form}_beta_nifty_252"] = cov / var
        rolling[f"{form}_vol_63_ann"] = r.rolling(63).std() * np.sqrt(252)
        rolling[f"{form}_sharpe_252"] = r.rolling(252).mean() / r.rolling(252).std() * np.sqrt(252)
        e = r.ewm(alpha=0.06, adjust=False).std() * np.sqrt(252)
        rolling[f"{form}_ewma_vol_ann"] = e
        rolling[f"{form}_beta_MF_252"] = r.rolling(252).cov(mf) / mf.rolling(252).var()
    summ = {f: var_es_backtest(nd[f]) for f in nd}
    # ex-ante risk contributions at each rebalance
    exc = st["panel"]["excess"][st["cols"]].values
    rows = []
    for a in ex["events"]:
        p = a["p"]; w = a["wt"]
        sel = np.where(w > 0)[0]
        X = exc[p - 251: p + 1][:, sel]
        S = LedoitWolf().fit(X).covariance_
        ws = w[sel]; pv = float(ws @ S @ ws)
        rc = ws * (S @ ws) / pv
        row = pd.Series(0.0, index=st["cols"]); row.iloc[sel] = rc
        row["port_vol_ann"] = np.sqrt(pv * 252); row["hhi"] = float((ws ** 2).sum()); row["eff_n"] = 1 / row["hhi"]
        row.name = a["t"]; rows.append(row)
    rc_df = pd.DataFrame(rows)
    # correlation regime across eligible universe at each signal date in dev
    cr = {}
    for t in st["sigs"][st["sigs"] >= pd.Timestamp("2011-12-30")]:
        p = mk.pos(t); elig = st["valid"].loc[t].values
        X = exc[p - 251: p + 1][:, elig]
        C63 = np.corrcoef(X[-63:], rowvar=False); n = C63.shape[0]
        ev = np.linalg.eigvalsh(np.corrcoef(X, rowvar=False))
        cr[t] = dict(mean_pairwise_corr_63d=(C63.sum() - n) / (n * (n - 1)), first_eig_share_252d=ev[-1] / ev.sum())
    return dict(summary=summ, rolling=rolling, risk_contrib=rc_df, corr_regime=pd.DataFrame(cr).T)


def _reg(y, X, lag=3):
    r = ST.nw_regression(y, X, lag)
    names = ["alpha"] + list(X.columns)
    pv, tv = np.asarray(r.params), np.asarray(r.tvalues)
    return dict(n=int(len(y)), alpha_ann=float(pv[0] * 12), alpha_t=float(tv[0]),
                betas={n: float(b) for n, b in zip(names[1:], pv[1:])},
                beta_t={n: float(b) for n, b in zip(names[1:], tv[1:])}, r2=float(r.rsquared))


def attribution(st, aux, per, daily, sel, flagged_file="results/data_audit/mf_consistency_flags.csv"):
    mk = st["mk"]
    sig = per["signal"]
    m0 = int(np.where(st["sigs"] == sig.iloc[0])[0][0])
    sl = slice(m0, m0 + len(sig))
    mkt_p = pd.Series((st["MP"] - st["RFP"])[sl], index=sig.values)
    # MF compounded over each holding period (decimal)
    mfd = st["panel"]["mf"]
    mf_p = {}
    for j, row in per.iterrows():
        seg = mfd[(mfd.index > row["exec"]) & (mfd.index <= row["end"])]
        mf_p[row["signal"]] = (1 + seg).prod() - 1
    mf_p = pd.Series(mf_p)
    out = {}
    for form in ("LO", "HEDGED"):
        y = bt.period_returns(daily, form, 10, per)
        y.index = sig.values
        LS = aux["LS"].reindex(sig.values)[["S01_MOM_12_1", "S05_LOWVOL", "S04_REV_1M"]]
        out[f"{form}_vs_NIFTY"] = _reg(y.values, pd.DataFrame({"NIFTY_excess": mkt_p.values}))
        out[f"{form}_vs_NIFTY_plus_factors"] = _reg(y.values, pd.DataFrame({"NIFTY_excess": mkt_p.values, **{c: LS[c].values for c in LS}}))
        out[f"{form}_vs_MF"] = _reg(y.values, pd.DataFrame({"MF": mf_p.values}))
        try:
            fl = pd.to_datetime(pd.read_csv(flagged_file).iloc[:, 0])
            bad = np.array([((fl > r["exec"]) & (fl <= r["end"])).any() for _, r in per.iterrows()])
            out[f"{form}_vs_MF_excl_flagged"] = _reg(y.values[~bad], pd.DataFrame({"MF": mf_p.values[~bad]}))
            out["n_periods_dropped_for_MF_flags"] = int(bad.sum())
        except Exception as e:                                   # pragma: no cover
            out[f"{form}_vs_MF_excl_flagged"] = str(e)
    return out


def vol_target(daily, per, cfg, cost_bps):
    """Variant (approximate cost treatment): scale hedged excess return by s=min(1, target/EWMA vol at signal date)."""
    lam, tgt, c = cfg["ewma_lambda"], cfg["annual_target"], cost_bps * 1e-4
    h = daily["HEDGED_g"].copy()
    v = np.empty(len(h)); v[0] = np.nan
    x = h.values
    ev = np.nan
    for i in range(len(x)):
        ev = x[i] ** 2 if np.isnan(ev) else lam * ev + (1 - lam) * x[i] ** 2
        v[i] = ev if i >= 20 else np.nan
    vol = pd.Series(np.sqrt(v * 252), index=h.index)
    rets, scal, prev = [], [], 1.0
    for j, row in per.iterrows():
        avail = vol[vol.index <= row["signal"]].dropna()
        s = float(min(1.0, tgt / avail.iloc[-1])) if len(avail) else 1.0
        d = daily[daily["period"] == j]
        g = (1 + s * d["HEDGED_g"]).prod() - 1
        turn = (d["tS"] + d["tH"]).sum()
        rets.append(g - c * s * turn - c * abs(s - prev) * (1 + row["beta"]))
        scal.append(s); prev = s
    r = pd.Series(rets)
    return dict(sharpe10=ST.sharpe(r), ann10=float(r.mean() * 12), ann_vol=float(r.std() * np.sqrt(12)),
                mean_scalar=float(np.mean(scal)), note="approximate cost treatment for scaling changes")
