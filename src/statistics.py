"""
statistics.py -- Inference tools used by the pre-registered design.
"""
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

EULER = 0.5772156649015329


# ------------------------------------------------------------------ basic performance metrics
def sharpe(r, ppy=12):
    r = np.asarray(r, float); r = r[~np.isnan(r)]
    return float(r.mean() / r.std(ddof=1) * np.sqrt(ppy)) if len(r) > 2 and r.std(ddof=1) > 0 else np.nan


def max_drawdown(daily_ret: pd.Series) -> float:
    eq = (1 + daily_ret.fillna(0)).cumprod()
    return float((eq / eq.cummax() - 1).min())


def drawdown_series(daily_ret: pd.Series) -> pd.Series:
    eq = (1 + daily_ret.fillna(0)).cumprod()
    return eq / eq.cummax() - 1


def perf_summary(period_ret: pd.Series, daily_ret: pd.Series = None, ppy=12) -> dict:
    r = period_ret.dropna()
    n = len(r)
    mu, sd = r.mean(), r.std(ddof=1)
    down = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
    cagr = float((1 + r).prod() ** (ppy / n) - 1)
    mdd = max_drawdown(daily_ret) if daily_ret is not None else max_drawdown(r)
    return dict(n=n, ann_mean=mu * ppy, cagr=cagr, ann_vol=sd * np.sqrt(ppy), sharpe=mu / sd * np.sqrt(ppy),
                sortino=mu / down * np.sqrt(ppy) if down > 0 else np.nan, max_dd=mdd,
                calmar=cagr / abs(mdd) if mdd < 0 else np.nan, hit_rate=float((r > 0).mean()),
                skew=float(stats.skew(r)), kurt=float(stats.kurtosis(r, fisher=False)))


# ------------------------------------------------------------------ HAC tests
def nw_test(r, lag=3):
    """Newey-West t-test of mean = 0. Returns dict(mean, t, p_two, p_one_pos)."""
    r = np.asarray(r, float); r = r[~np.isnan(r)]
    res = sm.OLS(r, np.ones(len(r))).fit(cov_type="HAC", cov_kwds={"maxlags": lag})
    t = float(res.tvalues[0])
    df = len(r) - 1
    return dict(mean=float(res.params[0]), t=t, p_two=float(2 * stats.t.sf(abs(t), df)),
                p_one_pos=float(stats.t.sf(t, df)), n=len(r))


def nw_regression(y, X: pd.DataFrame, lag=3):
    Xc = sm.add_constant(X)
    return sm.OLS(np.asarray(y, float), Xc).fit(cov_type="HAC", cov_kwds={"maxlags": lag})


# ------------------------------------------------------------------ multiple testing
def holm(p):
    p = np.asarray(p, float); m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def benjamini_hochberg(p):
    p = np.asarray(p, float); m = len(p)
    order = np.argsort(p)[::-1]
    adj = np.empty(m); prev = 1.0
    for rank, i in zip(range(m, 0, -1), order):
        prev = min(prev, p[i] * m / rank)
        adj[i] = prev
    return adj


# ------------------------------------------------------------------ bootstrap
def stationary_indices(n, mean_block, B, rng):
    p = 1.0 / mean_block
    new = rng.random((B, n)) < p
    starts = rng.integers(0, n, (B, n))
    idx = np.empty((B, n), dtype=np.int64)
    idx[:, 0] = starts[:, 0]
    for t in range(1, n):
        idx[:, t] = np.where(new[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def reality_check(D: np.ndarray, B=10000, mean_block=6, rng=None):
    """White (2000) Reality Check. D: T x K performance (returns vs benchmark = 0).
    Returns V (observed max sqrt(n)*mean), p-value, and per-model bootstrap-null maximum quantiles."""
    rng = rng or np.random.default_rng(0)
    T, K = D.shape
    mean = D.mean(0)
    V = np.sqrt(T) * mean.max()
    idx = stationary_indices(T, mean_block, B, rng)
    Vb = np.empty(B)
    for b0 in range(0, B, 1000):
        ib = idx[b0: b0 + 1000]
        mb = D[ib].mean(1)                              # (b, K)
        Vb[b0: b0 + 1000] = (np.sqrt(T) * (mb - mean)).max(1)
    return dict(V=float(V), p=float((Vb >= V).mean()), best=int(mean.argmax()))


def sharpe_ci(r, B=10000, mean_block=6, level=0.95, rng=None, ppy=12):
    rng = rng or np.random.default_rng(0)
    r = np.asarray(r, float)
    idx = stationary_indices(len(r), mean_block, B, rng)
    rb = r[idx]
    s = rb.mean(1) / rb.std(1, ddof=1) * np.sqrt(ppy)
    a = (1 - level) / 2
    return float(np.quantile(s, a)), float(np.quantile(s, 1 - a))


def paired_boot_diff(a, b, stat="mean", B=10000, mean_block=6, rng=None, ppy=12):
    """One-sided p-value for H0: stat(a) - stat(b) <= 0, plus two-sided CI, by paired stationary bootstrap
    (bootstrap distribution recentred at the observed difference minus zero => p = P(d* - d >= d))."""
    rng = rng or np.random.default_rng(0)
    a = np.asarray(a, float); b = np.asarray(b, float)
    n = len(a)
    idx = stationary_indices(n, mean_block, B, rng)

    def f(x):
        if stat == "mean":
            return x.mean(1)
        return x.mean(1) / x.std(1, ddof=1) * np.sqrt(ppy)
    obs = (f(a[None, :]) - f(b[None, :]))[0]
    boot = f(a[idx]) - f(b[idx])
    p = float((boot - obs >= obs).mean())              # centred bootstrap
    return dict(diff=float(obs), p_one=p, ci=(float(np.quantile(boot, .025)), float(np.quantile(boot, .975))))


# ------------------------------------------------------------------ Deflated Sharpe Ratio
def dsr_probabilities(R: pd.DataFrame, K_eff: float, K: int):
    """Bailey & Lopez de Prado (2014). R: T x K period returns (same sample). Per-period (non-annualised)
    Sharpe ratios. Returns DataFrame with DSR probabilities using N=K_eff and N=K trials."""
    T = len(R)
    sr = R.mean() / R.std(ddof=1)
    v = sr.var(ddof=1)
    out = {}
    for name, N in (("dsr_Keff", K_eff), ("dsr_K", K)):
        sr0 = np.sqrt(v) * ((1 - EULER) * stats.norm.ppf(1 - 1.0 / N) + EULER * stats.norm.ppf(1 - 1.0 / (N * np.e)))
        vals = {}
        for c in R.columns:
            x = R[c].values
            g3 = stats.skew(x); g4 = stats.kurtosis(x, fisher=False)
            denom = np.sqrt(max(1 - g3 * sr[c] + (g4 - 1) / 4 * sr[c] ** 2, 1e-12))
            vals[c] = stats.norm.cdf((sr[c] - sr0) * np.sqrt(T - 1) / denom)
        out[name] = pd.Series(vals)
        out["sr0_" + name] = sr0
    df = pd.DataFrame({"sr_period": sr, "dsr_Keff": out["dsr_Keff"], "dsr_K": out["dsr_K"]})
    return df, dict(sr0_Keff=float(out["sr0_dsr_Keff"]), sr0_K=float(out["sr0_dsr_K"]))


def effective_trials(R: pd.DataFrame):
    C = R.corr().values
    K = C.shape[0]
    rho = (C.sum() - K) / (K * (K - 1))
    return float(rho), float(rho + (1 - rho) * K)


# ------------------------------------------------------------------ cross-sectional diagnostics
def rank_ic(score: pd.DataFrame, fwd: pd.DataFrame) -> pd.Series:
    """Spearman correlation per row between score and forward return (eligible names)."""
    out = {}
    for t in score.index:
        s = score.loc[t]; f = fwd.loc[t]
        m = s.notna() & f.notna()
        out[t] = stats.spearmanr(s[m], f[m])[0] if m.sum() >= 10 else np.nan
    return pd.Series(out)


def fama_macbeth(z: pd.DataFrame, fwd: pd.DataFrame, lag=3):
    lam = {}
    for t in z.index:
        s = z.loc[t]; f = fwd.loc[t]
        m = s.notna() & f.notna()
        if m.sum() >= 10:
            x = s[m].values; y = f[m].values
            lam[t] = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    lam = pd.Series(lam)
    return lam, nw_test(lam.values, lag)


def kupiec_pof(exceed: np.ndarray, p: float):
    n = len(exceed); x = int(exceed.sum())
    if x == 0 or x == n:
        ll = n * np.log(1 - p) if x == 0 else n * np.log(p)
        llu = 0.0
    else:
        ll = (n - x) * np.log(1 - p) + x * np.log(p)
        llu = (n - x) * np.log(1 - x / n) + x * np.log(x / n)
    lr = -2 * (ll - llu)
    return dict(exceedances=x, n=n, expected=p * n, LR=float(lr), p=float(stats.chi2.sf(lr, 1)))


def christoffersen_ind(exceed: np.ndarray):
    e = exceed.astype(int)
    n00 = ((e[:-1] == 0) & (e[1:] == 0)).sum(); n01 = ((e[:-1] == 0) & (e[1:] == 1)).sum()
    n10 = ((e[:-1] == 1) & (e[1:] == 0)).sum(); n11 = ((e[:-1] == 1) & (e[1:] == 1)).sum()
    if (n01 + n11) == 0 or n01 + n00 == 0:
        return dict(LR=np.nan, p=np.nan)
    pi01 = n01 / (n00 + n01); pi11 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)

    def ll(p, a, b):
        return (a * np.log(max(1 - p, 1e-12)) + b * np.log(max(p, 1e-12)))
    lnull = ll(pi, n00 + n10, n01 + n11)
    lalt = ll(pi01, n00, n01) + ll(pi11, n10, n11)
    lr = -2 * (lnull - lalt)
    return dict(LR=float(lr), p=float(stats.chi2.sf(lr, 1)))
