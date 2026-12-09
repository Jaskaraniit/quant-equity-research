"""
portfolio.py -- Long-only optimisers (cvxpy) for the pre-registered optimisation family.
All use daily simple excess returns, Ledoit-Wolf covariance, fully invested, long-only.
"""
import numpy as np
import pandas as pd
import cvxpy as cp
from sklearn.covariance import LedoitWolf

SOLVER = cp.CLARABEL


def lw_cov(X: np.ndarray):
    return LedoitWolf().fit(X).covariance_


def _solve(prob):
    prob.solve(solver=SOLVER)
    return prob.status


def min_variance(S, cap=0.10, w_prev=None, l1_cap=None):
    n = S.shape[0]
    w = cp.Variable(n)
    cons = [cp.sum(w) == 1, w >= 0, w <= cap]
    if w_prev is not None and l1_cap is not None:
        cons.append(cp.norm1(w - w_prev) <= l1_cap)
    prob = cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(S))), cons)
    st = _solve(prob)
    return (np.clip(w.value, 0, None) if w.value is not None else None), st


def max_sharpe(mu, S, cap=0.10):
    """Charnes-Cooper: min y'Sy s.t. mu'y = 1, sum y = kappa, 0 <= y <= cap*kappa."""
    n = len(mu)
    if mu.max() <= 0:
        return None, "no_positive_mean"
    y = cp.Variable(n); k = cp.Variable(nonneg=True)
    cons = [mu @ y == 1, cp.sum(y) == k, y >= 0, y <= cap * k]
    prob = cp.Problem(cp.Minimize(cp.quad_form(y, cp.psd_wrap(S))), cons)
    st = _solve(prob)
    if y.value is None or k.value is None or k.value <= 1e-12:
        return None, st
    w = np.clip(y.value / k.value, 0, None)
    return w / w.sum(), st


def risk_parity(S):
    """Equal risk contribution: min 0.5 w'Sw - (1/n) sum log w, then normalise."""
    n = S.shape[0]
    w = cp.Variable(n)
    prob = cp.Problem(cp.Minimize(0.5 * cp.quad_form(w, cp.psd_wrap(S)) - cp.sum(cp.log(w)) / n), [w >= 1e-9])
    st = _solve(prob)
    x = np.clip(w.value, 1e-12, None)
    return x / x.sum(), st


def cap_and_redistribute(w, cap, iters=50):
    w = w.copy()
    for _ in range(iters):
        over = w > cap
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        under = ~over & (w > 0)
        if not under.any():
            break
        w[under] += excess * w[under] / w[under].sum()
    return w / w.sum()


def optimiser_weights(st, dates, cfg, strategies=None):
    """Reproduces scripts/06_dev_optimisation.py weight logic for a list of signal dates. Returns {strategy: DataFrame}."""
    from . import backtest as bt  # noqa
    mk = st["mk"]; cols = st["cols"]; N = len(cols)
    ex = st["panel"]["excess"][cols].values
    valid = st["valid"]
    est = cfg["estimation"]; cap = cfg["max_weight"]
    all_s = ["EW", "MV", "MV_TC", "MS_RAW", "MS_SHRUNK", "RP"]       # MV_TC needs its own drift path regardless of the request
    strategies = strategies or cfg["strategies"]
    W = {s: {} for s in all_s}
    drift_prev = {s: np.zeros(N) for s in all_s}
    for j, t in enumerate(dates):
        p = mk.pos(t)
        L = min(est["window_days"], p)
        Xw = ex[p - L + 1: p + 1]
        use = np.where(~np.isnan(Xw).any(0))[0]
        elig = np.where(valid.loc[t].values)[0]
        assert L >= est["min_days"]
        X = Xw[:, use]; mu = X.mean(0); S = lw_cov(X)
        wv = {}
        wv["EW"] = np.zeros(N); wv["EW"][elig] = 1.0 / len(elig)
        w, _ = min_variance(S, cap); wv["MV"] = np.zeros(N); wv["MV"][use] = w
        wp = drift_prev["MV_TC"][use]; sp = wp.sum()
        if j == 0:
            wv["MV_TC"] = wv["MV"].copy()
        else:
            w, _ = min_variance(S, cap, w_prev=wp, l1_cap=2 * cfg["MV_TC_one_way_turnover_cap"] + (1 - sp))
            wv["MV_TC"] = np.zeros(N); wv["MV_TC"][use] = w if w is not None else wp / max(sp, 1e-12)
        w, _ = max_sharpe(mu, S, cap)
        wv["MS_RAW"] = np.zeros(N); wv["MS_RAW"][use] = w if w is not None else wv["MV"][use]
        w, _ = max_sharpe(0.5 * mu + 0.5 * mu.mean(), S, cap)
        wv["MS_SHRUNK"] = np.zeros(N); wv["MS_SHRUNK"][use] = w if w is not None else wv["MV"][use]
        w, _ = risk_parity(S); wv["RP"] = np.zeros(N); wv["RP"][use] = w
        for s in all_s:
            W[s][t] = wv[s]
        if j + 1 < len(dates):
            R_ = mk.ret[mk.pos(t) + 2: mk.pos(dates[j + 1]) + 2]
            for s in all_s:
                Gc = np.cumprod(1 + R_, axis=0); V = Gc @ wv[s]
                drift_prev[s] = wv[s] * Gc[-1] / V[-1]
    return {s: pd.DataFrame(W[s], index=cols).T for s in strategies}
