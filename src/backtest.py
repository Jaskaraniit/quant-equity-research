"""
backtest.py -- Event-driven daily backtest engine with pre-registered timing.

Timing (prereg.yaml, timing):  signal at close of t; trade at close of e = t + lag (trading days);
the holding period j earns daily returns on dates (e_j, e_{j+1}] with buy-and-hold weight drift.
The cost of the rebalance at e_{j+1} is booked on date e_{j+1}, i.e. inside period j; the cost of the
very first establishment is booked on day e_0 and attributed to period 0.
Costs: c_bps per side on traded notional = c * sum|w_new - w_drifted| (stock legs) and c*|d beta| (hedge).
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class Market:
    cal: pd.DatetimeIndex
    cols: list
    ret: np.ndarray            # T x N simple returns, NaN -> 0 (used for evaluation)
    ret_signal: pd.DataFrame   # raw returns (NaN kept)
    prices: pd.DataFrame
    mkt: np.ndarray            # NIFTY simple return
    rf: np.ndarray             # rf accrual per return interval (decimal)
    beta: np.ndarray           # T x N rolling 252d beta of stock excess on NIFTY excess (NaN if ineligible)
    nifty: pd.Series

    @staticmethod
    def from_panel(panel: dict, beta_df: pd.DataFrame, ret_eval: pd.DataFrame = None):
        cols = sorted(panel["ret"].columns)
        r = panel["ret"][cols]
        re_ = (ret_eval[cols] if ret_eval is not None else r)
        return Market(cal=panel["ret"].index, cols=cols, ret=np.nan_to_num(re_.values, nan=0.0),
                      ret_signal=r, prices=panel["prices"][cols], mkt=np.nan_to_num(panel["mkt"].values),
                      rf=np.nan_to_num(panel["rf"].values), beta=beta_df[cols].values, nifty=panel["nifty"])

    def pos(self, d):
        return self.cal.get_loc(d)


def make_events(mk: Market, scores: pd.DataFrame, sig_dates, frac: float, lag: int,
                exclude: list = None, clip_beta=(0.0, 1.5), weights: pd.DataFrame = None):
    """Build rebalance events. If `weights` is given (index = signal dates), they are used as target long
    weights directly (optimizers); otherwise top-k / bottom-k equal weights from `scores`."""
    ev = []
    N = len(mk.cols)
    ex_mask = np.zeros(N, bool)
    if exclude:
        ex_mask = np.array([c in set(exclude) for c in mk.cols])
    for t in sig_dates:
        p = mk.pos(t)
        e = p + lag
        if e >= len(mk.cal):
            break
        if weights is not None:
            wt = weights.loc[t].reindex(mk.cols).fillna(0).values
            wb = np.zeros(N); k = int((wt > 0).sum())
        else:
            s = scores.loc[t].reindex(mk.cols).values.astype(float)
            elig = ~np.isnan(s) & ~ex_mask
            n = int(elig.sum()); k = int(np.floor(n * frac))
            if k < 1:
                continue
            top = np.argsort(-np.where(elig, s, -np.inf), kind="stable")[:k]
            bot = np.argsort(np.where(elig, s, np.inf), kind="stable")[:k]
            wt = np.zeros(N); wt[top] = 1.0 / k
            wb = np.zeros(N); wb[bot] = 1.0 / k
        b = mk.beta[p]
        beta_p = float(np.clip(np.nansum(wt * np.where(np.isnan(b), 0, b)), *clip_beta))
        ev.append(dict(t=t, p=p, e=e, wt=wt, wb=wb, beta=beta_p, k=k))
    return ev


def _block(R, w):
    G = np.cumprod(1.0 + R, axis=0)
    V = G @ w
    Vp = np.concatenate([[1.0], V[:-1]])
    return V / Vp - 1.0, w * G[-1] / V[-1], w * (G[-1] - 1.0)


def simulate(mk: Market, ev: list):
    """Run the daily simulation over consecutive events. Returns (daily DataFrame, periods DataFrame, extras)."""
    n_ev = len(ev)
    assert n_ev >= 2
    e0, eL = ev[0]["e"], ev[-1]["e"]
    days = mk.cal[e0: eL + 1]
    nd = len(days)
    g_top = np.zeros(nd); g_bot = np.zeros(nd); hed = np.zeros(nd)
    tS = np.zeros(nd); tB = np.zeros(nd); tH = np.zeros(nd)
    period = np.zeros(nd, int)
    N = len(mk.cols)
    drift_t = np.zeros(N); drift_b = np.zeros(N); prev_beta = 0.0
    contrib = np.zeros((n_ev - 1, N))
    for j, a in enumerate(ev):
        i0 = a["e"] - e0
        tS[i0] = np.abs(a["wt"] - drift_t).sum()
        tB[i0] = np.abs(a["wb"] - drift_b).sum()
        tH[i0] = abs(a["beta"] - prev_beta)
        prev_beta = a["beta"]
        if j == n_ev - 1:
            break
        e2 = ev[j + 1]["e"]
        R = mk.ret[a["e"] + 1: e2 + 1]
        sl = slice(i0 + 1, e2 - e0 + 1)
        rt, drift_t, ct = _block(R, a["wt"])
        g_top[sl] = rt
        if a["wb"].any():
            rb, drift_b, _ = _block(R, a["wb"])
            g_bot[sl] = rb
        else:
            drift_b = np.zeros(N)
        rf = mk.rf[a["e"] + 1: e2 + 1]; m = mk.mkt[a["e"] + 1: e2 + 1]
        hed[sl] = (rt - rf) - a["beta"] * (m - rf)
        period[sl] = j
        contrib[j] = ct
    daily = pd.DataFrame({"LO_g": g_top - np.r_[0, mk.rf[e0 + 1: eL + 1]] * (np.arange(nd) > 0),
                          "HEDGED_g": hed, "LS_g": g_top - g_bot, "tS": tS, "tB": tB, "tH": tH,
                          "period": period}, index=days)
    daily.loc[daily.index[0], ["LO_g", "HEDGED_g", "LS_g"]] = 0.0
    per = pd.DataFrame({"signal": [a["t"] for a in ev[:-1]], "exec": [mk.cal[a["e"]] for a in ev[:-1]],
                        "end": [mk.cal[b["e"]] for b in ev[1:]], "beta": [a["beta"] for a in ev[:-1]],
                        "k": [a["k"] for a in ev[:-1]]})
    return daily, per, dict(contrib=contrib, weights=[a["wt"] for a in ev], events=ev)


FORMS = {"LO": ("LO_g", ("tS",)), "HEDGED": ("HEDGED_g", ("tS", "tH")), "LS": ("LS_g", ("tS", "tB"))}


def net_daily(daily: pd.DataFrame, form: str, cost_bps: float) -> pd.Series:
    col, tcols = FORMS[form]
    return daily[col] - cost_bps * 1e-4 * sum(daily[c] for c in tcols)


def period_returns(daily: pd.DataFrame, form: str, cost_bps: float, per: pd.DataFrame = None) -> pd.Series:
    r = net_daily(daily, form, cost_bps)
    pr = (1 + r).groupby(daily["period"]).prod() - 1
    if per is not None:
        pr.index = per["signal"].values[: len(pr)]
    return pr


def turnover_per_period(daily: pd.DataFrame, form: str, per: pd.DataFrame = None) -> pd.Series:
    _, tcols = FORMS[form]
    t = sum(daily[c] for c in tcols).groupby(daily["period"]).sum()
    if per is not None:
        t.index = per["signal"].values[: len(t)]
    return t


# ----------------------------------------------------------------------------------------------
# Period-level approximator (used for placebo/null distributions; cost drift ignored)
# ----------------------------------------------------------------------------------------------
def build_period_arrays(mk: Market, sig_dates, lag: int = 1):
    """FWD[m,i] stock price return e_m -> e_{m+1}; RFP[m], MP[m]; B[m,i] beta at t_m; E[m] exec positions."""
    P = mk.prices.values
    pos = [mk.pos(t) for t in sig_dates]
    E = [p + lag for p in pos]
    M = len(E)
    FWD = np.full((M - 1, P.shape[1]), np.nan)
    RFP = np.zeros(M - 1); MP = np.zeros(M - 1)
    cs = np.concatenate([[0], np.cumsum(mk.rf)])
    for m in range(M - 1):
        a, b = E[m], E[m + 1]
        FWD[m] = P[b] / P[a] - 1
        RFP[m] = cs[b + 1] - cs[a + 1]
        MP[m] = mk.nifty.values[b] / mk.nifty.values[a] - 1
    B = np.array([mk.beta[p] for p in pos[:-1]])
    return FWD, RFP, MP, B


def approx_hedged(S: np.ndarray, FWD, RFP, MP, B, frac=0.2, cost_bps=10.0, clip=(0.0, 1.5)):
    """S: (M-1) x N score matrix (NaN = ineligible). Returns net hedged period returns (M-1,)."""
    M, N = S.shape
    out = np.full(M, np.nan)
    prev_w = np.zeros(N); prev_b = 0.0
    c = cost_bps * 1e-4
    for m in range(M):
        s = S[m]
        el = ~np.isnan(s) & ~np.isnan(FWD[m])
        n = int(el.sum()); k = int(np.floor(n * frac))
        if k < 1:
            continue
        idx = np.argsort(-np.where(el, s, -np.inf), kind="stable")[:k]      # registered tie-break: column (ticker) order
        w = np.zeros(N); w[idx] = 1.0 / k
        beta = float(np.clip(np.nansum(w * np.nan_to_num(B[m])), *clip))
        rl = float(np.nansum(w * FWD[m]))
        h = (rl - RFP[m]) - beta * (MP[m] - RFP[m])
        out[m] = h - c * (np.abs(w - prev_w).sum() + abs(beta - prev_b))
        prev_w, prev_b = w, beta
    return out


def random_selection_null(FWD, RFP, MP, B, elig, n_draws, n_strat, frac, cost_bps, rng):
    """Vectorised placebo: n_draws x n_strat random-score top-k strategies; returns Sharpe array
    (n_draws x n_strat), annualised sqrt(12). elig: (M x N) boolean eligibility."""
    M, N = elig.shape
    D = n_draws * n_strat
    c = cost_bps * 1e-4
    rets = np.zeros((M, D))
    prev_sel = np.zeros((D, N), bool); prev_b = np.zeros(D)
    for m in range(M):
        el = elig[m] & ~np.isnan(FWD[m])
        n = int(el.sum()); k = int(np.floor(n * frac))
        u = rng.random((D, N))
        u[:, ~el] = -1.0
        idx = np.argpartition(-u, k - 1, axis=1)[:, :k]
        sel = np.zeros((D, N), bool)
        np.put_along_axis(sel, idx, True, axis=1)
        f = np.nan_to_num(FWD[m])
        rl = (sel * f).sum(1) / k
        beta = np.clip((sel * np.nan_to_num(B[m])).sum(1) / k, 0, 1.5)
        h = (rl - RFP[m]) - beta * (MP[m] - RFP[m])
        turn = (np.abs(sel.astype(float) - prev_sel.astype(float)) / k).sum(1)
        rets[m] = h - c * (turn + np.abs(beta - prev_b))
        prev_sel, prev_b = sel, beta
    sr = rets.mean(0) / rets.std(0, ddof=1) * np.sqrt(12)
    return sr.reshape(n_draws, n_strat)
