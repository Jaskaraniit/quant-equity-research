"""
signals.py -- Research state (signal dates, scores, forward-return arrays) and composites C1-C4.

Purge rule (prereg section 4): at signal index m, only periods m' with period-end exec date e_{m'+1} <= t_m
are 'usable' for any trailing statistic or training label.  With monthly dates this means m' <= m-2.
"""
import numpy as np
import pandas as pd
from scipy import stats
from . import features as F
from . import backtest as bt
from .data import build_panel, month_end_dates


def build_state(lag: int = 1):
    panel = build_panel()                                    # development panel only (holdout guard active)
    cols = sorted(panel["ret"].columns)
    for k in ("prices", "ret", "excess"):
        panel[k] = panel[k][cols]
    sg = F.compute_signals(panel["prices"], panel["ret"], panel["excess"], panel["mkt_excess"])
    cal = panel["ret"].index
    me = month_end_dates(cal)
    valid = sg["_valid"]
    sigs = [d for d in me if cal.get_loc(d) + lag < len(cal) and valid.loc[d].sum() >= 20]
    sigs = pd.DatetimeIndex(sigs)
    mk = bt.Market.from_panel(panel, sg["_beta"])
    FWD, RFP, MP, B = bt.build_period_arrays(mk, sigs, lag)
    per_idx = sigs[:-1]
    E = np.array([mk.pos(t) + lag for t in sigs])
    scores = {k: sg[k].loc[sigs, cols] for k in F.SIGNAL_IDS}
    Z = {k: F.cs_zscore(v) for k, v in scores.items()}
    extras, mret63, mvol63 = F.extra_features(panel["prices"], panel["ret"], panel["mkt"], panel["nifty"], sigs, valid)
    Zx = {k: F.cs_zscore(v.reindex(columns=cols)) for k, v in extras.items()}
    fwd = pd.DataFrame(FWD, index=per_idx, columns=cols)
    st = dict(panel=panel, mk=mk, sigs=sigs, E=E, FWD=FWD, RFP=RFP, MP=MP, B=B, fwd=fwd, cols=cols,
              scores=scores, Z=Z, Zx=Zx, mret63=mret63, mvol63=mvol63, lag=lag, beta_df=sg["_beta"],
              valid=valid)
    return st


def usable_periods(st, m: int):
    """Indices of periods usable at signal index m (asserts the purge rule)."""
    use = [mp for mp in range(0, m - 1)]                      # 0..m-2
    t_pos = st["mk"].pos(st["sigs"][m])
    assert all(st["E"][mp + 1] <= t_pos for mp in use), "purge violation"
    if m >= 1:
        assert st["E"][m] > t_pos, "period m-1 must NOT be usable at m (its label ends after t_m)"
    return use


def quintile_ls_and_ic(score: pd.DataFrame, fwd: pd.DataFrame, frac=0.2):
    """Per-period gross equal-weight top-minus-bottom quintile return, and rank IC."""
    ls, ic = {}, {}
    for t in fwd.index:
        s = score.loc[t]; f = fwd.loc[t]
        mm = s.notna() & f.notna()
        n = int(mm.sum())
        if n < 10:
            continue
        k = int(np.floor(n * frac))
        order = s[mm].sort_values(ascending=False, kind="stable")
        top, bot = order.index[:k], order.index[-k:]
        ls[t] = f[top].mean() - f[bot].mean()
        ic[t] = stats.spearmanr(s[mm], f[mm])[0]
    return pd.Series(ls), pd.Series(ic)


def build_composites(st, min_months=18, window=36):
    """C1..C4 score DataFrames (rows = all signal dates). C3/C4 weights use only usable periods."""
    sigs, cols = st["sigs"], st["cols"]
    ids = F.SIGNAL_IDS
    Zs = [st["Z"][k] for k in ids]
    C1 = sum(Zs) / len(Zs)
    ranks = [F.cs_rank_pct(st["scores"][k]) for k in ids]
    C2 = sum(ranks) / len(ranks)
    LS, IC = {}, {}
    for k in ids:
        LS[k], IC[k] = quintile_ls_and_ic(st["scores"][k], st["fwd"])
    LS = pd.DataFrame(LS); IC = pd.DataFrame(IC)
    C3 = pd.DataFrame(np.nan, index=sigs, columns=cols)
    C4 = pd.DataFrame(np.nan, index=sigs, columns=cols)
    W3 = pd.DataFrame(np.nan, index=sigs, columns=ids); W4 = W3.copy()
    for m, t in enumerate(sigs):
        use = usable_periods(st, m)
        use_dates = [sigs[i] for i in use][-window:]
        ls_w = LS.reindex(use_dates).dropna(how="all")
        ic_w = IC.reindex(use_dates).dropna(how="all")
        if len(ls_w) < min_months:
            continue
        sd = ls_w.std(ddof=1)
        w3 = (1.0 / sd); w3 = w3 / w3.sum()
        mic = ic_w.mean().clip(lower=0)
        w4 = mic / mic.sum() if mic.sum() > 0 else pd.Series(1.0 / len(ids), index=ids)
        W3.loc[t] = w3.values; W4.loc[t] = w4.values
        C3.loc[t] = sum(w3[k] * st["Z"][k].loc[t] for k in ids)
        C4.loc[t] = sum(w4[k] * st["Z"][k].loc[t] for k in ids)
    comps = {"C1_ZEW": C1, "C2_RANKAGG": C2, "C3_VOLADJ": C3, "C4_ICW": C4}
    return comps, dict(W3=W3, W4=W4, LS=LS, IC=IC)
