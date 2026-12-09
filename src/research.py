"""
research.py -- Orchestration helpers for the development phase (candidate assembly, engine runs, metrics).
All parameters come from config/prereg.yaml (via load_design()).
"""
import dataclasses, glob, os, pickle
import numpy as np
import pandas as pd
from scipy import stats
from . import backtest as bt
from . import statistics as ST
from . import signals as SG
from . import features as F

DEV_FIRST_SIGNAL = pd.Timestamp("2011-12-30")        # first signal whose execution date is >= 2012-01-02
FRAC = {"tercile": 1 / 3, "quintile": 0.2, "decile": 0.1}
ML_IDS = ["ML1_RIDGE", "ML2_LASSO", "ML3_RF", "ML4_GBM"]


def load_state():
    S = pickle.load(open("results/cache/state.pkl", "rb"))
    return S["st"], S["comps"], S["aux"]


def load_ml_scores(st, name):
    rows = {}
    for f in sorted(glob.glob(f"results/cache/ml/{name}_*.pkl")):
        rows.update(pickle.load(open(f, "rb"))["preds"])
    df = pd.DataFrame(rows).T.reindex(columns=st["cols"])
    return df.sort_index()


def candidate_scores(st, comps):
    c = {k: st["scores"][k] for k in F.SIGNAL_IDS}
    c.update(comps)
    for n in ML_IDS:
        c[n] = load_ml_scores(st, n)
    return c


def m0_index(st):
    return int(np.where(st["sigs"] == DEV_FIRST_SIGNAL)[0][0])


def dev_dates(st, step=1):
    return st["sigs"][m0_index(st)::step]


def is_dates(st):
    return st["sigs"][: m0_index(st) + 1]


def run_engine(st, score, frac=0.2, step=1, lag=1, dates=None, exclude=None, mk=None, weights=None):
    mk = mk or st["mk"]
    dates = dates if dates is not None else dev_dates(st, step)
    ev = bt.make_events(mk, score, dates, frac, lag, exclude=exclude, weights=weights)
    return bt.simulate(mk, ev)


def drift_neutral_market(st, lam):
    """Evaluation-return stress: r~ = r - lam*(mu_i - mean mu), mu_i = dev-sample mean daily return."""
    r = st["panel"]["ret"]
    mu = r.mean()
    adj = r - lam * (mu - mu.mean())
    return dataclasses.replace(st["mk"], ret=np.nan_to_num(adj[st["mk"].cols].values, nan=0.0))


def regime_table(st):
    p = st["panel"]
    nifty = p["nifty"]
    sma = nifty.rolling(200).mean()
    vol = p["mkt"].rolling(63).std()
    med = vol.expanding(min_periods=252).median()
    out = pd.DataFrame({"bull": (nifty > sma).astype(float), "highvol": (vol > med).astype(float)})
    out.loc[sma.isna(), "bull"] = np.nan
    out.loc[med.isna(), "highvol"] = np.nan
    return out.reindex(st["sigs"])


def subperiod_masks(per: pd.DataFrame):
    y = pd.DatetimeIndex(per["end"]).year
    return {"2012-2013": (y >= 2012) & (y <= 2013), "2014-2018": (y >= 2014) & (y <= 2018)}


def candidate_metrics(daily, per, costs=(0, 5, 10, 20, 30, 40, 50)):
    """Compact metric set for one candidate run (all forms, all cost scenarios)."""
    out = {}
    for form in ("LO", "HEDGED", "LS"):
        for c in costs:
            pr = bt.period_returns(daily, form, c, per)
            out[(form, c)] = pr
    turn = {f: bt.turnover_per_period(daily, f, per) for f in ("LO", "HEDGED", "LS")}
    return out, turn


def breakeven_bps(gross_pr: pd.Series, turn: pd.Series) -> float:
    t = turn.mean()
    return float(gross_pr.mean() / t * 1e4) if t > 0 else np.nan


def rolling_pos_share(pr: pd.Series, w=36) -> float:
    if len(pr) < w:
        return np.nan
    m = pr.rolling(w).mean().dropna()
    return float((m > 0).mean())


def percentile_rank(s: pd.Series, higher_better=True) -> pd.Series:
    r = s.rank(method="average", ascending=higher_better)
    return (r - 1) / (len(s) - 1)
