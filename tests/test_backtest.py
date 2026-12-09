import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from src import backtest as bt

def synth(T=700, N=20, seed=0):
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2010-01-01", periods=T)
    cols = [f"S{i:02d}" for i in range(N)]
    m = rng.normal(0.0004, 0.01, T)
    b = rng.uniform(0.5, 1.5, N)
    r = m[:, None] * b + rng.normal(0, 0.012, (T, N))
    r[0] = np.nan
    ret = pd.DataFrame(r, index=cal, columns=cols)
    px = (1 + ret.fillna(0)).cumprod() * 100
    nifty = pd.Series((1 + np.nan_to_num(m)).cumprod() * 1000, index=cal)
    rf = np.full(T, 0.00015)
    beta = pd.DataFrame(np.tile(b, (T, 1)), index=cal, columns=cols)
    mk = bt.Market(cal=cal, cols=cols, ret=np.nan_to_num(r), ret_signal=ret, prices=px,
                   mkt=np.nan_to_num(m), rf=rf, beta=beta.values, nifty=nifty)
    return mk, ret

def month_ends(cal):
    s = pd.Series(cal, index=cal)
    return pd.DatetimeIndex(s.groupby([cal.year, cal.month]).max().values)

def test_buy_and_hold_period_return_exact():
    mk, ret = synth()
    me = month_ends(mk.cal)[8:14]
    rng = np.random.default_rng(1)
    sc = pd.DataFrame(rng.normal(size=(len(me), 20)), index=me, columns=mk.cols)
    ev = bt.make_events(mk, sc, me, 0.2, 1)
    daily, per, ex = bt.simulate(mk, ev)
    for j in range(len(per)):
        a, b = ev[j], ev[j + 1]
        gross = (1 + mk.ret[a["e"] + 1: b["e"] + 1]).prod(0) - 1
        expected = (a["wt"] * gross).sum()
        got = (1 + (daily.loc[daily.period == j, "LO_g"] + mk.rf[a["e"] + 1: b["e"] + 1] if j > 0 else 0)).prod() - 1 if False else None
        d = daily[(daily.index > mk.cal[a["e"]]) & (daily.index <= mk.cal[b["e"]])]
        lo_gross = ((1 + d["LO_g"] + mk.rf[a["e"] + 1: b["e"] + 1]).prod() - 1)
        assert abs(lo_gross - expected) < 1e-12

def test_first_event_turnover_is_one_and_weights_sum_to_one():
    mk, _ = synth(); me = month_ends(mk.cal)[8:12]
    sc = pd.DataFrame(np.random.default_rng(2).normal(size=(len(me), 20)), index=me, columns=mk.cols)
    ev = bt.make_events(mk, sc, me, 0.2, 1)
    daily, per, _ = bt.simulate(mk, ev)
    assert abs(daily["tS"].iloc[0] - 1.0) < 1e-12
    assert all(abs(a["wt"].sum() - 1) < 1e-12 and abs(a["wb"].sum() - 1) < 1e-12 for a in ev)
    # identical scores every month -> only drift turnover afterwards (small, > 0)
    sc2 = pd.DataFrame(np.tile(sc.iloc[0].values, (len(me), 1)), index=me, columns=mk.cols)
    d2, _, _ = bt.simulate(mk, bt.make_events(mk, sc2, me, 0.2, 1))
    t = d2.loc[d2.tS > 0, "tS"].values
    assert t[0] == 1.0 and (t[1:] < 0.4).all() and (t[1:] > 0).all()

def test_execution_lag_no_same_day_trading():
    mk, _ = synth(); me = month_ends(mk.cal)[8:12]
    sc = pd.DataFrame(np.random.default_rng(3).normal(size=(len(me), 20)), index=me, columns=mk.cols)
    ev = bt.make_events(mk, sc, me, 0.2, 1)
    assert all(a["e"] == a["p"] + 1 for a in ev)
    daily, _, _ = bt.simulate(mk, ev)
    assert daily.index[0] == mk.cal[ev[0]["e"]] and daily["LO_g"].iloc[0] == 0.0   # nothing earned on trade day

def test_no_lookahead_future_returns_do_not_change_past():
    mk, _ = synth(); me = month_ends(mk.cal)[8:16]
    sc = pd.DataFrame(np.random.default_rng(4).normal(size=(len(me), 20)), index=me, columns=mk.cols)
    d_full, per_full, _ = bt.simulate(mk, bt.make_events(mk, sc, me, 0.2, 1))
    cut = bt.make_events(mk, sc, me[:5], 0.2, 1)
    d_cut, _, _ = bt.simulate(mk, cut)
    mk2, _ = synth(); mk2.ret[cut[-1]["e"] + 1:] *= 3      # perturb the future
    d_pert, _, _ = bt.simulate(mk2, bt.make_events(mk2, sc, me[:5], 0.2, 1))
    pd.testing.assert_frame_equal(d_cut, d_pert)           # same events, unaffected by data beyond the last event
    common = d_cut.index
    np.testing.assert_allclose(d_full.loc[common[:-1], "LO_g"], d_cut.loc[common[:-1], "LO_g"], atol=1e-14)

def test_costs_linear_and_hedge_formula():
    mk, _ = synth(); me = month_ends(mk.cal)[8:14]
    sc = pd.DataFrame(np.random.default_rng(5).normal(size=(len(me), 20)), index=me, columns=mk.cols)
    daily, per, ex = bt.simulate(mk, bt.make_events(mk, sc, me, 0.2, 1))
    g = bt.period_returns(daily, "HEDGED", 0.0); n10 = bt.period_returns(daily, "HEDGED", 10.0)
    assert (n10 < g).all()
    r10 = bt.net_daily(daily, "LO", 10.0); assert abs((daily.LO_g - r10 - 10e-4 * daily.tS).abs().max()) < 1e-15
    a = ex["events"][0]; e2 = ex["events"][1]["e"]
    expected = (bt._block(mk.ret[a["e"] + 1: e2 + 1], a["wt"])[0] - mk.rf[a["e"] + 1: e2 + 1]) \
               - a["beta"] * (mk.mkt[a["e"] + 1: e2 + 1] - mk.rf[a["e"] + 1: e2 + 1])
    np.testing.assert_allclose(daily.loc[daily.period == 0, "HEDGED_g"].values[1:], expected)   # [0] is the trade day

def test_approximator_matches_engine_gross():
    mk, _ = synth(); me = month_ends(mk.cal)[8:22]
    rng = np.random.default_rng(6)
    sc = pd.DataFrame(rng.normal(size=(len(me), 20)), index=me, columns=mk.cols)
    ev = bt.make_events(mk, sc, me, 0.2, 1)
    daily, per, _ = bt.simulate(mk, ev)
    eng = bt.period_returns(daily, "HEDGED", 0.0).values
    FWD, RFP, MP, B = bt.build_period_arrays(mk, me)
    app = bt.approx_hedged(sc.values[:-1], FWD, RFP, MP, B, 0.2, 0.0)
    assert np.corrcoef(eng, app)[0, 1] > 0.99 and np.nanmean(np.abs(eng - app)) < 1.5e-3   # daily vs period compounding of two legs

def test_random_null_sharpe_centered_near_zero_before_costs():
    mk, _ = synth(T=1500, N=30, seed=9); me = month_ends(mk.cal)[8:60]
    FWD, RFP, MP, B = bt.build_period_arrays(mk, me)
    el = np.ones((len(me) - 1, 30), bool)
    sr = bt.random_selection_null(FWD, RFP, MP, B, el, 200, 4, 0.2, 0.0, np.random.default_rng(0))
    assert abs(sr.mean()) < 0.35 and sr.shape == (200, 4)
