"""06_dev_optimisation.py -- Optimisation family on the development OOS (estimation-error study)."""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.prereg import load_design
D = load_design()
import numpy as np, pandas as pd
from src import backtest as bt, statistics as ST, research as R, portfolio as PF

t0 = time.time()
OUT = "results/dev"
st, comps, aux = R.load_state()
mk = st["mk"]; cols = st["cols"]; N = len(cols)
ex = st["panel"]["excess"][cols].values
valid = st["valid"].loc[st["sigs"]]
dates = R.dev_dates(st, 1)
cfg = D["optimisation_family"]; cap = cfg["max_weight"]; est = cfg["estimation"]
rng = np.random.default_rng(D["seeds"]["bootstrap"])
strategies = cfg["strategies"]
W = {s: {} for s in strategies}; info = []
drift_prev = {s: np.zeros(N) for s in strategies}
events_idx = [mk.pos(t) for t in dates]

for j, t in enumerate(dates):
    p = mk.pos(t)
    L = min(est["window_days"], p)
    Xw = ex[p - L + 1: p + 1]
    full = ~np.isnan(Xw).any(0)
    use = np.where(full)[0]
    elig = np.where(valid.loc[t].values)[0]
    assert L >= est["min_days"]
    X = Xw[:, use]; mu = X.mean(0); S = PF.lw_cov(X)
    wv = {}
    wv["EW"] = np.zeros(N); wv["EW"][elig] = 1.0 / len(elig)
    w, s1 = PF.min_variance(S, cap); wv["MV"] = np.zeros(N); wv["MV"][use] = w
    wp = drift_prev["MV_TC"][use]; sp = wp.sum()
    if j == 0:
        wv["MV_TC"] = wv["MV"].copy()
    else:
        w, s2 = PF.min_variance(S, cap, w_prev=wp, l1_cap=2 * cfg["MV_TC_one_way_turnover_cap"] + (1 - sp))
        wv["MV_TC"] = np.zeros(N); wv["MV_TC"][use] = w if w is not None else wp / max(sp, 1e-12)
    w, s3 = PF.max_sharpe(mu, S, cap)
    wv["MS_RAW"] = np.zeros(N); wv["MS_RAW"][use] = w if w is not None else wv["MV"][use]
    mus = 0.5 * mu + 0.5 * mu.mean()
    w, s4 = PF.max_sharpe(mus, S, cap)
    wv["MS_SHRUNK"] = np.zeros(N); wv["MS_SHRUNK"][use] = w if w is not None else wv["MV"][use]
    w, s5 = PF.risk_parity(S); wv["RP"] = np.zeros(N); wv["RP"][use] = w
    info.append(dict(date=t, n_opt=len(use), L=L, st_mv=s1, st_ms=s3, st_ms_s=s4, st_rp=s5))
    for s in strategies:
        W[s][t] = wv[s]
    # drift each strategy's weights to the next event (needed for the turnover-capped programme)
    if j + 1 < len(dates):
        R_ = mk.ret[events_idx[j] + 1 + 1: events_idx[j + 1] + 1 + 1]   # exec = signal+1
        for s in strategies:
            Gc = np.cumprod(1 + R_, axis=0); V = Gc @ wv[s]
            drift_prev[s] = wv[s] * Gc[-1] / V[-1]

pd.DataFrame(info).to_csv(f"{OUT}/optimiser_status.csv", index=False)
rows, PRs = [], {}
for s in strategies:
    wdf = pd.DataFrame(W[s], index=cols).T
    d_, p_, ex_ = R.run_engine(st, None, weights=wdf)
    pr = bt.period_returns(d_, "LO", D["costs"]["baseline_bps_per_side"], p_)
    pr30 = bt.period_returns(d_, "LO", 30, p_)
    PRs[s] = pr
    ps = ST.perf_summary(pr, bt.net_daily(d_, "LO", 10))
    wm = wdf.values
    rows.append(dict(strategy=s, sharpe_net10=ps["sharpe"], sharpe_net30=ST.sharpe(pr30), ann_mean_net10=ps["ann_mean"],
                     ann_vol=ps["ann_vol"], max_dd=ps["max_dd"], two_sided_turnover_pa=bt.turnover_per_period(d_, "LO", p_).mean() * 12,
                     avg_max_weight=float(wm.max(1).mean()), avg_eff_n=float((1 / (wm ** 2).sum(1)).mean())))
    wdf.to_csv(f"{OUT}/weights_{s}.csv")
tab = pd.DataFrame(rows).set_index("strategy")
# NIFTY benchmark (period level, excess of rf) on the same periods
FW, RFP, MP = st["FWD"], st["RFP"], st["MP"]
m0 = R.m0_index(st); idx = st["sigs"][m0:len(st["sigs"]) - 1]
nif = pd.Series((MP - RFP)[m0:], index=idx)
tab.loc["NIFTY_excess", ["sharpe_net10", "ann_mean_net10", "ann_vol"]] = [ST.sharpe(nif), nif.mean() * 12, nif.std() * np.sqrt(12)]
# paired bootstrap vs EW
cmp = {}
for s in strategies:
    if s == "EW":
        continue
    cmp[s] = ST.paired_boot_diff(PRs[s].values, PRs["EW"].values, stat="sharpe", rng=rng)
ps = [cmp[s]["p_one"] for s in cmp]; adj = ST.holm(ps)
for s, a in zip(cmp, adj):
    tab.loc[s, "sharpe_diff_vs_EW"] = cmp[s]["diff"]; tab.loc[s, "p_one_vs_EW"] = cmp[s]["p_one"]; tab.loc[s, "p_holm_vs_EW"] = a
tab.to_csv(f"{OUT}/optimisation_family.csv")
pd.DataFrame(PRs).to_csv(f"{OUT}/period_returns_optimisers_LO_net10.csv")
print(tab.round(3).to_string()); print("(%.0fs)" % (time.time() - t0))
