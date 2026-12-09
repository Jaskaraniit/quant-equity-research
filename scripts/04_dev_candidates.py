"""
04_dev_candidates.py -- Development phase (2012-01 .. 2018-12 OOS; IS 2010-2011 descriptive).
Stage A: run all 18 pre-registered candidates through the engine; inference (HAC, Holm, BH, RC, DSR).
Stage B: pre-registered robustness grids (size x rebalance x lag; window grids are descriptive only).
No parameter is chosen from these results; selection is done by scripts/07 using the frozen scorecard.
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.prereg import load_design
D = load_design()
import numpy as np, pandas as pd
from src import backtest as bt, statistics as ST, signals as SG, features as F, research as R

t0 = time.time()
OUT = "results/dev"; os.makedirs(OUT, exist_ok=True)
st, comps, aux = R.load_state()
cands = R.candidate_scores(st, comps)
names = list(cands)
assert len(names) == D["candidates"]["K"] == 18
rng = np.random.default_rng(D["seeds"]["bootstrap"])
costs = D["costs"]["scenarios_bps"]
m0 = R.m0_index(st)
fwd_dev = st["fwd"].iloc[m0:]
reg = R.regime_table(st)

PR = {}            # (name, form, cost) -> period returns
rows = []
daily_store = {}
for name, sc in cands.items():
    daily, per, ex = R.run_engine(st, sc)
    daily_store[name] = (daily, per)
    pr, turn = R.candidate_metrics(daily, per, costs)
    for k, v in pr.items():
        PR[(name,) + k] = v
    P10 = pr[("HEDGED", 10)]; P30 = pr[("HEDGED", 30)]; P0 = pr[("HEDGED", 0)]
    h = ST.nw_test(P10.values, 3)
    nd = bt.net_daily(daily, "HEDGED", 10)
    ps = ST.perf_summary(P10, nd)
    ls, ic = SG.quintile_ls_and_ic(sc, fwd_dev)
    z = F.cs_zscore(sc.loc[fwd_dev.index])
    lam, fm = ST.fama_macbeth(z, fwd_dev)
    icn = ST.nw_test(ic.values, 3)
    sub = R.subperiod_masks(per)
    r = dict(candidate=name, n_periods=len(P10),
             hedged_sr_g=ST.sharpe(P0), hedged_sr_10=ps["sharpe"], hedged_sr_30=ST.sharpe(P30),
             hedged_ann_net10=ps["ann_mean"], hedged_ann_net30=P30.mean() * 12, hedged_vol=ps["ann_vol"],
             hedged_cagr10=ps["cagr"], sortino10=ps["sortino"], maxdd10=ps["max_dd"], calmar10=ps["calmar"],
             hit10=ps["hit_rate"], nw_t=h["t"], p_two=h["p_two"], p_one_pos=h["p_one_pos"],
             lo_sr_10=ST.sharpe(pr[("LO", 10)]), lo_ann_net10=pr[("LO", 10)].mean() * 12,
             ls_sr_gross=ST.sharpe(pr[("LS", 0)]), ls_sr_10=ST.sharpe(pr[("LS", 10)]),
             turn_stock_2sided_pa=turn["HEDGED"].mean() * 12,   # includes hedge component
             breakeven_bps=R.breakeven_bps(P0, turn["HEDGED"]),
             ic_mean=ic.mean(), ic_ir=ic.mean() / ic.std(ddof=1), ic_nw_t=icn["t"], ic_pos_share=float((ic > 0).mean()),
             fm_lambda=fm["mean"], fm_t=fm["t"],
             sub_2012_13=P10[sub["2012-2013"]].mean() * 12, sub_2014_18=P10[sub["2014-2018"]].mean() * 12,
             roll36_pos_share=R.rolling_pos_share(P10), beta_mean=per["beta"].mean())
    rg = reg.loc[per["signal"]]
    for lab, mask in {"bull": rg["bull"] == 1.0, "bear": rg["bull"] == 0.0,
                      "highvol": rg["highvol"] == 1.0, "lowvol": rg["highvol"] == 0.0}.items():
        x = P10[mask.values]
        r[f"reg_{lab}_mean_ann"] = x.mean() * 12 if len(x) > 2 else np.nan
        r[f"reg_{lab}_n"] = int(mask.sum())
    rows.append(r)
tab = pd.DataFrame(rows).set_index("candidate")

# ---- cross-candidate inference
P10m = pd.DataFrame({n: PR[(n, "HEDGED", 10)] for n in names})
P30m = pd.DataFrame({n: PR[(n, "HEDGED", 30)] for n in names})
tab["p_holm"] = ST.holm(tab["p_two"].values)
tab["p_bh"] = ST.benjamini_hochberg(tab["p_two"].values)
rc = ST.reality_check(P10m.values, B=D["inference"]["reality_check"]["B"],
                      mean_block=D["inference"]["reality_check"]["mean_block_periods"], rng=rng)
rho, keff = ST.effective_trials(P10m)
dsr, sr0 = ST.dsr_probabilities(P10m, keff, len(names))
tab["dsr_keff"] = dsr["dsr_Keff"]; tab["dsr_K18"] = dsr["dsr_K"]
ci = {n: ST.sharpe_ci(P10m[n].values, rng=rng) for n in names}
tab["sr10_ci_lo"] = [ci[n][0] for n in names]; tab["sr10_ci_hi"] = [ci[n][1] for n in names]
tab.to_csv(f"{OUT}/candidate_table.csv")
P10m.to_csv(f"{OUT}/period_returns_hedged_net10.csv"); P30m.to_csv(f"{OUT}/period_returns_hedged_net30.csv")
pd.DataFrame({n: PR[(n, "HEDGED", 0)] for n in names}).to_csv(f"{OUT}/period_returns_hedged_gross.csv")
pd.DataFrame({n: PR[(n, "LO", 10)] for n in names}).to_csv(f"{OUT}/period_returns_LO_net10.csv")
pd.DataFrame({n: PR[(n, "LS", 0)] for n in names}).to_csv(f"{OUT}/period_returns_LS_gross.csv")
cost_sens = pd.DataFrame({(n, c): [ST.sharpe(PR[(n, "HEDGED", c)]), PR[(n, "HEDGED", c)].mean() * 12]
                          for n in names for c in costs}, index=["sharpe", "ann_mean"]).T
cost_sens.index.names = ["candidate", "cost_bps"]; cost_sens.to_csv(f"{OUT}/cost_sensitivity_hedged.csv")
json.dump(dict(reality_check=rc, rho_bar=rho, K_eff=keff, sr0=sr0, n_periods=int(len(P10m))),
          open(f"{OUT}/family_inference.json", "w"), indent=1)
pd.to_pickle(daily_store, "results/cache/daily_store.pkl")
print("stage A done: %d candidates, %d periods, RC p=%.3f, K_eff=%.1f  (%.0fs)" % (len(names), len(P10m), rc["p"], keff, time.time() - t0))

# ---- Stage B: pre-registered grids (size x rebalance x lag), net hedged Sharpe at 10 bps
grid = []
for name, sc in cands.items():
    steps = [1] if name in R.ML_IDS else D["robustness"]["grids"]["rebalance"]
    stepmap = {"monthly": 1, "bimonthly": 2, "quarterly": 3}
    for size in D["robustness"]["grids"]["portfolio_size"]:
        for rb in steps:
            s_ = rb if isinstance(rb, int) else stepmap[rb]
            for lag in D["robustness"]["grids"]["execution_lag_days"]:
                daily, per, _ = R.run_engine(st, sc, frac=R.FRAC[size], step=s_, lag=lag)
                p = bt.period_returns(daily, "HEDGED", 10, per)
                grid.append(dict(candidate=name, size=size, step=s_, lag=lag, n=len(p),
                                 sharpe=ST.sharpe(p, ppy=12 / s_), ann_mean=p.mean() * 12 / s_))
grid = pd.DataFrame(grid)
grid.to_csv(f"{OUT}/robustness_grid.csv", index=False)
pr_share = grid.groupby("candidate").apply(lambda g: float((g["sharpe"] > 0).mean()))
tab["param_robustness"] = pr_share.reindex(tab.index)
tab.to_csv(f"{OUT}/candidate_table.csv")
print("stage B done: %d grid runs (%.0fs)" % (len(grid), time.time() - t0))

# ---- descriptive window grids (never used to choose parameters)
wg = []
P = st["panel"]["prices"]; ret = st["panel"]["ret"]; ex = st["panel"]["excess"]; mx = st["panel"]["mkt_excess"]
valid = st["valid"]
sigs = st["sigs"]
for form in D["robustness"]["grids"]["momentum_formation_days"]:
    for skip in D["robustness"]["grids"]["momentum_skip_days"]:
        if skip >= form:
            continue
        sc = (P.shift(skip) / P.shift(form) - 1).where(valid).loc[sigs]
        d_, p_, _ = R.run_engine(st, sc)
        wg.append(dict(family="momentum", window=form, skip=skip, sharpe_net10=ST.sharpe(bt.period_returns(d_, "HEDGED", 10, p_))))
for w in D["robustness"]["grids"]["vol_beta_windows"]:
    vol = -ret.rolling(w).std()
    beta, iv = F.rolling_beta_ivol(ex, mx, w)
    for fam, s in (("lowvol", vol), ("lowbeta", -beta), ("lowivol", -iv)):
        sc = s.where(valid).loc[sigs]
        d_, p_, _ = R.run_engine(st, sc)
        wg.append(dict(family=fam, window=w, skip=0, sharpe_net10=ST.sharpe(bt.period_returns(d_, "HEDGED", 10, p_))))
pd.DataFrame(wg).to_csv(f"{OUT}/window_grids_descriptive.csv", index=False)
print("window grids done (%.0fs)" % (time.time() - t0))
