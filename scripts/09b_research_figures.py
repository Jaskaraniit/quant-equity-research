"""09b_research_figures.py -- Research figures (development + holdout; holdout shaded). Post-hoc visualisation only."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.prereg import load_design
D = load_design()
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from src import backtest as bt, statistics as ST, research as R, signals as SG, features as FE
sns.set_theme(style="whitegrid", context="notebook"); FIG = "figures"
HS = pd.Timestamp("2019-01-01")
st_dev, comps, aux = R.load_state()
st = SG.build_state()                                    # full sample (lock exists)
sel = json.load(open("results/dev_phase_complete.json"))["selected_strategy"]
cands_dev = R.candidate_scores(st_dev, comps)
tab = pd.read_csv("results/dev/candidate_table.csv", index_col=0)
sc = st["scores"][sel]; mk = st["mk"]; sigs = st["sigs"]
dd_ = pd.read_pickle("results/cache/selected_run.pkl"); dev_daily, dev_per = dd_["daily"], dd_["per"]
hd_daily = pd.read_csv("results/holdout/selected_daily.csv", index_col=0, parse_dates=True)
hd_dates = sigs[sigs >= pd.Timestamp("2018-12-31")]
hd_per_sig = hd_dates[:-1]
def shade(ax):
    ax.axvspan(HS, pd.Timestamp("2022-12-31"), color="orange", alpha=.10); ax.axvline(HS, color="grey", ls="--", lw=.8)
    ax.set_xlim(pd.Timestamp("2011-12-01"), pd.Timestamp("2023-01-31"))
def chain(form, c):
    a = bt.net_daily(dev_daily, form, c).iloc[1:]; b = bt.net_daily(hd_daily, form, c).iloc[1:]
    return pd.concat([a, b])
def save(name): plt.tight_layout(); plt.savefig(f"{FIG}/{name}.png", dpi=130); plt.close()
cal = mk.cal
# NIFTY excess & EW-universe hedged (daily), chained
uni = st["valid"].loc[sigs].astype(float).where(st["valid"].loc[sigs])
d_ud, _, _ = R.run_engine(st, uni, frac=1.0, dates=R.dev_dates(st_dev) if False else sigs[(sigs >= pd.Timestamp("2011-12-30")) & (sigs <= pd.Timestamp("2018-11-30"))])
d_uh, _, _ = R.run_engine(st, uni, frac=1.0, dates=hd_dates)
ewH = pd.concat([bt.net_daily(d_ud, "HEDGED", 10).iloc[1:], bt.net_daily(d_uh, "HEDGED", 10).iloc[1:]])
pos = cal.get_indexer(ewH.index.union(chain("HEDGED", 10).index))
nif = pd.Series(mk.mkt[pos] - mk.rf[pos], index=cal[pos])
curves = {"S01 hedged net 10bps": chain("HEDGED", 10), "S01 hedged net 30bps": chain("HEDGED", 30), "S01 long-only (excess of RF) net 10bps": chain("LO", 10),
          "EW universe hedged net 10bps": ewH, "NIFTY excess of RF": nif.reindex(chain("HEDGED", 10).index)}
# R01/R02 equity + drawdowns
fig, ax = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
for k, s in curves.items():
    e = (1 + s.fillna(0)).cumprod(); ax[0].plot(e, label=k, lw=1.6 if "S01 hedged net 10" in k else 1)
    ax[1].plot(e / e.cummax() - 1, lw=1.2 if "S01 hedged net 10" in k else .8)
for a in ax: shade(a)
ax[0].legend(fontsize=8); ax[0].set_title("Equity curves (net of costs). Orange = locked holdout 2019-22; ~1 month buffer between periods")
ax[1].set_title("Drawdowns"); save("res_01_equity_and_drawdowns")
# R03/R04 rolling Sharpe, vol, beta
h = curves["S01 hedged net 10bps"]; lo = curves["S01 long-only (excess of RF) net 10bps"]; ne = curves["NIFTY excess of RF"]
fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
ax[0].plot(h.rolling(252).mean() / h.rolling(252).std() * np.sqrt(252)); ax[0].axhline(0, color="k", lw=.7); ax[0].set_title("Rolling 252-day Sharpe, S01 hedged net 10bps")
ax[1].plot(h.rolling(63).std() * np.sqrt(252), label="hedged"); ax[1].plot(lo.rolling(63).std() * np.sqrt(252), label="long-only"); ax[1].legend(); ax[1].set_title("Rolling 63-day annualised volatility")
ax[2].plot(lo.rolling(252).cov(ne) / ne.rolling(252).var(), label="long-only beta"); ax[2].plot(h.rolling(252).cov(ne) / ne.rolling(252).var(), label="hedged residual beta"); ax[2].axhline(0, color="k", lw=.7); ax[2].legend()
ax[2].set_title("Rolling 252-day beta to NIFTY excess return")
for a in ax: shade(a)
save("res_02_rolling_sharpe_vol_beta")
# R05 factor cumulative returns (gross quintile L/S, dev OOS)
ls = pd.read_csv("results/dev/period_returns_LS_gross.csv", index_col=0, parse_dates=True)
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
(1 + ls[FE.SIGNAL_IDS]).cumprod().plot(ax=ax[0], lw=1); ax[0].set_title("Single-signal quintile long-short (gross), dev OOS"); ax[0].legend(fontsize=6, ncol=2)
(1 + ls[["C1_ZEW", "C2_RANKAGG", "C3_VOLADJ", "C4_ICW", "ML1_RIDGE", "ML2_LASSO", "ML3_RF", "ML4_GBM"]]).cumprod().plot(ax=ax[1], lw=1); ax[1].set_title("Composites and ML, quintile L/S (gross), dev OOS"); ax[1].legend(fontsize=6, ncol=2)
save("res_03_factor_cumulative_returns")
# R06 IC time series
fwd = st["fwd"]
def ic_of(score, idx): return SG.quintile_ls_and_ic(score.loc[idx], fwd.loc[idx])[1]
ic_dev = ic_of(st["scores"][sel], fwd.index[(fwd.index >= "2011-12-30")]); ic_all = pd.concat([ic_dev, ic_of(st["scores"][sel], hd_per_sig)])
c4 = comps["C4_ICW"]; ic_c4 = ic_of(c4.reindex(sigs), fwd.index[(fwd.index >= "2011-12-30") & (fwd.index <= "2018-11-30")]) if True else None
fig, ax = plt.subplots(2, 1, figsize=(12, 6.5), sharex=False)
ax[0].bar(ic_all.index, ic_all.values, width=20, color=np.where(ic_all.index >= HS, "darkorange", "steelblue")); ax[0].set_title(f"Monthly rank IC of S01 (dev mean {ic_dev.mean():.3f}; holdout mean {ic_all[ic_all.index>=HS].mean():.3f})"); ax[0].axhline(0, color="k", lw=.6)
ax[1].plot(ic_all.cumsum(), label="S01"); ax[1].plot(ic_c4.cumsum(), label="C4 (dev)"); ax[1].legend(); ax[1].axvline(HS, color="grey", ls="--"); ax[1].set_title("Cumulative IC")
save("res_04_ic_time_series")
# R07 factor correlation matrices
fig, ax = plt.subplots(1, 2, figsize=(15, 6))
sns.heatmap(ls.corr(), cmap="RdBu_r", center=0, annot=False, ax=ax[0], square=True, xticklabels=True, yticklabels=True); ax[0].set_title("Correlation of candidate L/S (gross) returns, dev OOS"); ax[0].tick_params(labelsize=7)
P10 = pd.read_csv("results/dev/period_returns_hedged_net10.csv", index_col=0)
sns.heatmap(P10.corr(), cmap="RdBu_r", center=0, ax=ax[1], square=True, xticklabels=True, yticklabels=True); ax[1].set_title("Correlation of candidate hedged net returns (basis of K_eff)"); ax[1].tick_params(labelsize=7)
save("res_05_factor_correlation_matrices")
# R08 portfolio weights
dm = R.dev_dates(st_dev); evd = bt.make_events(mk, st["scores"][sel], list(dm) + list(hd_dates[1:]), 0.2, 1)
Wm = pd.DataFrame(np.array([a["wt"] for a in evd]), index=[a["t"] for a in evd], columns=mk.cols)
keep = Wm.mean().sort_values(ascending=False).index[:25]
fig, ax = plt.subplots(figsize=(13, 6)); sns.heatmap(Wm[keep].T, cmap="Blues", ax=ax, xticklabels=12, cbar_kws=dict(label="weight")); ax.set_title("S01 top-quintile weights over time (25 most-held names)")
ax.set_xticklabels([d.strftime("%Y-%m") for d in Wm.index[::12]], rotation=45); save("res_06_portfolio_weights")
# R09 risk contribution
rc = pd.read_csv("results/dev/selected_risk_contributions.csv", index_col=0, parse_dates=True)
top = rc.drop(columns=["port_vol_ann", "hhi", "eff_n"]).mean().sort_values(ascending=False).index[:10]
fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
body = rc[top].copy(); body["other"] = 1 - body.sum(axis=1); body.plot.area(ax=ax[0], lw=0, alpha=.85, cmap="tab20"); ax[0].set_title("Ex-ante risk contribution (Ledoit-Wolf, 252d), top-10 contributors; dev"); ax[0].legend(fontsize=6, ncol=4)
ax[1].plot(rc["port_vol_ann"], label="ex-ante vol (long-only book)"); ax[1].set_ylabel("vol"); a2 = ax[1].twinx(); a2.plot(rc["eff_n"], color="r", label="effective N"); ax[1].legend(loc="upper left"); a2.legend(loc="upper right"); save("res_07_risk_contribution")
# R10 return distribution
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
hm = pd.read_csv("results/holdout/selected_period_returns.csv", index_col=0, parse_dates=True)["HEDGED_10"]; dm10 = P10[sel]
for r_, lab, col in ((dm10, "dev OOS", "steelblue"), (hm, "holdout", "darkorange")):
    sns.histplot(r_, bins=18, stat="density", alpha=.45, label=f"{lab} (n={len(r_)})", ax=ax[0], color=col); ax[0].axvline(np.quantile(r_, .05), color=col, ls="--")
ax[0].legend(); ax[0].set_title("Monthly net hedged returns; dashed = 5% historical VaR")
daily10 = chain("HEDGED", 10); ax[1].hist(daily10, bins=120, density=True, alpha=.7); ax[1].axvline(np.quantile(daily10, .01), color="r", ls="--", label="1% VaR"); ax[1].legend(); ax[1].set_title("Daily net hedged returns (pooled)")
save("res_08_return_distribution")
# R11 signal-decile performance and R12 long vs short
def decile_table(score, idx):
    out = []
    for t in idx:
        s = score.loc[t]; f = fwd.loc[t]; m = s.notna() & f.notna()
        if m.sum() < 20: continue
        q = pd.qcut(s[m].rank(method="first"), 10, labels=False); out.append(f[m].groupby(q).mean())
    return pd.DataFrame(out)
dtd = decile_table(st["scores"][sel], fwd.index[(fwd.index >= "2011-12-30") & (fwd.index <= "2018-10-31")]); dth = decile_table(st["scores"][sel], hd_per_sig)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
for a_, d_, t in ((ax[0], dtd, "dev OOS"), (ax[1], dth, "holdout")):
    m_, s_ = d_.mean() * 12, d_.std() / np.sqrt(len(d_)) * 12; a_.bar(range(1, 11), m_, yerr=1.96 * s_, capsize=2); a_.set_title(f"S01 decile forward return (annualised), {t}"); a_.set_xlabel("decile (10 = highest score)")
save("res_09_signal_deciles")
def legs(score, idx):
    rows = []
    for t in idx:
        s = score.loc[t]; f = fwd.loc[t]; m = s.notna() & f.notna(); k = int(np.floor(m.sum() * .2)); o = s[m].sort_values(ascending=False, kind="stable")
        rows.append(dict(date=t, long=f[o.index[:k]].mean(), short=f[o.index[-k:]].mean(), universe=f[m].mean()))
    return pd.DataFrame(rows).set_index("date")
lg = pd.concat([legs(st["scores"][sel], fwd.index[(fwd.index >= "2011-12-30") & (fwd.index <= "2018-10-31")]), legs(st["scores"][sel], hd_per_sig)])
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
(1 + lg[["long", "short", "universe"]]).cumprod().plot(ax=ax[0]); ax[0].axvline(HS, color="grey", ls="--"); ax[0].set_title("S01 top vs bottom quintile vs universe (gross, price)")
(1 + (lg["long"] - lg["short"])).cumprod().plot(ax=ax[1], label="long - short"); (1 + (lg["long"] - lg["universe"])).cumprod().plot(ax=ax[1], label="long - universe"); ax[1].legend(); ax[1].axvline(HS, color="grey", ls="--"); ax[1].set_title("Spreads (cumulative)")
save("res_10_long_vs_short")
lg.to_csv("results/selected_legs_gross.csv")
# R13 IS vs OOS vs holdout
isd = R.is_dates(st_dev); rows = []
for n in FE.SIGNAL_IDS + ["C1_ZEW", "C2_RANKAGG"]:
    d_, p_, _ = R.run_engine(st_dev, cands_dev[n], dates=isd)
    rows.append(dict(candidate=n, IS_2010_11=ST.sharpe(bt.period_returns(d_, "HEDGED", 10, p_)), dev_OOS_2012_18=tab.loc[n, "hedged_sr_10"]))
isf = pd.DataFrame(rows).set_index("candidate"); isf.loc[sel, "holdout_2019_22"] = json.load(open("results/holdout/holdout_results.json"))["selected"]["sharpe10"]
isf.to_csv("results/in_sample_vs_oos_sharpe.csv")
isf.plot.bar(figsize=(12, 4.5)); plt.title("Net hedged Sharpe (10 bps): in-sample vs development OOS vs holdout (selected strategy only)"); plt.axhline(0, color="k", lw=.7); save("res_11_is_vs_oos_vs_holdout")
# R14 cost sensitivity
cs = pd.read_csv("results/dev/cost_sensitivity_hedged.csv"); hp = pd.read_csv("results/holdout/selected_period_returns.csv", index_col=0)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
for n in [sel, "C4_ICW", "ML3_RF", "S07_LOWBETA"]:
    x = cs[cs.candidate == n]; ax[0].plot(x.cost_bps, x.sharpe, marker="o", label=n)
ax[0].plot([c for c in (0, 5, 10, 20, 30, 40, 50)], [ST.sharpe(hp[f"HEDGED_{c}"]) for c in (0, 5, 10, 20, 30, 40, 50)], "k--", marker="s", label=f"{sel} (holdout)")
ax[0].axhline(0, color="k", lw=.6); ax[0].set_xlabel("one-way cost, bps"); ax[0].set_title("Net hedged Sharpe vs cost"); ax[0].legend(fontsize=7)
be = tab["breakeven_bps"].sort_values(); ax[1].barh(be.index, be.values); ax[1].set_title("Break-even cost (bps) by candidate, dev"); save("res_12_cost_sensitivity")
# R15 null distributions
rng = np.random.default_rng(D["seeds"]["placebo"]); m0 = R.m0_index(st_dev); M = len(st_dev["sigs"]); sl = slice(m0, M - 1)
n_dev = bt.random_selection_null(st_dev["FWD"][sl], st_dev["RFP"][sl], st_dev["MP"][sl], st_dev["B"][sl], st_dev["valid"].loc[st_dev["sigs"][sl]].values, 2000, 18, 0.2, 10, rng)
mh = int(np.where(sigs == hd_dates[0])[0][0]); sh = slice(mh, len(sigs) - 1)
n_h = bt.random_selection_null(st["FWD"][sh], st["RFP"][sh], st["MP"][sh], st["B"][sh], st["valid"].loc[sigs[sh]].values, 2000, 18, 0.2, 10, rng)
J = json.load(open("results/dev/null_and_universe.json")); Hh = json.load(open("results/holdout/holdout_results.json"))["selected"]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
for a_, nn, s_act, t in ((ax[0], n_dev, J["random_null"]["actual_vs_null"][sel]["approx_sharpe"], "development OOS"), (ax[1], n_h, Hh["null_holdout"]["approx_sharpe"], "holdout")):
    a_.hist(nn.ravel(), bins=60, alpha=.5, density=True, label="single random strategy"); a_.hist(nn.max(1), bins=40, alpha=.6, density=True, label="max of 18 random")
    a_.axvline(s_act, color="r", lw=2, label=f"S01 = {s_act:.2f}"); a_.axvline(np.quantile(nn.max(1), .95), color="k", ls="--", label="95th pct of max-of-18"); a_.legend(fontsize=8); a_.set_title(f"Random-score placebo null, {t}"); a_.set_xlabel("net hedged Sharpe (10 bps)")
save("res_13_placebo_null")
# R16 robustness
g = pd.read_csv("results/dev/robustness_grid.csv"); gs = g[g.candidate == sel]
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
for a_, lag in zip(ax, (1, 2, 5)):
    sns.heatmap(gs[gs.lag == lag].pivot(index="size", columns="step", values="sharpe").loc[["tercile", "quintile", "decile"]], annot=True, fmt=".2f", cmap="RdYlGn", center=0, ax=a_, cbar=False); a_.set_title(f"S01 Sharpe, lag={lag}d (cols = rebalance every n months)")
save("res_14_robustness_grid")
wg = pd.read_csv("results/dev/window_grids_descriptive.csv"); fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
sns.heatmap(wg[wg.family == "momentum"].pivot(index="skip", columns="window", values="sharpe_net10"), annot=True, fmt=".2f", cmap="RdYlGn", center=0, ax=ax[0], cbar=False); ax[0].set_title("Momentum: formation window x skip (descriptive)")
sns.heatmap(wg[wg.family != "momentum"].pivot(index="family", columns="window", values="sharpe_net10"), annot=True, fmt=".2f", cmap="RdYlGn", center=0, ax=ax[1], cbar=False); ax[1].set_title("Vol/beta windows (descriptive)")
save("res_15_window_grids")
# R17 survivorship
ss = pd.read_csv("results/dev/survivorship_stress.csv"); con = pd.read_csv("results/dev/selected_stock_contributions.csv", index_col=0).iloc[:, 0]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
for n in [sel, "C4_ICW", "ML3_RF", "EW_UNIVERSE"]:
    x = ss[ss.candidate == n]; ax[0].plot(x.lam, x.sharpe30, marker="o", label=n)
ax[0].set_xlabel("drift-neutralisation lambda"); ax[0].set_ylabel("net hedged Sharpe @30bps"); ax[0].legend(); ax[0].set_title("Survivorship stress (note: EW universe barely moves -> level tilt not removed)")
c_ = con.sort_values(ascending=False); c_.head(12).plot.bar(ax=ax[1]); ax[1].set_title(f"S01 P&L contribution by stock (top-5 = {c_.head(5).sum()/c_.sum():.0%})")
save("res_16_survivorship")
# R18 multiple testing
mt = tab[["p_two", "p_holm", "p_bh"]].sort_values("p_two")
fig, ax = plt.subplots(figsize=(12, 4.2)); x = np.arange(len(mt)); ax.bar(x - .27, mt.p_two, .27, label="raw"); ax.bar(x, mt.p_bh, .27, label="BH"); ax.bar(x + .27, mt.p_holm, .27, label="Holm")
ax.axhline(.05, color="r", ls="--"); ax.set_xticks(x); ax.set_xticklabels(mt.index, rotation=75, fontsize=7); ax.legend(); ax.set_title("Multiple-testing correction across 18 candidates (primary test: dev OOS net hedged return vs zero)")
save("res_17_multiple_testing")
# R19 optimisation family
op = pd.read_csv("results/dev/period_returns_optimisers_LO_net10.csv", index_col=0, parse_dates=True); of = pd.read_csv("results/dev/optimisation_family.csv", index_col=0)
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2)); (1 + op).cumprod().plot(ax=ax[0]); ax[0].set_title("Optimiser family, long-only net 10bps (dev)")
of["sharpe_net10"].plot.bar(ax=ax[1]); ax[1].set_title("Net Sharpe (10 bps), dev"); save("res_18_optimisation_family")
# R20 regimes and sub-periods
r = tab.loc[sel]; fig, ax = plt.subplots(figsize=(8, 3.8))
vals = {k.replace("reg_", "").replace("_mean_ann", ""): r[k] for k in r.index if k.endswith("_mean_ann")}; vals["2012-13"] = r["sub_2012_13"]; vals["2014-18"] = r["sub_2014_18"]
pd.Series(vals).plot.bar(ax=ax, color="steelblue"); ax.axhline(0, color="k", lw=.6); ax.set_title("S01 net hedged annualised mean by regime / sub-period (dev; regimes classified ex-ante)"); save("res_19_regimes_subperiods")
print(len(os.listdir(FIG)), "figures")
