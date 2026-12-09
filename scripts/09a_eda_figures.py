"""09a_eda_figures.py -- Descriptive exploratory analysis of the cross-section (full 2009-2022 sample, descriptive only)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from scipy.cluster.hierarchy import linkage, leaves_list
from src.data import build_panel
sns.set_theme(style="whitegrid", context="notebook"); FIG = "figures"; os.makedirs(FIG, exist_ok=True)
P = build_panel()                                   # holdout lock now exists -> full sample (descriptive use only)
ret, ex, mkt, mex, nifty = P["ret"], P["excess"], P["mkt"], P["mkt_excess"], P["nifty"]
assert ret.index[-1] == pd.Timestamp("2022-12-30")
cols = ret.columns

# per-stock statistics table
rows = []
for c in cols:
    r = ret[c].dropna(); e = ex[c].dropna()
    m = mex.reindex(e.index)
    beta = np.cov(e, m)[0, 1] / m.var()
    eq = (1 + r).cumprod(); mdd = (eq / eq.cummax() - 1).min()
    rows.append(dict(stock=c, n=len(r), ann_ret=(1 + r).prod() ** (252 / len(r)) - 1, ann_vol=r.std() * np.sqrt(252), skew=stats.skew(r),
                     excess_kurt=stats.kurtosis(r), beta=beta, max_dd=mdd, ac1=r.autocorr(1), ac1_sq=(r ** 2).autocorr(1),
                     jb_p=stats.jarque_bera(r)[1], worst_day=r.min(), best_day=r.max(), q01=r.quantile(.01), q99=r.quantile(.99)))
pd.DataFrame(rows).set_index("stock").to_csv("results/eda_stock_statistics.csv")
S = pd.DataFrame(rows).set_index("stock")

# F01 correlation heatmap (clustered)
C = ret.corr(min_periods=250)
order = leaves_list(linkage(1 - C.fillna(0).values[np.triu_indices(len(C), 1)], "average"))
fig, ax = plt.subplots(figsize=(11, 9.5))
sns.heatmap(C.iloc[order, order], cmap="RdBu_r", center=0.3, vmin=0, vmax=1, ax=ax, square=True, cbar_kws=dict(shrink=.7), xticklabels=True, yticklabels=True)
ax.tick_params(labelsize=7); ax.set_title(f"Daily-return correlation, clustered (mean pairwise = {(C.values.sum()-len(C))/(len(C)*(len(C)-1)):.2f})\nPurpose: diversification limits and sector-like blocks in a 50-name universe")
plt.tight_layout(); plt.savefig(f"{FIG}/eda_01_correlation_heatmap.png", dpi=130); plt.close()

# F02 distributions
z = ((ret - ret.mean()) / ret.std()).stack()
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].hist(z.clip(-10, 10), bins=200, density=True, alpha=.7, label="pooled standardised stock returns")
xs = np.linspace(-10, 10, 400); ax[0].plot(xs, stats.norm.pdf(xs), "r", label="N(0,1)"); ax[0].set_yscale("log"); ax[0].set_ylim(1e-6, 1); ax[0].legend()
ax[0].set_title(f"Tail behaviour (pooled excess kurtosis {stats.kurtosis(z):.1f}, skew {stats.skew(z):.2f})")
sns.histplot(S["excess_kurt"], ax=ax[1], bins=20); ax[1].set_title("Excess kurtosis across stocks"); ax[1].set_xlabel("excess kurtosis")
plt.tight_layout(); plt.savefig(f"{FIG}/eda_02_return_distributions.png", dpi=130); plt.close()

# F03 rolling volatility
v = ret.rolling(63).std() * np.sqrt(252)
fig, ax = plt.subplots(figsize=(12, 4.2))
ax.fill_between(v.index, v.quantile(.1, axis=1), v.quantile(.9, axis=1), alpha=.25, label="stocks 10-90th pct")
ax.plot(v.median(axis=1), label="median stock"); ax.plot(mkt.rolling(63).std() * np.sqrt(252), "k", lw=1.2, label="NIFTY")
ax.axvline(pd.Timestamp("2019-01-01"), color="grey", ls="--"); ax.legend(); ax.set_title("Rolling 63-day annualised volatility (dashed = holdout start)")
plt.tight_layout(); plt.savefig(f"{FIG}/eda_03_rolling_volatility.png", dpi=130); plt.close()

# F04 rolling beta
cov = ex.rolling(252).cov(mex); beta = cov.div(mex.rolling(252).var(), axis=0)
fig, ax = plt.subplots(figsize=(12, 4.2))
ax.fill_between(beta.index, beta.quantile(.1, axis=1), beta.quantile(.9, axis=1), alpha=.25); ax.plot(beta.median(axis=1), label="median stock beta")
ax.axhline(1, color="k", lw=.8); ax.axvline(pd.Timestamp("2019-01-01"), color="grey", ls="--"); ax.legend()
ax.set_title("Rolling 252-day beta to NIFTY excess return (band = 10-90th pct)"); plt.tight_layout(); plt.savefig(f"{FIG}/eda_04_rolling_beta.png", dpi=130); plt.close()

# F05 cross-section
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
sc = ax[0].scatter(S["ann_vol"], S["ann_ret"], c=S["beta"], cmap="viridis", s=45)
for s_, r_ in S.iterrows():
    ax[0].annotate(s_, (r_["ann_vol"], r_["ann_ret"]), fontsize=6, alpha=.7)
plt.colorbar(sc, ax=ax[0], label="beta"); ax[0].set_xlabel("annualised vol"); ax[0].set_ylabel("annualised return (price)")
nf = (1 + mkt.fillna(0)).prod() ** (252 / len(mkt)) - 1; ax[0].axhline(nf, color="r", ls="--", lw=.8, label=f"NIFTY {nf:.1%}"); ax[0].legend()
ax[0].set_title("Cross-section of full-sample returns (survivor universe)")
g = (1 + ret.fillna(0)).cumprod(); ax[1].plot(g, lw=.6, alpha=.7); ax[1].set_yscale("log"); ax[1].plot(nifty / nifty.iloc[0], "k", lw=2)
ax[1].set_title("Growth of 1 (log): stocks vs NIFTY (black)"); plt.tight_layout(); plt.savefig(f"{FIG}/eda_05_cross_section.png", dpi=130); plt.close()

# F06 drawdowns
ew = ret.mean(axis=1).fillna(0)
def dd(x): e = (1 + x.fillna(0)).cumprod(); return e / e.cummax() - 1
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(dd(mkt), label="NIFTY"); ax.plot(dd(ew), label="EW universe (daily rebal.)"); ax.plot(dd(ret.median(axis=1)), lw=.7, label="median-stock return"); ax.legend()
ax.set_title("Drawdowns: market vs equal-weight universe"); plt.tight_layout(); plt.savefig(f"{FIG}/eda_06_drawdowns.png", dpi=130); plt.close()

# F07 autocorrelation
lags = range(1, 11)
ac = pd.DataFrame({l: ret.apply(lambda s: s.autocorr(l)) for l in lags}); ac2 = pd.DataFrame({l: (ret ** 2).apply(lambda s: s.autocorr(l)) for l in lags})
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for a_, d_, t in ((ax[0], ac, "returns"), (ax[1], ac2, "squared returns (vol clustering)")):
    a_.bar(list(lags), d_.mean(), yerr=d_.std() / np.sqrt(len(d_)), capsize=2); a_.axhline(1.96 / np.sqrt(len(ret)), color="r", ls="--"); a_.axhline(-1.96 / np.sqrt(len(ret)), color="r", ls="--")
    a_.set_title(f"Mean autocorrelation of {t}"); a_.set_xlabel("lag (days)")
plt.tight_layout(); plt.savefig(f"{FIG}/eda_07_autocorrelation.png", dpi=130); plt.close()
print(S[["ann_vol", "skew", "excess_kurt", "beta", "ac1"]].describe().round(3).loc[["mean", "min", "max"]].to_string())
