"""
05_dev_nulls_survivorship.py -- Pre-registered placebo tests and survivorship diagnostics (development phase).
  (i)   random-score selection null: 2000 draws x 18 random strategies -> null distribution of the max net hedged Sharpe
  (ii)  circular time-shift placebo (1000 draws, lag 3-24 months) per candidate
  (iii) universe tilt (EW universe vs NIFTY) and EW-universe hedged benchmark
  (iv)  drift-neutralisation stress lambda in {0, 0.5, 1}
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.prereg import load_design
D = load_design()
import numpy as np, pandas as pd
from src import backtest as bt, statistics as ST, research as R

t0 = time.time()
OUT = "results/dev"
st, comps, aux = R.load_state()
cands = R.candidate_scores(st, comps)
names = list(cands)
tab = pd.read_csv(f"{OUT}/candidate_table.csv", index_col=0)
rng = np.random.default_rng(D["seeds"]["placebo"])
m0 = R.m0_index(st); M = len(st["sigs"])
sl = slice(m0, M - 1)                                   # periods m0..M-2 (83)
FWD, RFP, MP, B = st["FWD"][sl], st["RFP"][sl], st["MP"][sl], st["B"][sl]
elig = st["valid"].loc[st["sigs"][sl]].values
cost = D["costs"]["baseline_bps_per_side"]

# --- (i) random-score selection null
pl = D["inference"]["placebo"]["random_score_selection_null"]
sr = bt.random_selection_null(FWD, RFP, MP, B, elig, pl["n_draws"], pl["strategies_per_draw"], 0.2, cost, rng)
max_sr = sr.max(1)
null = dict(single_mean=float(sr.mean()), single_p95=float(np.quantile(sr, .95)), single_p50=float(np.median(sr)),
            max18_p50=float(np.median(max_sr)), max18_p95=float(np.quantile(max_sr, .95)),
            max18_p99=float(np.quantile(max_sr, .99)))
print("random null done (%.0fs)" % (time.time() - t0), null)

# --- approximator Sharpe for each actual candidate (same period-level approximation as the null)
act = {}
for n in names:
    S = cands[n].loc[st["sigs"][sl]].values
    p = bt.approx_hedged(S, FWD, RFP, MP, B, 0.2, cost)
    act[n] = ST.sharpe(p[~np.isnan(p)])
act = pd.Series(act)
null["actual_vs_null"] = {n: dict(approx_sharpe=float(act[n]), engine_sharpe=float(tab.loc[n, "hedged_sr_10"]),
                                  pct_of_single_null=float((sr < act[n]).mean()),
                                  beats_max18_p95=bool(act[n] > null["max18_p95"])) for n in names}

# --- (ii) time-shift placebo
ts_cfg = D["inference"]["placebo"]["time_shift"]
lo, hi = ts_cfg["lag_months_range"]
shift_rows = []
for n in names:
    S = cands[n].loc[st["sigs"][sl]].values
    sh = []
    for _ in range(ts_cfg["n_draws"]):
        L = int(rng.integers(lo, hi + 1))
        p = bt.approx_hedged(np.roll(S, L, axis=0), FWD, RFP, MP, B, 0.2, cost)
        sh.append(ST.sharpe(p[~np.isnan(p)]))
    sh = np.array(sh)
    shift_rows.append(dict(candidate=n, actual_approx_sharpe=act[n], shift_mean=sh.mean(), shift_p95=np.quantile(sh, .95),
                           p_empirical=float((sh >= act[n]).mean())))
pd.DataFrame(shift_rows).to_csv(f"{OUT}/timeshift_placebo.csv", index=False)
print("time-shift done (%.0fs)" % (time.time() - t0))

# --- (iii) universe tilt and EW-universe hedged benchmark
uni_score = st["valid"].loc[st["sigs"]].astype(float).where(st["valid"].loc[st["sigs"]])
d_u, p_u, _ = R.run_engine(st, uni_score, frac=1.0)
rf_u = st["mk"].rf[st["mk"].cal.get_indexer(d_u.index)]
ew_price = d_u["LO_g"] + rf_u                              # gross price return of EW universe (monthly rebalanced)
ew_price.iloc[0] = 0.0
nif = pd.Series(st["mk"].mkt[st["mk"].cal.get_indexer(d_u.index)], index=d_u.index); nif.iloc[0] = 0.0
ann = lambda x: float((1 + x).prod() ** (252 / len(x)) - 1)
pr_uni = bt.period_returns(d_u, "HEDGED", 10, p_u)
uni = dict(ew_universe_ann=ann(ew_price), nifty_ann=ann(nif), tilt_ann=ann(ew_price) - ann(nif),
           ew_hedged_sharpe_net10=ST.sharpe(pr_uni), ew_hedged_ann_net10=float(pr_uni.mean() * 12),
           ew_hedged_nw=ST.nw_test(pr_uni.values, 3))
print("universe:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in uni.items() if k != 'ew_hedged_nw'})
pr_uni.to_csv(f"{OUT}/period_returns_EWuniverse_hedged_net10.csv")

# --- (iv) drift-neutralisation stress (evaluation returns only)
rows = []
for lam in D["survivorship"]["diagnostics"]["drift_neutralisation_stress"]["lambda"]:
    mkl = R.drift_neutral_market(st, lam) if lam > 0 else st["mk"]
    for n in names + ["EW_UNIVERSE"]:
        sc = cands[n] if n != "EW_UNIVERSE" else uni_score
        d_, p_, _ = R.run_engine(st, sc, frac=0.2 if n != "EW_UNIVERSE" else 1.0, mk=mkl)
        p10 = bt.period_returns(d_, "HEDGED", 10, p_); p30 = bt.period_returns(d_, "HEDGED", 30, p_)
        rows.append(dict(lam=lam, candidate=n, sharpe10=ST.sharpe(p10), sharpe30=ST.sharpe(p30),
                         ann30=p30.mean() * 12, nw_t10=ST.nw_test(p10.values, 3)["t"]))
pd.DataFrame(rows).to_csv(f"{OUT}/survivorship_stress.csv", index=False)
json.dump(dict(random_null=null, universe=uni), open(f"{OUT}/null_and_universe.json", "w"), indent=1, default=float)
print("stress done (%.0fs)" % (time.time() - t0))
