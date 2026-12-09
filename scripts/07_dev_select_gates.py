"""
07_dev_select_gates.py -- Frozen scorecard -> selected strategy -> gates G1..G7 (G8 needs the holdout),
then risk, attribution, concentration and strategy variants for the selected strategy (development sample only).
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.prereg import load_design
D = load_design()
import numpy as np, pandas as pd
from src import backtest as bt, statistics as ST, research as R, portfolio as PF, features as F, risk as RK

OUT = "results/dev"
st, comps, aux = R.load_state()
cands = R.candidate_scores(st, comps)
tab = pd.read_csv(f"{OUT}/candidate_table.csv", index_col=0)
fam = json.load(open(f"{OUT}/family_inference.json"))
nul = json.load(open(f"{OUT}/null_and_universe.json"))
stress = pd.read_csv(f"{OUT}/survivorship_stress.csv")
w = D["selection"]["scorecard_weights"]
rng = np.random.default_rng(D["seeds"]["bootstrap"])

# ---------------------------------------------------------------- scorecard (frozen weights)
pr = lambda s, hb=True: R.percentile_rank(s, hb)
sc = pd.DataFrame(index=tab.index)
sc["sharpe"] = pr(tab["hedged_sr_10"])
sc["stability"] = 0.5 * pr(tab["roll36_pos_share"]) + 0.5 * pr(tab["ic_pos_share"])
sc["drawdown"] = pr(tab["maxdd10"])
sc["significance"] = pr(tab["dsr_keff"])
sc["breakeven"] = pr(tab["breakeven_bps"])
sc["param_rob"] = pr(tab["param_robustness"])
wts = dict(sharpe=w["net_hedged_sharpe_10bps"], stability=w["stability"], drawdown=w["max_drawdown"],
           significance=w["deflated_sharpe_prob"], breakeven=w["breakeven_cost_bps"], param_rob=w["parameter_robustness"])
sc["score"] = sum(sc[k] * v for k, v in wts.items())
sc["turnover"] = tab["turn_stock_2sided_pa"]
sc = sc.sort_values(["score", "turnover"], ascending=[False, True])
sc.to_csv(f"{OUT}/scorecard.csv")
sel = sc.index[0]
print("SCORECARD TOP 5:\n", sc.head(5).round(3).to_string())
print("SELECTED:", sel)

# ---------------------------------------------------------------- gates (selected strategy)
daily, per, ex = R.run_engine(st, cands[sel])
P = {c: bt.period_returns(daily, "HEDGED", c, per) for c in (10, 30)}
P30 = P[30]
sub = R.subperiod_masks(per)
a = tab.loc[sel]
st30 = stress[(stress.candidate == sel)].set_index("lam")
G = {}
G["G1"] = dict(passed=bool(a["p_holm"] <= 0.05 and a["hedged_ann_net10"] > 0),
               evidence=f"NW t={a['nw_t']:.2f}, raw p={a['p_two']:.4f}, Holm-adj p={a['p_holm']:.4f} (K=18)")
G["G2"] = dict(passed=bool(fam["reality_check"]["p"] <= 0.10),
               evidence=f"White Reality Check p={fam['reality_check']['p']:.4f} (family-level; best-in-sample candidate index {fam['reality_check']['best']})")
G["G3"] = dict(passed=bool(a["dsr_keff"] >= 0.95),
               evidence=f"DSR prob={a['dsr_keff']:.3f} (K_eff={fam['K_eff']:.1f}); with K=18: {a['dsr_K18']:.3f}")
s30 = ST.sharpe(P30); m1, m2 = P30[sub["2012-2013"]].mean() * 12, P30[sub["2014-2018"]].mean() * 12
G["G4"] = dict(passed=bool(s30 > 0 and m1 > 0 and m2 > 0),
               evidence=f"net Sharpe@30bps={s30:.2f}; ann. mean 2012-13={m1:.3f}, 2014-18={m2:.3f}")
G["G5"] = dict(passed=bool(P30.mean() * 12 >= 0.02 and s30 >= 0.4),
               evidence=f"net ann. mean@30bps={P30.mean()*12:.3f} (>=0.02), Sharpe={s30:.2f} (>=0.4)")
G["G6"] = dict(passed=bool(st30.loc[0.5, "sharpe30"] > 0 and st30.loc[0.5, "ann30"] >= 0.01),
               evidence=f"lambda=0.5: Sharpe@30bps={st30.loc[0.5,'sharpe30']:.2f}, ann. mean={st30.loc[0.5,'ann30']:.3f}; "
                        f"lambda=1: {st30.loc[1.0,'sharpe30']:.2f}. NOTE: stress removes stock-level drift dispersion, NOT the universe level tilt")
n95 = nul["random_null"]["max18_p95"]; asr = nul["random_null"]["actual_vs_null"][sel]["approx_sharpe"]
G["G7"] = dict(passed=bool(asr > n95),
               evidence=f"approximator net hedged Sharpe={asr:.2f} vs 95th pct of max-of-18 random null={n95:.2f} (single random strategy median {nul['random_null']['single_p50']:.2f})")
G["G8"] = dict(passed=None, evidence="holdout not yet evaluated (one-shot, after freeze)")
json.dump(G, open(f"{OUT}/gates_dev.json", "w"), indent=1)
for k, v in G.items():
    print(k, v["passed"], "|", v["evidence"])

# ---------------------------------------------------------------- concentration & survivorship diagnostics
contrib = pd.Series(ex["contrib"].sum(0), index=st["cols"])
late = ["SBILIFE", "HDFCLIFE", "LTIM", "COAL", "NEST"]
tot = contrib.sum(); top5 = contrib.sort_values(ascending=False).index[:5].tolist()
conc = dict(top5_names=top5, top5_share=float(contrib[top5].sum() / tot), late_listed_share=float(contrib[late].sum() / tot),
            n_names_held_ever=int((contrib != 0).sum()))
d2, p2, _ = R.run_engine(st, cands[sel], exclude=top5)
pl = bt.period_returns(d2, "HEDGED", 10, p2)
conc["leave_top5_out_sharpe10"] = ST.sharpe(pl); conc["leave_top5_out_ann10"] = float(pl.mean() * 12)
d3, p3, _ = R.run_engine(st, cands[sel], exclude=late)
pl3 = bt.period_returns(d3, "HEDGED", 10, p3); conc["exclude_late_listed_sharpe10"] = ST.sharpe(pl3)
uni = pd.read_csv(f"{OUT}/period_returns_EWuniverse_hedged_net10.csv", index_col=0).iloc[:, 0]
excess_vs_uni = P[10].values - uni.values
conc["exploratory_E1_excess_vs_EW_universe_hedged"] = dict(mean_ann=float(excess_vs_uni.mean() * 12),
        sharpe=ST.sharpe(excess_vs_uni), nw=ST.nw_test(excess_vs_uni, 3),
        note="EXPLORATORY, post-hoc, not part of the registered decision rules")
contrib.sort_values(ascending=False).to_csv(f"{OUT}/selected_stock_contributions.csv")
json.dump(conc, open(f"{OUT}/selected_concentration.json", "w"), indent=1, default=float)

# ---------------------------------------------------------------- risk model
nd = {f: bt.net_daily(daily, f, 10) for f in ("LO", "HEDGED")}
risk = RK.risk_report(nd, st, daily, per, ex)
json.dump(risk["summary"], open(f"{OUT}/selected_risk_summary.json", "w"), indent=1, default=float)
risk["rolling"].to_csv(f"{OUT}/selected_rolling_risk.csv")
risk["risk_contrib"].to_csv(f"{OUT}/selected_risk_contributions.csv")
risk["corr_regime"].to_csv(f"{OUT}/corr_regime.csv")

# ---------------------------------------------------------------- attribution (NIFTY and MF; MF-flag-excluded variant)
at = RK.attribution(st, aux, per, daily, sel)
json.dump(at, open(f"{OUT}/selected_attribution.json", "w"), indent=1, default=float)

# ---------------------------------------------------------------- practical variants of the selected strategy
zs = F.cs_zscore(cands[sel]).clip(lower=0)
wsig = zs.div(zs.sum(axis=1), axis=0)
wsig = wsig.apply(lambda r: pd.Series(PF.cap_and_redistribute(r.fillna(0).values, 0.12), index=r.index), axis=1)
d4, p4, ex4 = R.run_engine(st, None, weights=wsig.loc[R.dev_dates(st)])
var = {}
for nm, (dd, pp) in {"EW_topk": (daily, per), "SIGNAL_WEIGHTED": (d4, p4)}.items():
    for form in ("LO", "HEDGED"):
        r10 = bt.period_returns(dd, form, 10, pp); r30 = bt.period_returns(dd, form, 30, pp)
        var[f"{nm}_{form}"] = dict(sharpe10=ST.sharpe(r10), sharpe30=ST.sharpe(r30), ann10=float(r10.mean() * 12),
                                   maxdd=ST.max_drawdown(bt.net_daily(dd, form, 10)))
vt = RK.vol_target(daily, per, D["optimisation_family"]["vol_target"], 10)
var["VOL_TARGET_HEDGED"] = vt
json.dump(var, open(f"{OUT}/selected_variants.json", "w"), indent=1, default=float)
pd.to_pickle(dict(selected=sel, daily=daily, per=per), "results/cache/selected_run.pkl")
print("done")
