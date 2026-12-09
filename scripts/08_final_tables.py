"""08_final_tables.py -- Final research decision table (G1-G8), dashboard metrics, power context. Post-holdout, descriptive."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.prereg import load_design
D = load_design()
import numpy as np, pandas as pd
from scipy import stats
from src import backtest as bt, statistics as ST, research as R

gd = json.load(open("results/dev/gates_dev.json")); H = json.load(open("results/holdout/holdout_results.json"))
tab = pd.read_csv("results/dev/candidate_table.csv", index_col=0)
sel = json.load(open("results/dev_phase_complete.json"))["selected_strategy"]
g8 = H["selected"]["G8"]
crit = D["selection"]["gates_for_selected_strategy"]
interp = {
 "G1": "Passes against a zero benchmark. NOTE: the zero benchmark is NIFTY-hedged; a random top-quintile portfolio also earns a positive hedged return (median Sharpe 0.71) because of the universe tilt (EW universe beats NIFTY by 9.4% p.a.), so this gate is weak evidence of selection skill.",
 "G2": "Family-level test against zero; same caveat as G1.",
 "G3": "Deflation for 18 trials, but again relative to a zero-return null.",
 "G4": "Positive in both development sub-periods at 30 bps.",
 "G5": "Large in development; economic significance is conditional on the survivorship-biased universe.",
 "G6": "Passes, but the registered stress only removes stock-level drift dispersion; it cannot remove the universe level tilt (EW universe keeps Sharpe 1.7 at lambda=1). Weak test of the central bias.",
 "G7": "FAIL: the only gate that benchmarks against what random selection from this same universe achieves. S01 is not distinguishable from the best of 18 random strategies.",
 "G8": "FAIL: positive but not statistically distinguishable from zero at the registered threshold; signal IC and Sharpe decayed sharply out of sample.",
}
rows = []
for k in [f"G{i}" for i in range(1, 9)]:
    g = gd[k] if k != "G8" else g8
    rows.append(dict(gate=k, criterion=crit[k], result="PASS" if g["passed"] else "FAIL", evidence=g["evidence"], reading=interp[k]))
dt = pd.DataFrame(rows)
passed = dt.set_index("gate")["result"].eq("PASS")
if passed.all():
    verdict = "STATISTICALLY DEFENSIBLE, ECONOMICALLY MEANINGFUL ALPHA"
elif passed[["G4", "G5", "G6"]].all():
    verdict = "SUGGESTIVE BUT NOT DEFENSIBLE"
else:
    verdict = "NO EVIDENCE OF ALPHA"
dt.to_csv("results/final_decision_table.csv", index=False)

# power context: minimum detectable effect (annualised mean, 5% two-sided, 80% power) from realised monthly vol
def mde(vol_ann, n):
    return float((1.96 + 0.84) * vol_ann / np.sqrt(n / 12))
sdev = tab.loc[sel]
power = dict(dev_n=int(sdev["n_periods"]), dev_vol=float(sdev["hedged_vol"]), dev_mde_ann=mde(sdev["hedged_vol"], sdev["n_periods"]),
             hold_n=H["selected"]["n_periods"], hold_vol=H["selected"]["perf10"]["ann_vol"],
             hold_mde_ann=mde(H["selected"]["perf10"]["ann_vol"], H["selected"]["n_periods"]),
             hold_threshold_mean_for_p10=float(1.2816 * H["selected"]["perf10"]["ann_vol"] / np.sqrt(H["selected"]["n_periods"] / 12)))
# dashboard metrics: dev vs holdout
dev_daily, dev_per = pd.read_pickle("results/cache/selected_run.pkl")["daily"], pd.read_pickle("results/cache/selected_run.pkl")["per"]
hd_daily = pd.read_csv("results/holdout/selected_daily.csv", index_col=0, parse_dates=True)
hd_pr = pd.read_csv("results/holdout/selected_period_returns.csv", index_col=0, parse_dates=True)
def block(daily, pr10, pr30, label):
    nd = bt.net_daily(daily, "HEDGED", 10).iloc[1:]
    ps = ST.perf_summary(pr10, nd)
    q = np.quantile(nd, [0.05, 0.01])
    return dict(period=label, **{k: ps[k] for k in ("cagr", "sharpe", "sortino", "max_dd", "calmar", "hit_rate", "ann_vol")},
                var95_daily=-q[0], var99_daily=-q[1], es95_daily=-nd[nd <= q[0]].mean(), es99_daily=-nd[nd <= q[1]].mean(),
                turnover_2sided_pa=float((daily.tS + daily.tH).sum() / len(pr10) * 12), sharpe30=ST.sharpe(pr30), ann30=float(pr30.mean() * 12))
dev_pr10 = pd.read_csv("results/dev/period_returns_hedged_net10.csv", index_col=0)[sel]; dev_pr30 = pd.read_csv("results/dev/period_returns_hedged_net30.csv", index_col=0)[sel]
M = dict(selected=sel, verdict=verdict, power=power,
         dev=block(dev_daily, dev_pr10, dev_pr30, "dev OOS 2012-2018"),
         holdout=block(hd_daily, hd_pr["HEDGED_10"], hd_pr["HEDGED_30"], "holdout 2019-2022"))
M["dev"].update(dict(ic=float(tab.loc[sel, "ic_mean"]), ic_ir=float(tab.loc[sel, "ic_ir"]), ic_t=float(tab.loc[sel, "ic_nw_t"]), fm_t=float(tab.loc[sel, "fm_t"]),
                     beta=float(tab.loc[sel, "beta_mean"])))
M["holdout"].update(dict(ic=H["selected"]["ic_mean"], ic_t=H["selected"]["ic_nw"]["t"], beta=H["selected"]["beta_mean"]))
json.dump(M, open("results/final_summary.json", "w"), indent=1, default=float)
print(verdict); print(dt[["gate", "result", "evidence"]].to_string(index=False)); print(json.dumps(power, indent=1))
