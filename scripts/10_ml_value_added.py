"""10_ml_value_added.py -- Registered ML decision rule (dev OOS): paired-bootstrap IC test vs best composite, Holm over 4 models, plus Sharpe check."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.prereg import load_design
D = load_design()
import numpy as np, pandas as pd
from src import statistics as ST, signals as SG, research as R
st, comps, aux = R.load_state(); cands = R.candidate_scores(st, comps)
tab = pd.read_csv("results/dev/candidate_table.csv", index_col=0)
m0 = R.m0_index(st); fwd = st["fwd"].iloc[m0:]
rng = np.random.default_rng(D["seeds"]["bootstrap"])
ic = {n: SG.quintile_ls_and_ic(cands[n], fwd)[1] for n in ["C1_ZEW", "C2_RANKAGG", "C3_VOLADJ", "C4_ICW"] + R.ML_IDS}
best = max(["C1_ZEW", "C2_RANKAGG", "C3_VOLADJ", "C4_ICW"], key=lambda n: ic[n].mean())
rows = []
for m in R.ML_IDS:
    r = ST.paired_boot_diff(ic[m].values, ic[best].values, stat="mean", rng=rng)
    rows.append(dict(model=m, mean_ic=ic[m].mean(), best_composite=best, best_composite_ic=ic[best].mean(), ic_diff=r["diff"], p_one=r["p_one"],
                     sharpe_model=tab.loc[m, "hedged_sr_10"], sharpe_best_composite=tab.loc[best, "hedged_sr_10"]))
t = pd.DataFrame(rows).set_index("model"); t["p_holm"] = ST.holm(t["p_one"].values)
t["adds_value"] = (t["p_holm"] <= 0.05) & (t["sharpe_model"] > t["sharpe_best_composite"])
t.to_csv("results/dev/ml_value_added.csv"); print(t.round(3).to_string())
print("best composite by dev OOS mean IC:", best, "| any ML adds value:", bool(t["adds_value"].any()))
