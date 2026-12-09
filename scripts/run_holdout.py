"""
run_holdout.py -- ONE-SHOT evaluation on the locked 2019-2022 holdout.

Pre-conditions (all verified, else abort):
  * pre-registration hash intact
  * results/dev_phase_complete.json exists; every dev result file matches its recorded SHA-256
  * git tag `dev-frozen` exists and src/, scripts/00-07, config/ are unchanged since that tag
  * results/holdout/holdout_run.log does not exist (this script runs exactly once)
Evaluated set (pre-declared): selected strategy, NIFTY, EW universe, best dev optimiser.
Usage:  python scripts/run_holdout.py --dry-run     (pre-checks only; touches no holdout data)
        python scripts/run_holdout.py --execute
"""
import os, sys, json, hashlib, subprocess, datetime
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.prereg import load_design
D = load_design()
import numpy as np, pandas as pd

SELFTEST = "--selftest" in sys.argv
OUT = "results/_selftest" if SELFTEST else "results/holdout"
START = "2017-12-29" if SELFTEST else "2018-12-31"
LOG = "results/holdout/holdout_run.log"          # always the real log location
FREEZE = "results/dev_phase_complete.json"


def sha(f):
    return hashlib.sha256(open(f, "rb").read()).hexdigest()


def prechecks():
    if os.path.exists(LOG):
        sys.exit("ABORT: holdout already evaluated (log exists). The holdout may be run exactly once.")
    if not os.path.exists(FREEZE):
        sys.exit("ABORT: dev_phase_complete.json missing - development phase not frozen.")
    F = json.load(open(FREEZE))
    bad = [f for f, h in F["result_hashes"].items() if not os.path.exists(f) or sha(f) != h]
    if bad:
        sys.exit(f"ABORT: dev result files modified since freeze: {bad}")
    tag = subprocess.run(["git", "rev-parse", "dev-frozen"], capture_output=True, text=True)
    if tag.returncode != 0:
        sys.exit("ABORT: git tag dev-frozen missing.")
    diff = subprocess.run(["git", "diff", "--name-only", "dev-frozen", "--", "src", "config", "scripts/00_ingest_raw.py",
                           "scripts/01_data_audit.py", "scripts/02_build_state.py", "scripts/03_run_ml.py",
                           "scripts/04_dev_candidates.py", "scripts/05_dev_nulls_survivorship.py",
                           "scripts/06_dev_optimisation.py", "scripts/07_dev_select_gates.py", "scripts/run_holdout.py"],
                          capture_output=True, text=True).stdout.split()
    if diff:
        sys.exit(f"ABORT: code/config changed since dev-frozen: {diff}")
    return F


F = prechecks()
print("pre-checks passed. selected:", F["selected_strategy"], "| best dev optimiser:", F["best_dev_optimiser"])
if "--execute" not in sys.argv and not SELFTEST:
    print("dry run only (no holdout data touched)."); sys.exit(0)

# ------------------------------------------------------------------ point of no return
os.makedirs(OUT, exist_ok=True)
if not SELFTEST:
  open(LOG, "w").write(f"holdout run started {datetime.datetime.now(datetime.timezone.utc).isoformat()}\n"
                      f"dev-frozen commit {subprocess.run(['git','rev-parse','dev-frozen'],capture_output=True,text=True).stdout.strip()}\n"
                      f"selected={F['selected_strategy']} optimiser={F['best_dev_optimiser']}\n")
  open(".holdout_unlocked", "w").write("unlocked by run_holdout.py\n")

from src import backtest as bt, statistics as ST, signals as SG, features as FE, research as R, portfolio as PF
st = SG.build_state(lag=1)                       # full panel now (lock file present)
cal = st["mk"].cal
assert SELFTEST or cal[-1] == pd.Timestamp("2022-12-30")
assert not SELFTEST or cal[-1] == pd.Timestamp("2018-12-31"), "selftest must see dev data only"
sigs = st["sigs"]
hd = sigs[sigs >= pd.Timestamp(START)]
sel = F["selected_strategy"]
assert sel in FE.SIGNAL_IDS, "selected strategy must be rule-based (ML would need extra walk-forward chunks)"
rng = np.random.default_rng(D["seeds"]["bootstrap"])
res = {}
score = st["scores"][sel]
daily, per, ex = R.run_engine(st, score, dates=hd)
out = {}
for form in ("LO", "HEDGED", "LS"):
    for c in D["costs"]["scenarios_bps"]:
        p = bt.period_returns(daily, form, c, per)
        out[f"{form}_{c}"] = p
pd.DataFrame(out).to_csv(OUT + "/selected_period_returns.csv")
daily.to_csv(OUT + "/selected_daily.csv")
H = {c: out[f"HEDGED_{c}"] for c in (0, 10, 30)}
p30 = H[30]
nw30 = ST.nw_test(p30.values, 3); nw10 = ST.nw_test(H[10].values, 3)
nd = bt.net_daily(daily, "HEDGED", 10)
res["selected"] = dict(n_periods=len(p30), sharpe_g=ST.sharpe(H[0]), sharpe10=ST.sharpe(H[10]), sharpe30=ST.sharpe(p30),
                       ann10=float(H[10].mean() * 12), ann30=float(p30.mean() * 12), nw10=nw10, nw30=nw30,
                       sharpe10_ci=ST.sharpe_ci(H[10].values, rng=rng), perf10=ST.perf_summary(H[10], nd),
                       lo_sharpe10=ST.sharpe(out["LO_10"]), lo_ann10=float(out["LO_10"].mean() * 12),
                       ls_sharpe_gross=ST.sharpe(out["LS_0"]), turnover_2sided_pa=float((daily.tS + daily.tH).sum() / len(p30) * 12),
                       beta_mean=float(per["beta"].mean()))
res["selected"]["G8"] = dict(passed=bool(p30.mean() > 0 and nw30["p_one_pos"] <= 0.10),
                             evidence=f"net HEDGED mean@30bps={p30.mean()*12:.4f} p.a.; one-sided NW p={nw30['p_one_pos']:.4f} (n={len(p30)}); threshold p<=0.10")
# IC on holdout periods
fwd_h = st["fwd"].loc[per["signal"]]
ls, ic = SG.quintile_ls_and_ic(score.loc[per["signal"]], fwd_h)
res["selected"]["ic_mean"] = float(ic.mean()); res["selected"]["ic_nw"] = ST.nw_test(ic.values, 3)
# approximator Sharpe vs random-score null on the HOLDOUT periods (informative G7-analogue)
m0 = int(np.where(sigs == hd[0])[0][0]); M = len(sigs); sl = slice(m0, M - 1)
FWD, RFP, MP, B = st["FWD"][sl], st["RFP"][sl], st["MP"][sl], st["B"][sl]
elig = st["valid"].loc[sigs[sl]].values
sr_null = bt.random_selection_null(FWD, RFP, MP, B, elig, 2000, 18, 0.2, 10, np.random.default_rng(D["seeds"]["placebo"]))
a_sr = ST.sharpe(bt.approx_hedged(score.loc[sigs[sl]].values, FWD, RFP, MP, B, 0.2, 10))
res["selected"]["null_holdout"] = dict(approx_sharpe=float(a_sr), pct_of_single_random=float((sr_null < a_sr).mean()),
                                       max18_p95=float(np.quantile(sr_null.max(1), .95)), single_p50=float(np.median(sr_null)))
# drift-neutralised evaluation using DEV-sample means only
import dataclasses
r = st["panel"]["ret"]; mu = r[r.index <= pd.Timestamp("2018-12-31")].mean()
res["selected"]["stress"] = {}
for lam in (0.5, 1.0):
    adj = r - lam * (mu - mu.mean())
    mkl = dataclasses.replace(st["mk"], ret=np.nan_to_num(adj[st["mk"].cols].values, nan=0.0))
    d_, p_, _ = R.run_engine(st, score, dates=hd, mk=mkl)
    q = bt.period_returns(d_, "HEDGED", 30, p_)
    res["selected"]["stress"][str(lam)] = dict(sharpe30=ST.sharpe(q), ann30=float(q.mean() * 12))
# NIFTY and EW universe
nif = pd.Series((MP - RFP), index=sigs[sl]); res["NIFTY"] = dict(sharpe=ST.sharpe(nif), ann=float(nif.mean() * 12), vol=float(nif.std() * np.sqrt(12)))
uni_score = st["valid"].loc[sigs].astype(float).where(st["valid"].loc[sigs])
d_u, p_u, _ = R.run_engine(st, uni_score, frac=1.0, dates=hd)
ewH = bt.period_returns(d_u, "HEDGED", 10, p_u); ewL = bt.period_returns(d_u, "LO", 10, p_u)
res["EW_universe"] = dict(hedged_sharpe10=ST.sharpe(ewH), hedged_ann10=float(ewH.mean() * 12), lo_sharpe10=ST.sharpe(ewL), lo_ann10=float(ewL.mean() * 12))
exc = H[10].values - ewH.values
res["exploratory_E1_vs_EW_universe_hedged"] = dict(mean_ann=float(exc.mean() * 12), sharpe=ST.sharpe(exc), nw=ST.nw_test(exc, 3))
# best dev optimiser on holdout (+ EW, same code path)
opt_cfg = D["optimisation_family"]
Wd = PF.optimiser_weights(st, hd, opt_cfg, strategies=["EW", F["best_dev_optimiser"]])
orow = {}
for s, wdf in Wd.items():
    d_, p_, _ = R.run_engine(st, None, dates=hd, weights=wdf)
    q10 = bt.period_returns(d_, "LO", 10, p_); q30 = bt.period_returns(d_, "LO", 30, p_)
    orow[s] = dict(sharpe10=ST.sharpe(q10), sharpe30=ST.sharpe(q30), ann10=float(q10.mean() * 12), maxdd=ST.max_drawdown(bt.net_daily(d_, "LO", 10)))
    pd.Series(q10).to_csv(f"{OUT}/optimiser_{s}_LO_net10.csv")
res["optimisers"] = orow
o = F["best_dev_optimiser"]
res["optimiser_vs_EW_paired"] = ST.paired_boot_diff(pd.read_csv(f"{OUT}/optimiser_{o}_LO_net10.csv", index_col=0).iloc[:, 0].values,
                                                    pd.read_csv(OUT + "/optimiser_EW_LO_net10.csv", index_col=0).iloc[:, 0].values, stat="sharpe", rng=rng)
json.dump(res, open(OUT + "/holdout_results.json", "w"), indent=1, default=float)
if not SELFTEST:
    open(LOG, "a").write(f"holdout run finished {datetime.datetime.now(datetime.timezone.utc).isoformat()}\n")
print(json.dumps(res["selected"]["G8"], indent=1))
print("evaluation complete; results written to", OUT)
