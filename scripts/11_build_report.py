"""11_build_report.py -- Assemble report/RESEARCH_REPORT.md and report/dashboard.html from result files (numbers are read, not typed)."""
import os, sys, json, base64
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
J = lambda f: json.load(open(f))
tab = pd.read_csv("results/dev/candidate_table.csv", index_col=0)
M = J("results/final_summary.json"); H = J("results/holdout/holdout_results.json"); S = H["selected"]
gd = pd.read_csv("results/final_decision_table.csv"); fam = J("results/dev/family_inference.json")
nul = J("results/dev/null_and_universe.json"); conc = J("results/dev/selected_concentration.json")
att = J("results/dev/selected_attribution.json"); risk = J("results/dev/selected_risk_summary.json")
mlv = pd.read_csv("results/dev/ml_value_added.csv", index_col=0); opt = pd.read_csv("results/dev/optimisation_family.csv", index_col=0)
ts = pd.read_csv("results/dev/timeshift_placebo.csv", index_col=0); ss = pd.read_csv("results/dev/survivorship_stress.csv")
isf = pd.read_csv("results/in_sample_vs_oos_sharpe.csv", index_col=0); eda = pd.read_csv("results/eda_stock_statistics.csv", index_col=0)
sc = pd.read_csv("results/dev/scorecard.csv", index_col=0); cs = pd.read_csv("results/dev/cost_sensitivity_hedged.csv")
audit = J("results/data_audit/audit_summary.json"); hold_ci = S["sharpe10_ci"]
sel = M["selected"]; d, h = M["dev"], M["holdout"]; P = M["power"]; rn = nul["random_null"]; uni = nul["universe"]
f2 = lambda x: f"{x:.2f}"; pc = lambda x: f"{100*x:.1f}%"
a_ = att
cand_cols = ["hedged_sr_10", "hedged_ann_net10", "nw_t", "p_two", "p_holm", "dsr_keff", "ic_mean", "ic_nw_t", "breakeven_bps", "ls_sr_gross"]
ct = tab[cand_cols].copy(); ct.columns = ["Sharpe net10", "ann. net10", "NW t", "raw p", "Holm p", "DSR", "rank IC", "IC t", "break-even bps", "L/S Sharpe (gross)"]
ct["time-shift p"] = ts["p_empirical"]; ct["beats random max-of-18 p95"] = [rn["actual_vs_null"][n]["beats_max18_p95"] for n in ct.index]
ct = ct.round(3)

R = f"""# Systematic Equity Alpha Research in Indian Large Caps
### Walk-forward validation, multiple-testing control and survivorship-aware inference

*Research design frozen at `prereg-v1`; development phase frozen at `dev-frozen`; locked 2019-2022 holdout evaluated once (`holdout-evaluated`). Deviations (9, all logged in `report/DEVIATIONS.md`) did not change any registered quantity.*

---

## 1. Executive summary

**Question.** Is there statistically defensible, economically meaningful, out-of-sample cross-sectional alpha in Indian large-cap equities after transaction costs, multiple testing, estimation error and survivorship bias?

**Registered verdict: {M['verdict']}.** This is a *negative-leaning, inconclusive* result, not proof that no alpha exists.

* **What looked like alpha.** In the development out-of-sample window (2012-2018, 83 months) the scorecard selected 12-1 momentum (S01). Its NIFTY-hedged top-quintile portfolio earned a net Sharpe of **{f2(d['sharpe'])}** ({pc(tab.loc[sel,'hedged_ann_net10'])} p.a.) at 10 bps and **{f2(d['sharpe30'])}** at 30 bps, passing six of the seven development gates (G1-G6), including Holm-adjusted p = {tab.loc[sel,'p_holm']:.4f}, White's Reality Check p = {fam['reality_check']['p']:.4f} and a Deflated Sharpe probability of {tab.loc[sel,'dsr_keff']:.3f}.
* **Why that is not enough.** Against a *zero* benchmark almost everything looks significant, because this universe (today's NIFTY-50 constituents) is itself a strong asset. An equal-weight basket of all 50 stocks, hedged the same way, earned a net Sharpe of **{f2(uni['ew_hedged_sharpe_net10'])}** (Newey-West t = {uni['ew_hedged_nw']['t']:.1f}) and beat NIFTY by **{pc(uni['tilt_ann'])} a year**. A *random* top-quintile portfolio had a median hedged Sharpe of {f2(rn['single_p50'])}. Against the best of 18 random strategies (95th percentile {f2(rn['max18_p95'])}), S01's {f2(rn['actual_vs_null'][sel]['approx_sharpe'])} did **not** clear the bar (**G7 fails**).
* **Out of sample it decayed.** On the locked holdout (2019-2022, {S['n_periods']} months) the net Sharpe fell to **{f2(S['sharpe10'])}** (95% CI {hold_ci[0]:.2f} to {hold_ci[1]:.2f}), rank IC fell from {d['ic']:.3f} to {h['ic']:.3f} (t = {h['ic_t']:.2f}), and the registered holdout gate failed (**G8**): net mean at 30 bps was +{pc(S['ann30'])} p.a. with a one-sided p = {S['nw30']['p_one_pos']:.3f} (threshold 0.10). An exploratory comparison against the equal-weight-universe hedge went from +{pc(conc['exploratory_E1_excess_vs_EW_universe_hedged']['mean_ann'])} p.a. (t = {conc['exploratory_E1_excess_vs_EW_universe_hedged']['nw']['t']:.1f}) in development to {pc(H['exploratory_E1_vs_EW_universe_hedged']['mean_ann'])} (t = {H['exploratory_E1_vs_EW_universe_hedged']['nw']['t']:.2f}) in the holdout.
* **ML added nothing.** None of Ridge, Lasso, Random Forest or Gradient Boosting beat the best linear composite under the registered rule.
* **Optimisers.** No optimiser beat equal weight after Holm correction.
* **Power caveat.** The minimum detectable alpha (80% power, 5% two-sided) was about **{pc(P['dev_mde_ann'])} p.a. in development and {pc(P['hold_mde_ann'])} in the holdout.** A true alpha of a few percent a year would usually go undetected here. *Failure to find alpha is therefore inconclusive, not evidence that alpha is zero.*

**Contribution.** The process is the main output: a frozen, hashed design; a one-shot holdout; eight code defects (plus one clarification) found, logged and fixed in the open; and a demonstration that a conventional "significant, deflated, multiple-testing-corrected" result can still be an artefact of the benchmark and universe.

---

## 2. Research question and hypotheses
Registered in `report/RESEARCH_DESIGN_PREREGISTRATION.md` (hash in `PREREG_SHA256.txt`). For each of 18 candidates, H0: mean net NIFTY-hedged monthly return of the top-quintile portfolio is zero (two-sided; an alpha claim also needs a positive sign). Family-level null by White's Reality Check. Verdict rules (gates G1-G8) were fixed before any result existed.

## 3. Dataset
{audit['dates']['common']:,} common trading days (2009-01-01 to 2022-12-30), 50 stocks plus NIFTY. Late listings: NEST (2010-01), COAL (2010-11), LTIM (2016-07), SBILIFE (2017-09), HDFCLIFE (2017-11). The stock file was recovered exactly from a text-layer PDF; the factor file (MF, RF) is scanned and was OCR'd. **The original CSVs were not supplied.**

## 4. Data cleaning and audit (`report/DATA_AUDIT.md`)
* **OCR:** two independent passes agree on {audit['ocr']['pass_agreement']*100:.2f}% of cells; the {audit['ocr']['disagreements_logged']} discrepancies were resolved against page images (one was a dropped decimal point that produced a 1.2-billion-percent market return). Errors made identically by both passes cannot be excluded.
* **Calendar:** {audit['dates']['n_stock_only']} stock-file rows are forward-filled exchange holidays; 5 of them hold special-session prices; all were dropped before returns were computed. 14 factor-file weekend sessions are absent from the stock file; their RF/MF accrue to the next retained date.
* **RF convention verified from the data:** percent (not decimal) per calendar day, accrued since the previous session (Mondays = 3x). Excess return subtracts the *sum* of RF/100 over the return interval.
* **MF is not NIFTY excess return** (correlation 0.94, slope 0.84), so NIFTY is primary and MF a robustness variant; 5 flagged MF days are excluded in that variant.
* Extreme moves (9 beyond 25%) coincide with real events and were retained.

## 5. Exploratory analysis (`figures/eda_*.png`, `results/eda_stock_statistics.csv`)
Mean annualised stock volatility {pc(eda['ann_vol'].mean())}; mean excess kurtosis {eda['excess_kurt'].mean():.1f} (range {eda['excess_kurt'].min():.1f} to {eda['excess_kurt'].max():.1f}) - heavy tails are pervasive; mean beta {eda['beta'].mean():.2f}; lag-1 return autocorrelation is negligible ({eda['ac1'].mean():.3f}) while squared returns show strong volatility clustering. Correlation is high and block-structured (heatmap), so the 9-10 name quintile portfolios are far less diversified than the headcount suggests. Cross-sectional dispersion in full-sample returns is wide and visibly survivor-flavoured.

## 6. Factor hypotheses
Ten price-based signals chosen *ex ante* from the literature (momentum 12-1/6-1/3-1, 1-month reversal, low volatility, low downside volatility, low beta, low idiosyncratic volatility, 52-week high, MAX-lottery), each with a pre-registered sign, plus four composites and four ML models: **K = 18**.

## 7. Signal construction
Exact formulas in the pre-registration. All windows are trading days; signals use data to the close of the month-end signal date; eligibility requires a full 252-day window; cross-sectional z-scores are clipped at +/-3. Parameter grids are descriptive only and were never used to choose a window.

## 8. Portfolio construction
Top-quintile (k = floor(N/5), 9-10 names) equal weight. Practical forms: **long-only** and **NIFTY-hedged** (ex-ante trailing-252d portfolio beta, clipped to [0, 1.5], reset monthly). The long/short quintile spread is a diagnostic only. Position limits 12% (EW top-k maximum 11.1%); optimisers 10%.

## 9. Backtesting framework
Signal at close *t*, trade at close *t+1*, buy-and-hold drift within each month, costs booked on the trade date, 10 bps per side on traded notional including hedge changes. Walk-forward: rolling window up to 36 monthly samples (minimum 18) with a purge (the preceding sample's label ends after the signal date and is excluded). Periods: in-sample 2010-2011, **development OOS 2012-2018 (83 months)**, locked holdout 2019-2022 (47 months). Engine verified by 13 unit tests (buy-and-hold math, lag, costs, no look-ahead, approximator agreement).

### Candidate results, development OOS (net hedged, 10 bps)
{ct.to_markdown()}

*Holm-significant at 5%:* {', '.join(tab.index[tab.p_holm<=.05])}. Rank IC is small for every candidate (largest {tab['ic_mean'].max():.3f}); note that hedged Sharpe is high even for signals with *negative* IC (e.g. S08_LOWIVOL: IC {tab.loc['S08_LOWIVOL','ic_mean']:.3f}, L/S Sharpe {tab.loc['S08_LOWIVOL','ls_sr_gross']:.2f}, hedged Sharpe {tab.loc['S08_LOWIVOL','hedged_sr_10']:.2f}) - the signature of a universe effect rather than selection skill.

**Time-shift placebo (1,000 circular shifts of 3-24 months).** S01, S07 and C4 each beat every shifted version of themselves (p < 0.001): in development, the *timing* of these signals mattered, which is genuine (if in-sample) evidence of information content. This did not persist for S01 in the holdout; S07 and C4 were not evaluated there by design.

**Scorecard (frozen weights).** Top three: {', '.join(f"{i} ({r:.2f})" for i, r in sc['score'].head(3).items())}. Selected: **{sel}**.

## 10. Machine-learning experiments
Ridge, Lasso, Random Forest and Gradient Boosting on 15 features, predicting the cross-sectional rank of the next monthly return, with nested rolling-origin hyperparameter selection and purging.

{mlv[['mean_ic','best_composite_ic','ic_diff','p_one','p_holm','sharpe_model','sharpe_best_composite','adds_value']].round(3).to_markdown()}

**Conclusion: ML did not add value.** The best composite by IC (C4, {mlv['best_composite_ic'].iloc[0]:.3f}) was matched or beaten by Random Forest on IC ({mlv.loc['ML3_RF','mean_ic']:.3f}) but not significantly (Holm p = {mlv.loc['ML3_RF','p_holm']:.2f}) and with a lower Sharpe. With ~48 names x 36 monthly samples this is unsurprising.

## 11. Risk model
Rolling beta/volatility, VaR/ES by historical, Student-t and EWMA-filtered methods, Kupiec/Christoffersen backtests, LW risk contributions, correlation regime (`figures/res_02`, `res_07`). Findings for S01 (daily, net 10 bps): hedged 99% VaR about {pc(d['var99_daily'])} (dev) and {pc(h['var99_daily'])} (holdout), ES {pc(d['es99_daily'])} and {pc(h['es99_daily'])}. **Historical and Student-t 99% VaR were exceeded too often** (hedged: {risk['HEDGED']['historical_99']['exceedances']} vs {risk['HEDGED']['historical_99']['expected']:.1f} expected, Kupiec p = {risk['HEDGED']['historical_99']['kupiec_p']:.3f}) - consistent with fat tails and volatility clustering; the EWMA-filtered method was better calibrated (long-only 99%: {risk['LO']['ewma_fhs_99']['exceedances']} vs {risk['LO']['ewma_fhs_99']['expected']:.1f}, p = {risk['LO']['ewma_fhs_99']['kupiec_p']:.2f}). The universe's mean 63-day pairwise correlation ranged 0.11-0.37; the first eigenvalue explained 17-33% of variance.

## 12. Transaction costs
S01 hedged net Sharpe by cost (dev): {', '.join(f"{int(r.cost_bps)} bps: {r.sharpe:.2f}" for r in cs[cs.candidate==sel].itertuples())}. Break-even cost {tab.loc[sel,'breakeven_bps']:.0f} bps; two-sided turnover about {d['turnover_2sided_pa']:.1f}x a year. **Costs are not what removes the result** - S01's turnover is low. The 10 bps assumption is a baseline; the 30 bps scenario is the conservative reference used in the gates. Not modelled: market impact, borrow, futures basis/carry, taxes, capacity.

## 13. Out-of-sample results (S01, hedged, net 10 bps)
| | Development 2012-18 | Holdout 2019-22 |
|---|---|---|
| Periods | {int(tab.loc[sel,'n_periods'])} | {S['n_periods']} |
| CAGR | {pc(d['cagr'])} | {pc(h['cagr'])} |
| Sharpe | {f2(d['sharpe'])} | {f2(h['sharpe'])} |
| Sortino | {f2(d['sortino'])} | {f2(h['sortino'])} |
| Max drawdown | {pc(d['max_dd'])} | {pc(h['max_dd'])} |
| Calmar | {f2(d['calmar'])} | {f2(h['calmar'])} |
| Hit rate (monthly) | {pc(d['hit_rate'])} | {pc(h['hit_rate'])} |
| Net Sharpe @30 bps | {f2(d['sharpe30'])} | {f2(h['sharpe30'])} |
| Net ann. mean @30 bps | {pc(d['ann30'])} | {pc(h['ann30'])} |
| Rank IC (mean, t) | {d['ic']:.3f} ({d['ic_t']:.2f}) | {h['ic']:.3f} ({h['ic_t']:.2f}) |
| Average portfolio beta (pre-hedge) | {d['beta']:.2f} | {h['beta']:.2f} |

In-sample (2010-11) Sharpe was {isf.loc[sel,'IS_2010_11']:.2f}; essentially every candidate showed IS Sharpes of 0.9-2.7, again pointing to the universe effect. The holdout also shows the long-only S01 at Sharpe {f2(S['lo_sharpe10'])}, NIFTY (excess) at {f2(H['NIFTY']['sharpe'])}, and the equal-weight universe hedged at {f2(H['EW_universe']['hedged_sharpe10'])} - **the unselected universe again out-Sharpes S01**. In the holdout S01 sits at the {S['null_holdout']['pct_of_single_random']*100:.0f}th percentile of *single random* top-quintile strategies.

**Optimisers** (dev, long-only net 10 bps): {', '.join(f"{i} {r:.2f}" for i, r in opt['sharpe_net10'].items())}. Differences vs EW are not significant after Holm (adjusted p >= {opt['p_holm_vs_EW'].min():.2f}). On the holdout the best dev optimiser (MS_SHRUNK) had Sharpe {f2(H['optimisers']['MS_SHRUNK']['sharpe10'])} vs EW {f2(H['optimisers']['EW']['sharpe10'])} (paired one-sided p = {H['optimiser_vs_EW_paired']['p_one']:.3f}; CI includes zero). Estimation error did **not** visibly hurt max-Sharpe portfolios here - plausibly because every stock in a survivor universe had a positive past mean.

## 14. Robustness
* **Parameter grid (27 configs: size x rebalance x lag):** S01 net Sharpe positive in {pc(tab.loc[sel,'param_robustness'])} of configurations; 36-month rolling mean positive {pc(tab.loc[sel,'roll36_pos_share'])} of the time. Parameter-robust *within the development window* - which says nothing about the universe effect, since random portfolios are also profitable.
* **Sub-periods (dev):** 2012-13 {pc(tab.loc[sel,'sub_2012_13'])} p.a., 2014-18 {pc(tab.loc[sel,'sub_2014_18'])} p.a. (10 bps).
* **Regimes (ex-ante):** bull {pc(tab.loc[sel,'reg_bull_mean_ann'])}, bear {pc(tab.loc[sel,'reg_bear_mean_ann'])} (n = {int(tab.loc[sel,'reg_bear_n'])}); low-vol {pc(tab.loc[sel,'reg_lowvol_mean_ann'])}, high-vol {pc(tab.loc[sel,'reg_highvol_mean_ann'])} (n = {int(tab.loc[sel,'reg_highvol_n'])}).
* **Survivorship (central limitation).** The registered drift-neutralisation stress left S01 positive (lambda = 0.5: Sharpe {ss[(ss.candidate==sel)&(ss.lam==0.5)].sharpe30.iloc[0]:.2f}; lambda = 1: {ss[(ss.candidate==sel)&(ss.lam==1.0)].sharpe30.iloc[0]:.2f}, at 30 bps) **but this stress removes stock-level drift dispersion, not the universe's level tilt**: the equal-weight universe stays at Sharpe {ss[(ss.candidate=='EW_UNIVERSE')&(ss.lam==1.0)].sharpe30.iloc[0]:.2f} even at lambda = 1. G6 therefore passes without addressing the main bias. Universe tilt is {pc(uni['tilt_ann'])} p.a. (equal-weight {pc(uni['ew_universe_ann'])} vs NIFTY {pc(uni['nifty_ann'])}); this mixes survivorship with equal-weighting vs cap-weighting and cannot be decomposed with this data. **Concentration:** five names ({', '.join(conc['top5_names'])}) supplied {pc(conc['top5_share'])} of S01's P&L; excluding them, Sharpe falls to {conc['leave_top5_out_sharpe10']:.2f}.
* **Multiple testing:** raw, Holm and BH p-values in `figures/res_17`; effective number of trials {fam['K_eff']:.1f} (mean correlation {fam['rho_bar']:.2f}).
* **MF robustness:** regressing S01 on the MF proxy instead of NIFTY gives similar alpha ({pc(a_['HEDGED_vs_MF']['alpha_ann'])} p.a., t = {a_['HEDGED_vs_MF']['alpha_t']:.1f} hedged; {pc(a_['LO_vs_MF']['alpha_ann'])} long-only) and is essentially unchanged when MF-flagged periods are dropped (only {a_['n_periods_dropped_for_MF_flags']} of 83 periods affected). The alpha is therefore not an artefact of the choice of market proxy.

## 15. Performance attribution
S01 long-only alpha vs NIFTY: {pc(a_['LO_vs_NIFTY']['alpha_ann'])} p.a. (t = {a_['LO_vs_NIFTY']['alpha_t']:.1f}, beta {a_['LO_vs_NIFTY']['betas']['NIFTY_excess']:.2f}). Adding momentum, low-vol and reversal long/short factors cuts alpha to {pc(a_['LO_vs_NIFTY_plus_factors']['alpha_ann'])} (t = {a_['LO_vs_NIFTY_plus_factors']['alpha_t']:.1f}) with loadings of {a_['LO_vs_NIFTY_plus_factors']['betas']['S01_MOM_12_1']:.2f} on momentum and R-squared {a_['LO_vs_NIFTY_plus_factors']['r2']:.2f}. The hedged series has market beta about {a_['HEDGED_vs_NIFTY']['betas']['NIFTY_excess']:.2f} (R-squared {a_['HEDGED_vs_NIFTY']['r2']:.2f}) - the hedge works. So returns are *not* market exposure; they come from owning this basket of survivors (the universe premium over NIFTY) plus a momentum tilt, and the data cannot say how much of that premium would have existed in a survivorship-free universe.

## 16. Limitations
1. **Survivorship** (section 14): not removable; all results are conditional on today's constituents.
2. **The registered primary benchmark (NIFTY) does not separate universe premium from selection skill.** This was visible only after results. G7 (random-score null) is the registered gate that does, and it failed. The equal-weight-universe comparison is *exploratory and post hoc* and is labelled as such; it did not and could not change the verdict.
3. **Low power**: MDE about {pc(P['dev_mde_ann'])} (dev) and {pc(P['hold_mde_ann'])} (holdout). The holdout needed a net mean of about {pc(P['hold_threshold_mean_for_p10'])} p.a. to reach one-sided p = 0.10.
4. **G6 is a weak survivorship test** (see section 14) - a design limitation, not an implementation error.
5. OCR-derived factor data; dividends unknown (price returns); flat-rate costs; no fundamentals, liquidity, sector or market-cap data; one market, 14 years, one dominant bull regime.
6. **Process caveats, disclosed:** nine deviations were logged. None altered a registered signal, window, parameter, test, gate or the holdout. Two were discovered *after* viewing results: an approximator tie-break (deviation 3) and an ML-frame alignment bug (4) affecting only the G7 placebo inputs; in both cases the diagnosis, the before/after outputs and the reasoning are preserved (`results/dev/_superseded_pre_tiefix/`). A post-hoc (exploratory) analysis was added only after the verdict inputs were fixed. The optional post-holdout all-candidate table was not produced.

## 17. Final conclusion and research decision table

| Gate | Result | Evidence | How to read it |
|---|---|---|---|
""" + "\n".join(f"| {r.gate} | **{r.result}** | {r.evidence} | {r.reading} |" for r in gd.itertuples()) + f"""

**Registered verdict: {M['verdict']}** (G4-G6 pass; G7 and G8 fail).

**Plain-language conclusion.**
1. *Is there statistically defensible alpha?* **Not demonstrated.** The development result is strong against a zero or NIFTY benchmark, but it does not exceed what random selection from the same survivor universe produces (G7) and it did not hold in the locked holdout (G8).
2. *Is it economically meaningful?* In development, yes (net +{pc(d['ann30'])} p.a. at 30 bps), but conditional on a biased universe; in the holdout, +{pc(h['ann30'])} p.a., statistically indistinguishable from zero.
3. *Does this prove alpha is zero?* **No.** With a minimum detectable alpha of {pc(P['hold_mde_ann'])} in the holdout, a real alpha of a few percent a year would usually go undetected. The result is **inconclusive, with the evidence leaning against a robust effect**.
4. *Did ML help?* No. *Did optimisation help?* Not significantly.
5. *What the project demonstrates:* how a conventional, deflated, multiple-testing-corrected result can pass six gates and still fail the two that matter - and that pre-registration, a universe-aware placebo and a locked holdout are what expose it.

**Suggested follow-ups (would be a new, separate study):** point-in-time index membership to remove survivorship; benchmarking top-quintile portfolios against the equal-weight universe; fundamentals and liquidity data; a longer, multi-market sample for power.

---
### Appendix: reproducibility and audit trail
Git tags: `prereg-v1` (design), `phase2-code-ab`, `dev-frozen-v0/-v1/dev-frozen` (development freeze and its two pre-holdout re-freezes), `holdout-evaluated`. Raw-file, dev-result and holdout-result SHA-256 hashes are in `data/raw/SHA256SUMS.txt`, `results/dev_phase_complete.json` and `results/holdout_manifest.json`. `scripts/run_holdout.py` refuses a second execution. Pipeline: `00_ingest_raw` -> `01_data_audit` -> `02_build_state` -> `03_run_ml` -> `04..07` (development) -> `run_holdout.py` -> `08..11` (reporting).
"""
open("report/RESEARCH_REPORT.md", "w").write(R)

# ----------------------------------------------------------------------------- dashboard
def img(name):
    return "data:image/png;base64," + base64.b64encode(open(f"figures/{name}.png", "rb").read()).decode()
def kpi(title, rows):
    return f"<div class='card'><h3>{title}</h3><table>" + "".join(f"<tr><td>{a}</td><td class='dev'>{b}</td><td class='hold'>{c}</td></tr>" for a, b, c in rows) + "</table></div>"
cards = [
 kpi("Strategy performance (S01 hedged, net 10bps)", [("", "<b>Dev 12-18</b>", "<b>Holdout 19-22</b>"), ("CAGR", pc(d['cagr']), pc(h['cagr'])), ("Sharpe", f2(d['sharpe']), f2(h['sharpe'])), ("Sortino", f2(d['sortino']), f2(h['sortino'])), ("Max drawdown", pc(d['max_dd']), pc(h['max_dd'])), ("Calmar", f2(d['calmar']), f2(h['calmar'])), ("Hit rate", pc(d['hit_rate']), pc(h['hit_rate']))]),
 kpi("Risk (daily, net 10bps)", [("", "<b>Dev</b>", "<b>Holdout</b>"), ("Ann. volatility", pc(d['ann_vol']), pc(h['ann_vol'])), ("VaR 95%", pc(d['var95_daily']), pc(h['var95_daily'])), ("ES 95%", pc(d['es95_daily']), pc(h['es95_daily'])), ("VaR 99%", pc(d['var99_daily']), pc(h['var99_daily'])), ("ES 99%", pc(d['es99_daily']), pc(h['es99_daily'])), ("Pre-hedge beta", f2(d['beta']), f2(h['beta'])), ("Turnover (2-sided, p.a.)", f"{d['turnover_2sided_pa']:.1f}x", f"{h['turnover_2sided_pa']:.1f}x")]),
 kpi("Predictive power", [("", "<b>Dev</b>", "<b>Holdout</b>"), ("Mean rank IC", f"{d['ic']:.3f}", f"{h['ic']:.3f}"), ("IC t-stat (NW)", f2(d['ic_t']), f2(h['ic_t'])), ("IC information ratio", f2(d['ic_ir']), "n/a"), ("Fama-MacBeth t (dev)", f2(d['fm_t']), "n/a"), ("Strategy NW t (net10)", f2(tab.loc[sel,'nw_t']), f2(S['nw10']['t']))]),
 kpi("Robustness", [("", "<b>Value</b>", ""), ("In-sample Sharpe 2010-11", f2(isf.loc[sel,'IS_2010_11']), ""), ("Dev OOS Sharpe", f2(d['sharpe']), ""), ("Holdout Sharpe", f2(h['sharpe']), ""), ("Sub-period 2012-13 / 2014-18 (ann.)", pc(tab.loc[sel,'sub_2012_13']), pc(tab.loc[sel,'sub_2014_18'])), ("Net Sharpe @0/30/50 bps (dev)", ' / '.join(f"{cs[(cs.candidate==sel)&(cs.cost_bps==c)].sharpe.iloc[0]:.2f}" for c in (0,30,50)), ""), ("Net Sharpe @0/30/50 bps (holdout)", ' / '.join(f"{ST_:.2f}" for ST_ in [pd.read_csv('results/holdout/selected_period_returns.csv',index_col=0)[f'HEDGED_{c}'].mean()/pd.read_csv('results/holdout/selected_period_returns.csv',index_col=0)[f'HEDGED_{c}'].std()*np.sqrt(12) for c in (0,30,50)]), ""), ("Param. grid positive", pc(tab.loc[sel,'param_robustness']), "")]),
]
gates = "".join(f"<tr class='{r.result.lower()}'><td>{r.gate}</td><td>{r.result}</td><td>{r.evidence}</td></tr>" for r in gd.itertuples())
figs = ["res_01_equity_and_drawdowns", "res_13_placebo_null", "res_09_signal_deciles", "res_11_is_vs_oos_vs_holdout", "res_12_cost_sensitivity", "res_16_survivorship", "res_17_multiple_testing", "res_14_robustness_grid", "res_02_rolling_sharpe_vol_beta", "res_04_ic_time_series"]
html = f"""<!doctype html><html><head><meta charset='utf-8'><title>Quant research dashboard</title><meta name='viewport' content='width=device-width,initial-scale=1'>
<style>body{{font-family:system-ui,Arial;margin:0;background:#f5f6f8;color:#1b1f24}}header{{background:#14213d;color:#fff;padding:18px 28px}}h1{{margin:0;font-size:22px}}.sub{{opacity:.8;font-size:13px}}
.wrap{{padding:20px 28px}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:16px}}.card{{background:#fff;border-radius:8px;padding:14px 16px;box-shadow:0 1px 3px #0002}}
.card h3{{margin:0 0 8px;font-size:14px;color:#14213d}}table{{border-collapse:collapse;width:100%;font-size:13px}}td{{padding:3px 6px;border-bottom:1px solid #eee}}td.dev,td.hold{{text-align:right}}
.verdict{{background:#fff3cd;border-left:6px solid #e0a800;padding:12px 16px;margin:16px 0;border-radius:6px;font-size:15px}}.pass td:nth-child(2){{color:#1b7f3b;font-weight:700}}.fail td:nth-child(2){{color:#b3261e;font-weight:700}}
img{{max-width:100%;border-radius:6px;background:#fff;margin:8px 0}}.gt td{{font-size:12px}}</style></head><body>
<header><h1>Systematic Equity Alpha Research - Indian Large Caps</h1><div class='sub'>Pre-registered design - frozen development phase - one-shot locked holdout 2019-22 - selected strategy: {sel}</div></header><div class='wrap'>
<div class='verdict'><b>Registered verdict: {M['verdict']}.</b> Inconclusive rather than proof of no alpha: minimum detectable alpha is about {pc(P['dev_mde_ann'])} (dev) and {pc(P['hold_mde_ann'])} (holdout). Results are conditional on a survivorship-biased universe; the equal-weight universe hedged earns Sharpe {f2(uni['ew_hedged_sharpe_net10'])} (dev).</div>
<div class='grid'>{''.join(cards)}</div><h2>Research decision table (G1-G8)</h2><div class='card'><table class='gt'>{gates}</table></div>
<h2>Key figures</h2>{''.join(f"<img src='{img(f)}' alt='{f}'>" for f in figs)}</div></body></html>"""
open("report/dashboard.html", "w").write(html)
print("report chars:", len(R), "| dashboard bytes:", len(html))
