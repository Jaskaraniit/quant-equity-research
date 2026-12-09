# Systematic Equity Alpha Research in Indian Large Caps
### Walk-forward validation, multiple-testing control and survivorship-aware inference

*Research design frozen at `prereg-v1`; development phase frozen at `dev-frozen`; locked 2019-2022 holdout evaluated once (`holdout-evaluated`). Deviations (9, all logged in `report/DEVIATIONS.md`) did not change any registered quantity.*

---

## 1. Executive summary

**Question.** Is there statistically defensible, economically meaningful, out-of-sample cross-sectional alpha in Indian large-cap equities after transaction costs, multiple testing, estimation error and survivorship bias?

**Registered verdict: SUGGESTIVE BUT NOT DEFENSIBLE.** This is a *negative-leaning, inconclusive* result, not proof that no alpha exists.

* **What looked like alpha.** In the development out-of-sample window (2012-2018, 83 months) the scorecard selected 12-1 momentum (S01). Its NIFTY-hedged top-quintile portfolio earned a net Sharpe of **1.59** (17.8% p.a.) at 10 bps and **1.45** at 30 bps, passing six of the seven development gates (G1-G6), including Holm-adjusted p = 0.0004, White's Reality Check p = 0.0001 and a Deflated Sharpe probability of 0.996.
* **Why that is not enough.** Against a *zero* benchmark almost everything looks significant, because this universe (today's NIFTY-50 constituents) is itself a strong asset. An equal-weight basket of all 50 stocks, hedged the same way, earned a net Sharpe of **1.83** (Newey-West t = 4.8) and beat NIFTY by **9.3% a year**. A *random* top-quintile portfolio had a median hedged Sharpe of 0.71. Against the best of 18 random strategies (95th percentile 1.64), S01's 1.56 did **not** clear the bar (**G7 fails**).
* **Out of sample it decayed.** On the locked holdout (2019-2022, 47 months) the net Sharpe fell to **0.62** (95% CI -0.09 to 1.38), rank IC fell from 0.055 to 0.017 (t = 0.47), and the registered holdout gate failed (**G8**): net mean at 30 bps was +5.4% p.a. with a one-sided p = 0.128 (threshold 0.10). An exploratory comparison against the equal-weight-universe hedge went from +9.6% p.a. (t = 2.6) in development to -0.1% (t = -0.02) in the holdout.
* **ML added nothing.** None of Ridge, Lasso, Random Forest or Gradient Boosting beat the best linear composite under the registered rule.
* **Optimisers.** No optimiser beat equal weight after Holm correction.
* **Power caveat.** The minimum detectable alpha (80% power, 5% two-sided) was about **11.9% p.a. in development and 15.9% in the holdout.** A true alpha of a few percent a year would usually go undetected here. *Failure to find alpha is therefore inconclusive, not evidence that alpha is zero.*

**Contribution.** The process is the main output: a frozen, hashed design; a one-shot holdout; eight code defects (plus one clarification) found, logged and fixed in the open; and a demonstration that a conventional "significant, deflated, multiple-testing-corrected" result can still be an artefact of the benchmark and universe.

---

## 2. Research question and hypotheses
Registered in `report/RESEARCH_DESIGN_PREREGISTRATION.md` (hash in `PREREG_SHA256.txt`). For each of 18 candidates, H0: mean net NIFTY-hedged monthly return of the top-quintile portfolio is zero (two-sided; an alpha claim also needs a positive sign). Family-level null by White's Reality Check. Verdict rules (gates G1-G8) were fixed before any result existed.

## 3. Dataset
3,455 common trading days (2009-01-01 to 2022-12-30), 50 stocks plus NIFTY. Late listings: NEST (2010-01), COAL (2010-11), LTIM (2016-07), SBILIFE (2017-09), HDFCLIFE (2017-11). The stock file was recovered exactly from a text-layer PDF; the factor file (MF, RF) is scanned and was OCR'd. **The original CSVs were not supplied.**

## 4. Data cleaning and audit (`report/DATA_AUDIT.md`)
* **OCR:** two independent passes agree on 99.94% of cells; the 4 discrepancies were resolved against page images (one was a dropped decimal point that produced a 1.2-billion-percent market return). Errors made identically by both passes cannot be excluded.
* **Calendar:** 197 stock-file rows are forward-filled exchange holidays; 5 of them hold special-session prices; all were dropped before returns were computed. 14 factor-file weekend sessions are absent from the stock file; their RF/MF accrue to the next retained date.
* **RF convention verified from the data:** percent (not decimal) per calendar day, accrued since the previous session (Mondays = 3x). Excess return subtracts the *sum* of RF/100 over the return interval.
* **MF is not NIFTY excess return** (correlation 0.94, slope 0.84), so NIFTY is primary and MF a robustness variant; 5 flagged MF days are excluded in that variant.
* Extreme moves (9 beyond 25%) coincide with real events and were retained.

## 5. Exploratory analysis (`figures/eda_*.png`, `results/eda_stock_statistics.csv`)
Mean annualised stock volatility 32.8%; mean excess kurtosis 8.7 (range 2.2 to 49.2) - heavy tails are pervasive; mean beta 0.89; lag-1 return autocorrelation is negligible (0.008) while squared returns show strong volatility clustering. Correlation is high and block-structured (heatmap), so the 9-10 name quintile portfolios are far less diversified than the headcount suggests. Cross-sectional dispersion in full-sample returns is wide and visibly survivor-flavoured.

## 6. Factor hypotheses
Ten price-based signals chosen *ex ante* from the literature (momentum 12-1/6-1/3-1, 1-month reversal, low volatility, low downside volatility, low beta, low idiosyncratic volatility, 52-week high, MAX-lottery), each with a pre-registered sign, plus four composites and four ML models: **K = 18**.

## 7. Signal construction
Exact formulas in the pre-registration. All windows are trading days; signals use data to the close of the month-end signal date; eligibility requires a full 252-day window; cross-sectional z-scores are clipped at +/-3. Parameter grids are descriptive only and were never used to choose a window.

## 8. Portfolio construction
Top-quintile (k = floor(N/5), 9-10 names) equal weight. Practical forms: **long-only** and **NIFTY-hedged** (ex-ante trailing-252d portfolio beta, clipped to [0, 1.5], reset monthly). The long/short quintile spread is a diagnostic only. Position limits 12% (EW top-k maximum 11.1%); optimisers 10%.

## 9. Backtesting framework
Signal at close *t*, trade at close *t+1*, buy-and-hold drift within each month, costs booked on the trade date, 10 bps per side on traded notional including hedge changes. Walk-forward: rolling window up to 36 monthly samples (minimum 18) with a purge (the preceding sample's label ends after the signal date and is excluded). Periods: in-sample 2010-2011, **development OOS 2012-2018 (83 months)**, locked holdout 2019-2022 (47 months). Engine verified by 13 unit tests (buy-and-hold math, lag, costs, no look-ahead, approximator agreement).

### Candidate results, development OOS (net hedged, 10 bps)
| candidate    |   Sharpe net10 |   ann. net10 |   NW t |   raw p |   Holm p |   DSR |   rank IC |   IC t |   break-even bps |   L/S Sharpe (gross) |   time-shift p | beats random max-of-18 p95   |
|:-------------|---------------:|-------------:|-------:|--------:|---------:|------:|----------:|-------:|-----------------:|---------------------:|---------------:|:-----------------------------|
| S01_MOM_12_1 |          1.59  |        0.178 |  4.534 |   0     |    0     | 0.996 |     0.055 |  1.914 |          244.787 |                0.442 |          0     | False                        |
| S02_MOM_6_1  |          0.836 |        0.093 |  2.242 |   0.028 |    0.225 | 0.786 |     0.024 |  1.033 |           99.861 |                0.201 |          0.816 | False                        |
| S03_MOM_3_1  |          0.664 |        0.075 |  2.115 |   0.037 |    0.225 | 0.629 |     0.006 |  0.231 |           58.675 |               -0.169 |          0.904 | False                        |
| S04_REV_1M   |          0.901 |        0.103 |  2.762 |   0.007 |    0.087 | 0.833 |     0.019 |  1.161 |           55.891 |                0.319 |          0.14  | False                        |
| S05_LOWVOL   |          0.939 |        0.079 |  2.284 |   0.025 |    0.225 | 0.851 |    -0.014 | -0.471 |          231.155 |               -0.6   |          0.618 | False                        |
| S06_DOWNVOL  |          0.948 |        0.09  |  2.151 |   0.034 |    0.225 | 0.859 |     0.005 |  0.16  |          236.673 |               -0.321 |          0.912 | False                        |
| S07_LOWBETA  |          1.258 |        0.134 |  2.782 |   0.007 |    0.087 | 0.971 |     0.027 |  0.758 |          402.49  |                0.173 |          0     | False                        |
| S08_LOWIVOL  |          0.654 |        0.046 |  1.692 |   0.094 |    0.225 | 0.614 |    -0.033 | -1.494 |          129.363 |               -1.115 |          1     | False                        |
| S09_HIGH52   |          0.508 |        0.055 |  1.468 |   0.146 |    0.225 | 0.464 |     0.009 |  0.369 |           46.054 |               -0.17  |          0.94  | False                        |
| S10_MAX21    |          0.607 |        0.051 |  1.923 |   0.058 |    0.225 | 0.566 |    -0.008 | -0.524 |           36.676 |               -0.83  |          0.301 | False                        |
| C1_ZEW       |          1.136 |        0.106 |  2.65  |   0.01  |    0.097 | 0.941 |     0.017 |  0.555 |          107.43  |               -0.11  |          0.358 | False                        |
| C2_RANKAGG   |          0.953 |        0.081 |  2.22  |   0.029 |    0.225 | 0.867 |     0.019 |  0.645 |           91.681 |               -0.106 |          0.6   | False                        |
| C3_VOLADJ    |          1.1   |        0.095 |  2.722 |   0.008 |    0.087 | 0.935 |     0.011 |  0.396 |           86.668 |               -0.235 |          0.395 | False                        |
| C4_ICW       |          1.464 |        0.16  |  3.955 |   0     |    0.003 | 0.992 |     0.044 |  1.325 |          197.143 |                0.322 |          0     | False                        |
| ML1_RIDGE    |          1.368 |        0.162 |  3.877 |   0     |    0.003 | 0.991 |     0.029 |  1.134 |          154.337 |                0.343 |          0.153 | False                        |
| ML2_LASSO    |          1.331 |        0.158 |  3.905 |   0     |    0.003 | 0.984 |     0.035 |  1.258 |          166.96  |                0.233 |          0.096 | False                        |
| ML3_RF       |          1.359 |        0.173 |  4.153 |   0     |    0.001 | 0.989 |     0.061 |  2.481 |          172.32  |                0.635 |          0.091 | False                        |
| ML4_GBM      |          0.688 |        0.085 |  1.989 |   0.05  |    0.225 | 0.655 |     0.043 |  1.63  |           61.518 |                0.277 |          0.713 | False                        |

*Holm-significant at 5%:* S01_MOM_12_1, C4_ICW, ML1_RIDGE, ML2_LASSO, ML3_RF. Rank IC is small for every candidate (largest 0.061); note that hedged Sharpe is high even for signals with *negative* IC (e.g. S08_LOWIVOL: IC -0.033, L/S Sharpe -1.12, hedged Sharpe 0.65) - the signature of a universe effect rather than selection skill.

**Time-shift placebo (1,000 circular shifts of 3-24 months).** S01, S07 and C4 each beat every shifted version of themselves (p < 0.001): in development, the *timing* of these signals mattered, which is genuine (if in-sample) evidence of information content. This did not persist for S01 in the holdout; S07 and C4 were not evaluated there by design.

**Scorecard (frozen weights).** Top three: S01_MOM_12_1 (0.90), C4_ICW (0.78), ML1_RIDGE (0.69). Selected: **S01_MOM_12_1**.

## 10. Machine-learning experiments
Ridge, Lasso, Random Forest and Gradient Boosting on 15 features, predicting the cross-sectional rank of the next monthly return, with nested rolling-origin hyperparameter selection and purging.

| model     |   mean_ic |   best_composite_ic |   ic_diff |   p_one |   p_holm |   sharpe_model |   sharpe_best_composite | adds_value   |
|:----------|----------:|--------------------:|----------:|--------:|---------:|---------------:|------------------------:|:-------------|
| ML1_RIDGE |     0.029 |               0.044 |    -0.015 |   0.752 |    1     |          1.368 |                   1.464 | False        |
| ML2_LASSO |     0.035 |               0.044 |    -0.009 |   0.709 |    1     |          1.331 |                   1.464 | False        |
| ML3_RF    |     0.061 |               0.044 |     0.016 |   0.198 |    0.794 |          1.359 |                   1.464 | False        |
| ML4_GBM   |     0.043 |               0.044 |    -0.001 |   0.514 |    1     |          0.688 |                   1.464 | False        |

**Conclusion: ML did not add value.** The best composite by IC (C4, 0.044) was matched or beaten by Random Forest on IC (0.061) but not significantly (Holm p = 0.79) and with a lower Sharpe. With ~48 names x 36 monthly samples this is unsurprising.

## 11. Risk model
Rolling beta/volatility, VaR/ES by historical, Student-t and EWMA-filtered methods, Kupiec/Christoffersen backtests, LW risk contributions, correlation regime (`figures/res_02`, `res_07`). Findings for S01 (daily, net 10 bps): hedged 99% VaR about 1.9% (dev) and 2.3% (holdout), ES 2.3% and 2.9%. **Historical and Student-t 99% VaR were exceeded too often** (hedged: 26 vs 14.5 expected, Kupiec p = 0.007) - consistent with fat tails and volatility clustering; the EWMA-filtered method was better calibrated (long-only 99%: 20 vs 14.5, p = 0.17). The universe's mean 63-day pairwise correlation ranged 0.11-0.37; the first eigenvalue explained 17-33% of variance.

## 12. Transaction costs
S01 hedged net Sharpe by cost (dev): 0 bps: 1.66, 5 bps: 1.62, 10 bps: 1.59, 20 bps: 1.52, 30 bps: 1.45, 40 bps: 1.39, 50 bps: 1.32. Break-even cost 245 bps; two-sided turnover about 7.6x a year. **Costs are not what removes the result** - S01's turnover is low. The 10 bps assumption is a baseline; the 30 bps scenario is the conservative reference used in the gates. Not modelled: market impact, borrow, futures basis/carry, taxes, capacity.

## 13. Out-of-sample results (S01, hedged, net 10 bps)
| | Development 2012-18 | Holdout 2019-22 |
|---|---|---|
| Periods | 83 | 47 |
| CAGR | 18.6% | 6.6% |
| Sharpe | 1.59 | 0.62 |
| Sortino | 3.48 | 1.05 |
| Max drawdown | -11.0% | -15.0% |
| Calmar | 1.69 | 0.44 |
| Hit rate (monthly) | 63.9% | 59.6% |
| Net Sharpe @30 bps | 1.45 | 0.49 |
| Net ann. mean @30 bps | 16.3% | 5.4% |
| Rank IC (mean, t) | 0.055 (1.91) | 0.017 (0.47) |
| Average portfolio beta (pre-hedge) | 0.90 | 1.02 |

In-sample (2010-11) Sharpe was 1.11; essentially every candidate showed IS Sharpes of 0.9-2.7, again pointing to the universe effect. The holdout also shows the long-only S01 at Sharpe 0.66, NIFTY (excess) at 0.56, and the equal-weight universe hedged at 1.41 - **the unselected universe again out-Sharpes S01**. In the holdout S01 sits at the 55th percentile of *single random* top-quintile strategies.

**Optimisers** (dev, long-only net 10 bps): EW 0.94, MV 1.27, MV_TC 1.27, MS_RAW 1.42, MS_SHRUNK 1.44, RP 1.04, NIFTY_excess 0.42. Differences vs EW are not significant after Holm (adjusted p >= 0.11). On the holdout the best dev optimiser (MS_SHRUNK) had Sharpe 1.08 vs EW 0.84 (paired one-sided p = 0.085; CI includes zero). Estimation error did **not** visibly hurt max-Sharpe portfolios here - plausibly because every stock in a survivor universe had a positive past mean.

## 14. Robustness
* **Parameter grid (27 configs: size x rebalance x lag):** S01 net Sharpe positive in 100.0% of configurations; 36-month rolling mean positive 100.0% of the time. Parameter-robust *within the development window* - which says nothing about the universe effect, since random portfolios are also profitable.
* **Sub-periods (dev):** 2012-13 18.5% p.a., 2014-18 17.5% p.a. (10 bps).
* **Regimes (ex-ante):** bull 21.9%, bear 5.1% (n = 20); low-vol 19.7%, high-vol 8.4% (n = 14).
* **Survivorship (central limitation).** The registered drift-neutralisation stress left S01 positive (lambda = 0.5: Sharpe 1.07; lambda = 1: 0.69, at 30 bps) **but this stress removes stock-level drift dispersion, not the universe's level tilt**: the equal-weight universe stays at Sharpe 1.73 even at lambda = 1. G6 therefore passes without addressing the main bias. Universe tilt is 9.3% p.a. (equal-weight 22.8% vs NIFTY 13.4%); this mixes survivorship with equal-weighting vs cap-weighting and cannot be decomposed with this data. **Concentration:** five names (BAF, EIM, BJFIN, UPLL, BRIT) supplied 48.4% of S01's P&L; excluding them, Sharpe falls to 0.91.
* **Multiple testing:** raw, Holm and BH p-values in `figures/res_17`; effective number of trials 12.1 (mean correlation 0.35).
* **MF robustness:** regressing S01 on the MF proxy instead of NIFTY gives similar alpha (18.2% p.a., t = 4.5 hedged; 17.4% long-only) and is essentially unchanged when MF-flagged periods are dropped (only 1 of 83 periods affected). The alpha is therefore not an artefact of the choice of market proxy.

## 15. Performance attribution
S01 long-only alpha vs NIFTY: 18.4% p.a. (t = 4.4, beta 0.67). Adding momentum, low-vol and reversal long/short factors cuts alpha to 11.5% (t = 4.1) with loadings of 0.46 on momentum and R-squared 0.79. The hedged series has market beta about -0.13 (R-squared 0.03) - the hedge works. So returns are *not* market exposure; they come from owning this basket of survivors (the universe premium over NIFTY) plus a momentum tilt, and the data cannot say how much of that premium would have existed in a survivorship-free universe.

## 16. Limitations
1. **Survivorship** (section 14): not removable; all results are conditional on today's constituents.
2. **The registered primary benchmark (NIFTY) does not separate universe premium from selection skill.** This was visible only after results. G7 (random-score null) is the registered gate that does, and it failed. The equal-weight-universe comparison is *exploratory and post hoc* and is labelled as such; it did not and could not change the verdict.
3. **Low power**: MDE about 11.9% (dev) and 15.9% (holdout). The holdout needed a net mean of about 7.3% p.a. to reach one-sided p = 0.10.
4. **G6 is a weak survivorship test** (see section 14) - a design limitation, not an implementation error.
5. OCR-derived factor data; dividends unknown (price returns); flat-rate costs; no fundamentals, liquidity, sector or market-cap data; one market, 14 years, one dominant bull regime.
6. **Process caveats, disclosed:** nine deviations were logged. None altered a registered signal, window, parameter, test, gate or the holdout. Two were discovered *after* viewing results: an approximator tie-break (deviation 3) and an ML-frame alignment bug (4) affecting only the G7 placebo inputs; in both cases the diagnosis, the before/after outputs and the reasoning are preserved (`results/dev/_superseded_pre_tiefix/`). A post-hoc (exploratory) analysis was added only after the verdict inputs were fixed. The optional post-holdout all-candidate table was not produced.

## 17. Final conclusion and research decision table

| Gate | Result | Evidence | How to read it |
|---|---|---|---|
| G1 | **PASS** | NW t=4.53, raw p=0.0000, Holm-adj p=0.0004 (K=18) | Passes against a zero benchmark. NOTE: the zero benchmark is NIFTY-hedged; a random top-quintile portfolio also earns a positive hedged return (median Sharpe 0.71) because of the universe tilt (EW universe beats NIFTY by 9.4% p.a.), so this gate is weak evidence of selection skill. |
| G2 | **PASS** | White Reality Check p=0.0001 (family-level; best-in-sample candidate index 0) | Family-level test against zero; same caveat as G1. |
| G3 | **PASS** | DSR prob=0.996 (K_eff=12.1); with K=18: 0.994 | Deflation for 18 trials, but again relative to a zero-return null. |
| G4 | **PASS** | net Sharpe@30bps=1.45; ann. mean 2012-13=0.165, 2014-18=0.162 | Positive in both development sub-periods at 30 bps. |
| G5 | **PASS** | net ann. mean@30bps=0.163 (>=0.02), Sharpe=1.45 (>=0.4) | Large in development; economic significance is conditional on the survivorship-biased universe. |
| G6 | **PASS** | lambda=0.5: Sharpe@30bps=1.07, ann. mean=0.120; lambda=1: 0.69. NOTE: stress removes stock-level drift dispersion, NOT the universe level tilt | Passes, but the registered stress only removes stock-level drift dispersion; it cannot remove the universe level tilt (EW universe keeps Sharpe 1.7 at lambda=1). Weak test of the central bias. |
| G7 | **FAIL** | approximator net hedged Sharpe=1.56 vs 95th pct of max-of-18 random null=1.64 (single random strategy median 0.71) | FAIL: the only gate that benchmarks against what random selection from this same universe achieves. S01 is not distinguishable from the best of 18 random strategies. |
| G8 | **FAIL** | net HEDGED mean@30bps=0.0545 p.a.; one-sided NW p=0.1282 (n=47); threshold p<=0.10 | FAIL: positive but not statistically distinguishable from zero at the registered threshold; signal IC and Sharpe decayed sharply out of sample. |

**Registered verdict: SUGGESTIVE BUT NOT DEFENSIBLE** (G4-G6 pass; G7 and G8 fail).

**Plain-language conclusion.**
1. *Is there statistically defensible alpha?* **Not demonstrated.** The development result is strong against a zero or NIFTY benchmark, but it does not exceed what random selection from the same survivor universe produces (G7) and it did not hold in the locked holdout (G8).
2. *Is it economically meaningful?* In development, yes (net +16.3% p.a. at 30 bps), but conditional on a biased universe; in the holdout, +5.4% p.a., statistically indistinguishable from zero.
3. *Does this prove alpha is zero?* **No.** With a minimum detectable alpha of 15.9% in the holdout, a real alpha of a few percent a year would usually go undetected. The result is **inconclusive, with the evidence leaning against a robust effect**.
4. *Did ML help?* No. *Did optimisation help?* Not significantly.
5. *What the project demonstrates:* how a conventional, deflated, multiple-testing-corrected result can pass six gates and still fail the two that matter - and that pre-registration, a universe-aware placebo and a locked holdout are what expose it.

**Suggested follow-ups (would be a new, separate study):** point-in-time index membership to remove survivorship; benchmarking top-quintile portfolios against the equal-weight universe; fundamentals and liquidity data; a longer, multi-market sample for power.

---
### Appendix: reproducibility and audit trail
Git tags: `prereg-v1` (design), `phase2-code-ab`, `dev-frozen-v0/-v1/dev-frozen` (development freeze and its two pre-holdout re-freezes), `holdout-evaluated`. Raw-file, dev-result and holdout-result SHA-256 hashes are in `data/raw/SHA256SUMS.txt`, `results/dev_phase_complete.json` and `results/holdout_manifest.json`. `scripts/run_holdout.py` refuses a second execution. Pipeline: `00_ingest_raw` -> `01_data_audit` -> `02_build_state` -> `03_run_ml` -> `04..07` (development) -> `run_holdout.py` -> `08..11` (reporting).
