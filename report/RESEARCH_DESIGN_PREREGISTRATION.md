# Research Design and Pre-Registration

**Project:** Systematic cross-sectional alpha in Indian large-cap equities — walk-forward validation, multiple-testing control and bias-aware inference
**Version:** 1 (frozen; see §19 for the hash and deviation policy)
**Normative parameters:** `config/prereg.yaml`. Where this document and the YAML ever disagree on a number, the YAML governs and the disagreement is itself a logged deviation.

---

## 0. Status and information disclosure

This document was written **before any signal, information coefficient, portfolio return, backtest or model fit was computed**. The following information was nonetheless available to the analyst at registration, and readers should weigh the design accordingly:

1. The full data audit (`report/DATA_AUDIT.md`): data structure, calendar, OCR validation, RF convention, MF-vs-NIFTY consistency, extreme-return list, listing dates.
2. During initial inspection, the analyst saw some descriptive market statistics over the **whole 2009–2022 sample, including the holdout years**: NIFTY compounded roughly four-fold over the sample (the MF series compounds to far less because it is an excess-return proxy), median single-stock annualised volatility of about 32%, and the list of daily moves beyond ±20%. The analyst therefore knows that 2009–2022 was, on the whole, a strong period for Indian large caps. No cross-sectional or strategy-level statistics were seen.
3. The original course assignment (rolling 6m/3m windows, GMV/tangency/EW/alpha-screen portfolios). It is **not** the research design here; its portfolio constructions appear only as a subset of the optimisation family (§9).
4. Standard literature (momentum, short-term reversal, low-volatility / low-beta anomalies, idiosyncratic-volatility and lottery effects, 52-week-high). Signal *choices* are therefore motivated by priors from other markets, not by this sample.

## 1. Research question and hypotheses

> **Is there statistically defensible, economically meaningful and out-of-sample cross-sectional alpha in Indian large-cap equities after accounting for transaction costs, multiple testing, estimation error and survivorship bias?**

For each of the 18 pre-registered candidate strategies *k* (§11), the null is **H0ₖ: the mean net, NIFTY-hedged monthly return of the top-quintile portfolio is zero** (two-sided test; an "alpha" claim additionally requires a positive sign). The family-level null (all 18 have non-positive expected net hedged return) is tested by White's Reality Check. Sub-questions:

* Q1 Which price-based signals carry cross-sectional information (rank IC, Fama–MacBeth)?
* Q2 Does combining signals beat the best single signal out-of-sample?
* Q3 Does machine learning add predictive power beyond the linear composites? (Pre-stated expectation: **probably not**; panel ≈ 48 names × ≈ 36 monthly samples per window.)
* Q4 Do optimised portfolios beat 1/N once estimation error and costs are included?
* Q5 Does anything survive costs, sub-periods, regimes, placebo tests, deflation for 18 trials, and a survivorship stress?

## 2. Data, universe and calendar

Described and audited in `DATA_AUDIT.md`. Summary of binding decisions:

* **Universe:** the 50 stocks in `Stocks_data.pdf` (current NIFTY-50 constituents as of the data vendor's pull). Five names list late; a stock becomes **eligible** only once it has a full trailing 252-day return window.
* **Calendar:** trading dates = factor-file dates ∩ non-stale stock-file dates (3,455 dates, 2009-01-01 to 2022-12-30). Holiday fills are dropped before returns are computed.
* **Returns:** simple price returns between consecutive retained dates. Dividend treatment is unknown; stocks and NIFTY are treated identically (price returns).
* **RF:** percent per calendar day accrued since the previous session. Excess return uses the **sum of RF/100 over all factor dates in (previous retained date, current retained date]**.
* **Market:** NIFTY excess return is primary. MF (OCR-derived, a different market proxy, correlation ≈ 0.94 with NIFTY excess) is a robustness variant only; flagged MF rows are excluded in that variant.

## 3. Sample periods and the locked holdout

Periods are defined on **execution dates** (§4):

| Period | Definition | Use |
|---|---|---|
| In-sample (IS) | holding periods ending on or before 2012-01-02 (≈ Feb 2010 – Dec 2011) | descriptive IS performance; training data for adaptive composites and ML |
| **Development OOS** | holding periods starting on/after 2012-01-02 and ending on/before 2018-12-31 (≈ 83 periods) | **all** inference, scorecard and selection |
| Buffer | the single holding period straddling 2018-12-31 | excluded from both |
| **Locked holdout** | holding periods starting on/after 2019-01-01 (to 2022-12-30; ≈ 47 periods) | evaluated **once**, for a pre-declared set only |

The holdout is enforced in code: `build_panel()` truncates all data after 2018-12-31 unless the file `.holdout_unlocked` exists, which only `scripts/run_holdout.py` may create, once, after `results/dev_phase_complete.json` records the selected strategy. The strategy, its parameters, the selected optimiser and the cost scenarios cannot be altered after that file is written. Signals at the first holdout rebalance (2018-12-31) use data up to that date only.

After the holdout has been evaluated, a full-period table for all candidates may be produced but is labelled **descriptive, non-confirmatory**.

## 4. Timing conventions (no look-ahead)

* Rebalance (signal) date *t*ₘ = last trading day of each calendar month; signals use data up to and including the close of *t*ₘ.
* Execution date *e*ₘ = the next trading day; trades are assumed at the *e*ₘ close.
* Holding period *m* earns daily returns on dates *d* with *e*ₘ < *d* ≤ *e*ₘ₊₁, with weights drifting (buy-and-hold) inside the period. The rebalance cost at *e*ₘ is deducted from the return on date *e*ₘ.
* Any quantity estimated at *t*ₘ (z-scores, betas, IC history, ML training rows) uses only information dated ≤ *t*ₘ, and only holding periods whose end *e*ₘ₊₁ ≤ *t*ₘ enter trailing performance statistics. For monthly samples this automatically **purges the immediately preceding sample** (its 21-day label window ends one day after *t*ₘ), i.e. a ≈ 21-day embargo.

## 5. Signals (exactly as in the YAML; sign fixed)

Windows are in common-calendar trading days. *P* = price, *r* = simple daily return, *t* = signal date. Higher score ⇒ more attractive.

| ID | Definition | Hypothesis (prior from literature) |
|---|---|---|
| S01 MOM_12_1 | P[t−21]/P[t−252] − 1 | winners keep winning |
| S02 MOM_6_1 | P[t−21]/P[t−126] − 1 | same, shorter |
| S03 MOM_3_1 | P[t−21]/P[t−63] − 1 | same, shortest |
| S04 REV_1M | −(P[t]/P[t−21] − 1) | one-month losers rebound (this *is* "1-month momentum" with its sign pre-registered as reversal; not counted twice) |
| S05 LOWVOL | −std(r over 252d) | low-vol stocks earn more per unit of risk |
| S06 DOWNVOL | −downside deviation (threshold 0, 252d) | same, downside |
| S07 LOWBETA | −OLS β on NIFTY excess return (252d) | betting-against-beta |
| S08 LOWIVOL | −std of residuals of the same regression | idiosyncratic-volatility anomaly |
| S09 HIGH52 | P[t]/max P(252d) | stocks near their 52-week high keep rising |
| S10 MAX21 | −max r over last 21 days | lottery-stock overpricing |

**Parameters are fixed.** The robustness grids (§13) show sensitivity but are never used to choose a window for a candidate. Direction is never flipped after results; a significantly *negative* result is reported as a failure of the registered hypothesis (and is itself informative), not a new strategy.

Cross-sectional processing: at each date, z-score over eligible names, clipped at ±3.

## 6. Composites (adaptive pieces use only past information)

* **C1** equal-weighted mean of the 10 z-scores. **C2** mean of the 10 percentile ranks.
* **C3** weights ∝ 1/σₖ, σₖ the standard deviation of signal *k*'s gross quintile long-short period returns over the trailing 36 signal-months (min 18).
* **C4** weights ∝ max(trailing mean rank IC, 0) (equal weights if all are zero).

No composite weights are ever fitted on the full sample.

## 7. Machine-learning experiment (an experiment, not a strategy)

Four models — Ridge, Lasso, Random Forest, Gradient Boosting (`HistGradientBoostingRegressor`) — each trained to predict the **cross-sectional percentile rank of the next holding-period return**, using the 15 features in the YAML. Training uses a rolling window of at most 36 monthly signal dates (minimum 18) with the label-end ≤ *t* rule of §4. Hyperparameters come from the small grids in the YAML, chosen by **rolling-origin validation inside the training window** (maximising mean Spearman IC), re-selected at the first OOS date and each January; models are refit monthly. Seeds are fixed. **No random splits anywhere.**

**Decision rule:** an ML model "adds value" only if both (a) its mean OOS rank IC exceeds the best of C1–C4's with a paired stationary-bootstrap one-sided *p* ≤ 0.05 after Holm correction over the 4 models, and (b) its net hedged Sharpe at 10 bps exceeds that composite's. Otherwise the report will state that ML did not add value. ML models are not excluded from the candidate family, and nothing is forced into the final strategy.

## 8. Portfolio construction

* At each rebalance, rank eligible names; *k* = ⌊N/5⌋ (≈ 9–10 names). Equal weights within legs. Ties: ticker order.
* **Practical strategies:** **LO** (long top-*k*, reported as excess over RF) and **HEDGED** (LO minus β̂ × NIFTY, both legs in excess-of-RF form; β̂ is the portfolio's own *ex-ante* trailing-252d beta, clipped to [0, 1.5], reset monthly). **Diagnostic only:** **LS** (top-*k* minus bottom-*k*, dollar neutral). Shorting individual delivery stocks is not available to most Indian investors; LS measures signal quality, not investable return.
* **Primary outcome** for every candidate: net (10 bps) **HEDGED** monthly return in the development OOS.
* **Position limits:** equal-weight top-*k* has a maximum weight of 1/9 = 11.1% (≤ the 12% cap); signal-weighted ≤ 12%; optimisers ≤ 10%; hedge ratio ∈ [0, 1.5].

## 9. Optimisation family (estimation-error study)

Universe = all eligible names; covariance = Ledoit–Wolf on a 756-day window (minimum 504; names with fewer valid returns excluded); `cvxpy` for all programs. Strategies: **EW, MV** (min-variance), **MV-TC** (≤ 25% one-way turnover), **MS-RAW** (max Sharpe with the raw sample mean), **MS-SHRUNK** (mean shrunk 50% to the cross-sectional mean), **RP** (risk parity). All long-only, fully invested, ≤ 10% per name. Each is compared with EW by paired stationary bootstrap (Holm over 5 comparisons). Two variants — **signal-weighted** (weights ∝ positive part of the score, capped 12%) and **volatility-targeted** (12% annual target, EWMA λ = 0.94, no leverage, remainder in cash at RF) — are computed **only** for the final selected signal strategy and are not new candidates.

## 10. Transaction costs

Baseline **10 bps per side** on traded notional (stocks and hedge notional changes alike). This is a **baseline scenario, not evidence of investability**: scenarios 0–50 bps are all reported; the **30 bps scenario is the conservative reference** used in the decision gates; break-even cost (the cost at which the net mean return is zero) is reported for every candidate. Not modelled: market impact beyond the flat rate, borrow fees, futures basis/carry, taxes, final exit cost, and capacity (no volume data is available; capacity is discussed qualitatively from turnover and concentration only).

## 11. Candidate family

18 candidates: **S01–S10, C1–C4, ML1–ML4**. All are evaluated under the same pipeline on the same development-OOS window. Nothing is added to or removed from the family after results are seen. (Robustness variants and the optimisation family are separate and carry their own corrections.)

## 12. Statistical inference and multiple-testing control

| Purpose | Method |
|---|---|
| Primary test per candidate | Newey–West (lag 3) *t*-test of the mean monthly net hedged return, two-sided |
| FWER control | **Holm–Bonferroni** over the 18 candidates at 5% (Benjamini–Hochberg q = 10% reported as a secondary descriptor) |
| Data-snooping | **White's Reality Check**: stationary bootstrap (mean block 6 periods, B = 10,000), benchmark = zero return, statistic = max over candidates of √n · mean |
| Selection bias in Sharpe | **Deflated Sharpe Ratio** (Bailey–López de Prado) with K_eff = ρ̄ + (1 − ρ̄)K from candidate cross-correlation, and also with K = 18 (conservative); threshold 0.95 |
| Sharpe uncertainty | stationary-bootstrap 95% CI |
| Signal quality | monthly rank IC (mean, ICIR, NW *t*); Fama–MacBeth single-factor λ (NW *t*) |
| Placebo | (i) 2,000 draws of 18 random-score strategies through the same pipeline → null distribution of the **maximum** net hedged Sharpe; (ii) 1,000 circular time-shifts (3–24 months) of each candidate's scores |
| Pairwise comparisons | paired stationary bootstrap |

IC and Fama–MacBeth results are diagnostics, not additional tests of the family. Sample-size note: with ≈ 83 monthly observations, the standard error of an annualised Sharpe ratio is roughly 0.4; most single signals will be statistically indistinguishable from zero. **A null result is an acceptable outcome and will be reported as such.**

## 13. Robustness and anti-overfitting program (reported for all candidates; never used to pick parameters)

* **Parameter sensitivity grids:** momentum formation {63,126,189,252} × skip {0,21}; volatility/beta windows {63,126,252,504}; rebalance {monthly, bi-monthly, quarterly}; size {tercile, quintile, decile}; execution lag {1,2,5} days; costs {0…50} bps. The window grids are descriptive heat maps. The **parameter-robustness metric** in the scorecard is the share of positive-net-Sharpe configurations in the size × rebalance × lag grid (27; ML: size × lag, 9).
* **Sub-periods:** 2010–2013 (OOS portion 2012–13 for trained models), 2014–2018, and 2019–2022 (holdout, shown only in the one-shot run).
* **Regimes** (classified *ex-ante* at the signal date and applied to the following period): bull/bear (NIFTY vs its 200-day mean); high/low volatility (63-day realised NIFTY volatility vs its expanding median). Descriptive; no tuning.
* **MF robustness:** all regressions/attribution repeated with MF, and with MF-flagged rows removed; S07/S08 recomputed against MF as a side check (not candidates).

## 14. Survivorship bias (a central limitation, not a footnote)

The universe is today's NIFTY 50: stocks that were deleted, delisted or fell out of the index are absent, so history is flattered, especially for long-only and momentum-style exposure to eventual winners and for the short/loser leg. **No claim of unbiasedness is made, and no bias-corrected "true alpha" will be reported.** Bias is bounded by sensitivity analysis:

1. **Universe tilt:** annualised equal-weight-universe return minus NIFTY return (confounded with size/equal-weighting; an indicator, not an estimate).
2. **Drift-neutralisation stress:** evaluation returns are adjusted as r̃ᵢ,d = rᵢ,d − λ(μᵢ − μ̄), where μᵢ is stock *i*'s mean daily return over the development sample and μ̄ the cross-sectional mean, for λ ∈ {0, 0.5, 1}. This removes persistent stock-level drift — the channel through which hindsight winners inflate results — from the *realised* returns while leaving observed signals unchanged. λ = 1 is deliberately harsh: it also removes any genuine persistent skill. It is an adverse scenario, not a point estimate.
3. **Concentration:** share of cumulative P&L from the top-5 contributing names and from the five late-listed names; re-run leaving out the top-5 contributors.

Gate G6 requires the selected strategy to stay profitable at λ = 0.5.

## 15. Risk model

Rolling 252-day beta (NIFTY and MF) and idiosyncratic volatility; 63-day realised and EWMA (λ = 0.94) volatility; 1-day VaR and Expected Shortfall at 95/99% by historical (252d), Student-*t* and EWMA-filtered historical methods, backtested with Kupiec and Christoffersen tests; ex-ante portfolio volatility and risk contributions from Ledoit–Wolf covariance (252d); concentration (HHI, effective *N*); correlation regime (mean pairwise correlation, first-eigenvalue share).

## 16. Performance attribution

Regress the selected strategy's returns on NIFTY excess return and on long-short factor returns built from the universe (MOM_12_1, LOWVOL, REV_1M) with HAC errors, using NIFTY and, separately, MF; report loadings, alpha, and R². Also report stock-level P&L concentration. (Sector attribution is impossible: no sector data.) Overlap between the composite and its component factors is acknowledged as mechanical.

## 17. Selection and decision rules

**Scorecard (computed on development OOS only).** Each metric is converted to a percentile rank across the 18 candidates and combined with weights: net hedged Sharpe (10 bps) 25%, stability 20% (share of rolling 36-month windows with positive mean; share of months with positive IC), maximum drawdown 15%, DSR probability 15%, break-even cost 15%, parameter robustness 10%. Ties → lower turnover. The scorecard picks **which strategy to carry forward; it does not decide whether alpha exists.**

**Gates for the selected strategy** (YAML `selection.gates_for_selected_strategy`): **G1** Holm *p* ≤ 0.05 and positive; **G2** Reality Check *p* ≤ 0.10; **G3** DSR ≥ 0.95; **G4** positive net Sharpe at 30 bps and positive mean in both dev sub-periods; **G5** economic significance — net annualised mean ≥ 2% and Sharpe ≥ 0.4 at 30 bps; **G6** survives λ = 0.5 survivorship stress; **G7** exceeds the 95th percentile of the random-score max-of-18 null; **G8** (holdout, once) positive net mean at 30 bps and one-sided NW *p* ≤ 0.10.

**Verdicts:** *Statistically defensible, economically meaningful alpha* only if G1–G8 all pass. *Suggestive but not defensible* if G4–G6 pass but any of G1–G3, G7, G8 fails. Otherwise *No evidence of alpha*. If the scorecard winner fails, the project concludes accordingly; it does **not** search for another candidate that passes.

## 18. Reproducibility

Fixed seeds (YAML). Raw-file hashes in `data/raw/SHA256SUMS.txt`. One-command pipeline `run_all.py` (to be added in the implementation phase) refuses to start if the pre-registration hash does not match.

## 19. Freeze, hash and deviation policy

* On freezing, SHA-256 hashes of this file and `config/prereg.yaml` are written to `report/PREREG_SHA256.txt` and committed to git with the tag `prereg-v1`. `src/prereg.py` re-verifies the hashes at the start of every research script.
* **Permitted deviations:** corrections of code defects where the code contradicts this document, and extensions that do not alter any registered quantity. Each is logged in `report/DEVIATIONS.md` with date, reason, and the **non-performance evidence** that motivated it. After any deviation, everything affected is re-run and results before/after are both retained.
* **Not permitted:** changing signal definitions, windows, parameters, costs, the candidate family, tests, gates, scorecard weights or the holdout, or dropping a candidate or period, after any performance statistic has been viewed. A change motivated by results is a **new study** and is reported as post-hoc exploration, never as a confirmatory finding.

## 20. Known limitations acknowledged in advance

Survivorship (§14); OCR-derived factor data with residual undetectable errors; price-return convention (dividends unknown); short cross-section (≈ 48 names) and short sample (14 years, one market, one dominant bull regime); no fundamentals, liquidity, sector or market-cap data; costs are a flat-rate simplification; the NIFTY hedge ignores futures basis/carry; strong prior knowledge of the factor literature that may mildly bias signal *selection* (limited by fixing signals ex-ante and correcting for the size of the family).
