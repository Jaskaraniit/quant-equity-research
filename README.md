# Systematic Equity Alpha Research: Indian Large Caps

**A pre-registered walk-forward study with multiple-testing control, a one-shot locked holdout and survivorship-aware inference.**

> **Registered verdict: SUGGESTIVE BUT NOT DEFENSIBLE.** The strategy chosen in development (12-1 momentum) looked strong, passed six of eight pre-registered gates, then failed the random-selection null (G7) and the locked holdout (G8). This is an inconclusive, negative-leaning result, not proof that no alpha exists. The study's value is the process: a frozen and hashed design, a holdout that could be run only once, and every code defect logged in the open.

## Overview

| | |
|---|---|
| **Question** | Is there statistically defensible, economically meaningful, out-of-sample cross-sectional alpha in Indian large caps after transaction costs, multiple testing, estimation error and survivorship bias? |
| **Universe / data** | 50 stocks (today's NIFTY-50 constituents) plus the NIFTY index, daily closes, 2009-01-01 to 2022-12-30 (3,455 common trading days) |
| **Candidates (K = 18)** | 10 price-based signals, 4 composites, 4 machine-learning models |
| **Portfolios** | Top-quintile equal weight (9-10 names), long-only and NIFTY-hedged; monthly rebalance |
| **Periods** | In-sample 2010-11, development out-of-sample 2012-18 (83 months), locked holdout 2019-22 (47 months) |
| **Selected strategy** | S01, 12-1 month momentum (chosen by a frozen scorecard before the holdout was opened) |

## Key idea

Rather than searching for the best backtest, the project fixes the hypotheses, tests, gates and verdict rules **before any result exists** (`config/prereg.yaml`, `report/RESEARCH_DESIGN_PREREGISTRATION.md`, hashes in `report/PREREG_SHA256.txt`), then asks whether the winner survives three harder tests than "is the Sharpe ratio positive":

1. **A universe-aware null.** Randomly chosen top-quintile portfolios from the same stocks also earn a positive NIFTY-hedged return, because the universe is a set of survivors. G7 compares the strategy with the best of 18 random strategies.
2. **Multiple-testing control.** Holm and Benjamini-Hochberg adjustment, White's Reality Check, and the Deflated Sharpe Ratio over 18 trials (effective number of trials 12.1).
3. **A holdout opened once.** `scripts/run_holdout.py` verifies the frozen files and refuses to run a second time.

## Data

Daily closing prices for 50 stocks and the NIFTY index, plus a risk-free (RF) and market-factor (MF) file. The prices were recovered exactly from the text layer of `Stocks_data.pdf`; the factor file exists only as a scan and was OCR'd twice and reconciled (99.94% cell agreement, 4 discrepancies resolved against page images). Late listings: NEST (2010-01), COAL (2010-11), LTIM (2016-07), SBILIFE (2017-09), HDFCLIFE (2017-11). Dividend treatment is unknown; all returns are price returns.

**The data is not included in this repository.** The original vendor and licence are not recorded in the project files, so the PDFs and the CSVs derived from them are not redistributed. `data/README.md` lists the expected files, their SHA-256 checksums and how to rebuild the derived inputs. Data-quality findings are in `report/DATA_AUDIT.md`.

## Methodology

**Signals (10, signs fixed ex ante).** Momentum 12-1, 6-1 and 3-1; 1-month reversal; low volatility; low downside volatility; low beta; low idiosyncratic volatility; 52-week high; MAX (lottery). **Composites (4):** equal-weight z-score, rank aggregate, volatility-adjusted, IC-weighted. **ML (4):** Ridge, Lasso, Random Forest, Gradient Boosting on 15 features predicting the next-month cross-sectional rank, with nested rolling-origin hyperparameter selection and purging.

**Backtest.** Signal at the close of month-end *t*, trade at the close of *t+1*, buy-and-hold drift within the month, 10 bps per side on traded notional (including hedge changes), 30 bps as the conservative scenario. The hedge uses the ex-ante trailing 252-day portfolio beta, clipped to [0, 1.5], reset monthly. Walk-forward training uses a rolling window of up to 36 monthly samples (minimum 18) with a purge. Position limit 12%. All signals use only data available at the signal date, and 13 unit tests cover buy-and-hold arithmetic, lags, costs, look-ahead and the fast approximator.

**Statistical tools.**

| Area | Methods |
|---|---|
| Inference | Newey-West t-tests, Holm and Benjamini-Hochberg adjustment, White's Reality Check (stationary bootstrap), Deflated Sharpe Ratio with effective number of trials, bootstrap Sharpe confidence intervals, minimum detectable alpha |
| Nulls and placebos | Random-score selection null (max of 18), circular time-shift placebo (1,000 shifts of 3-24 months), drift-neutralisation survivorship stress |
| Signal quality | Rank information coefficient, Fama-MacBeth regressions |
| Portfolio and risk | Equal weight, minimum variance, max-Sharpe (raw and shrunk), risk parity with Ledoit-Wolf covariance (cvxpy); historical, Student-t and EWMA-filtered VaR/ES with Kupiec and Christoffersen backtests; factor attribution |

## Results

Selected strategy S01, NIFTY-hedged, net of 10 bps unless stated (`results/final_summary.json`):

| | Development 2012-18 | Locked holdout 2019-22 |
|---|---:|---:|
| Monthly periods | 83 | 47 |
| CAGR | 18.6% | 6.6% |
| Sharpe | 1.59 | 0.62 (95% CI -0.09 to 1.38) |
| Sortino / Calmar | 3.48 / 1.69 | 1.05 / 0.44 |
| Max drawdown | -11.0% | -15.0% |
| Net Sharpe at 30 bps | 1.45 | 0.49 |
| Net annual mean at 30 bps | 16.3% | 5.4% |
| Rank IC (t-stat) | 0.055 (1.91) | 0.017 (0.47) |

**Gates** (`results/final_decision_table.csv`): G1 Holm-adjusted significance (p = 0.0004), G2 Reality Check (p = 0.0001), G3 Deflated Sharpe (0.996), G4 sub-period stability, G5 economic size and G6 survivorship stress all **pass**. **G7 fails:** S01's Sharpe of 1.56 (approximator) does not exceed the 95th percentile (1.64) of the best of 18 random strategies. **G8 fails:** holdout net mean at 30 bps of +5.4% a year has a one-sided p of 0.128 against a threshold of 0.10.

**What explains the gap.**
- An equal-weight basket of all 50 stocks, hedged the same way, earned a development Sharpe of 1.83 and beat NIFTY by 9.3% a year, which is a universe effect rather than selection skill. A single random top-quintile portfolio had a median hedged Sharpe of 0.71.
- Five names supplied 48.4% of S01's profit; without them the Sharpe falls to 0.91.
- No ML model beat the best linear composite (smallest Holm-adjusted p = 0.79), and no optimiser beat equal weight after Holm correction.
- Power is low: the minimum detectable alpha (80% power) is about 11.9% a year in development and 15.9% in the holdout, so a true alpha of a few percent would usually go unnoticed.

![Equity curves and drawdowns](figures/res_01_equity_and_drawdowns.png)
![In-sample vs development vs holdout Sharpe](figures/res_11_is_vs_oos_vs_holdout.png)

All 27 figures are in `figures/`. The full write-up is `report/RESEARCH_REPORT.md`, with a self-contained summary in `report/dashboard.html` (open locally in a browser).

## Limitations

1. **Survivorship.** Results are conditional on today's constituents and the bias cannot be removed with this data. The registered stress (G6) removes stock-level drift dispersion, not the universe's level tilt, so it is a weak test.
2. **Benchmark choice.** The registered primary benchmark (NIFTY) does not separate universe premium from selection skill. The equal-weight-universe comparison is exploratory and post hoc, and did not change the verdict.
3. **Low statistical power** (see above).
4. **Data.** OCR-derived factor file; unknown dividend treatment; flat-rate costs with no market impact, borrow, futures basis or taxes; no fundamentals, liquidity or sector data; one market and 14 years dominated by a bull regime.
5. **Process.** Nine deviations from the frozen design are logged in `report/DEVIATIONS.md`. None changed a registered signal, window, parameter, test, gate or the holdout. Two were found after viewing results; before and after outputs are kept in `results/dev/_superseded_pre_tiefix/`.

## Future improvements

Point-in-time index membership to remove survivorship; benchmarking top-quintile portfolios against the equal-weight universe as the primary test; fundamentals and liquidity data; a longer, multi-market sample for statistical power. Each would be a new, separately registered study.

## Repository structure

```
quant-equity-research/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── prereg.yaml                  frozen machine-readable design; all code reads its parameters here
├── data/
│   ├── README.md                    data instructions (the data itself is not included)
│   └── raw/SHA256SUMS.txt           checksums of the original files
├── src/                             library code (data, features, signals, backtest, ml, portfolio,
│                                    statistics, risk, research, qc, prereg)
├── scripts/                         numbered pipeline, 00 to 11, plus run_holdout.py
├── tests/                           13 unit tests
├── results/
│   ├── data_audit/                  audit tables and flags
│   ├── dev/                         development-phase results (candidates, nulls, optimisers, risk)
│   ├── holdout/                     one-shot holdout outputs and run log
│   ├── final_decision_table.csv     gate-by-gate verdict
│   ├── final_summary.json
│   ├── dev_phase_complete.json      frozen decisions and SHA-256 of every development result
│   └── holdout_manifest.json        SHA-256 of the holdout outputs
├── figures/                         27 figures (eda_*, res_*, audit_*)
└── report/                          research report, pre-registration, deviation log, data audit, dashboard
```

## Setup and reproduction

Requires Python 3.12 (verified with 3.12.3) and `git`. Exact package pins are in `requirements.txt`. Ingestion from the PDFs also needs the system packages `poppler-utils` and `tesseract-ocr`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

```bash
# 1. Data: place the source files in data/raw/ (see data/README.md)
python scripts/00_ingest_raw.py            # PDFs -> CSVs (OCR passes take several minutes each)
python scripts/01_data_audit.py            # reconcile OCR, write the audit

# 2. Development phase (must run WITHOUT the holdout lock file)
python scripts/02_build_state.py
for m in ML1_RIDGE ML2_LASSO ML3_RF ML4_GBM; do python scripts/03_run_ml.py $m; done
                                           # resumable: repeat until each prints "8/8 chunks complete"
python scripts/04_dev_candidates.py
python scripts/05_dev_nulls_survivorship.py
python scripts/06_dev_optimisation.py
python scripts/07_dev_select_gates.py

# 3. Holdout: already evaluated once; its outputs are committed in results/holdout/
python scripts/run_holdout.py --dry-run    # aborts by design: "holdout already evaluated"

# 4. Reporting (post-holdout; the figure scripts need the full-sample panel)
python scripts/08_final_tables.py
touch .holdout_unlocked                    # the holdout is already on record, so unlocking is safe
python scripts/09a_eda_figures.py
python scripts/09b_research_figures.py
rm .holdout_unlocked                       # tests/test_data.py asserts the lock is absent
python scripts/10_ml_value_added.py
python scripts/11_build_report.py

python -m pytest -q tests                  # 13 tests once step 02 has built results/cache/state.pkl
git status --short results figures report  # no output = every stored result was reproduced exactly
```

After data ingestion the pipeline takes about 10 minutes on the verification machine, dominated by the Random Forest.

**Reproducibility check.** With the original data and the pinned requirements, re-running steps 01-08 and 10-11 regenerated all 33 development-phase result files and the final tables byte-for-byte, the 27 figures were byte-identical, and the 33 cached files (pipeline state plus 32 ML prediction chunks) matched `results/cache_manifest.json`. Re-ingesting `Stocks_data.pdf` reproduced the price CSV exactly, and re-running OCR pass A (Tesseract 5.3.4) reproduced its stored output; OCR pass B was not re-run.

## Audit trail

Git tags mark the stages: `prereg-v1` (design frozen) → `phase2-code-ab` → `dev-frozen-v0`, `dev-frozen-v1`, `dev-frozen` (development frozen, with two pre-holdout re-freezes) → `holdout-evaluated` → `final-report`. SHA-256 hashes of the pre-registration, every development result and every holdout output are checked in (`report/PREREG_SHA256.txt`, `results/dev_phase_complete.json`, `results/holdout_manifest.json`) and all verify against the files in this repository.

The history was rewritten once, before publication, solely to remove the third-party data files (PDFs and derived CSVs). Commit order, messages, dates and tags are unchanged, but commit hashes differ from the originals, so the commit IDs printed inside `results/holdout/holdout_run.log` and `results/dev_phase_complete.json` refer to the pre-rewrite history. File-level SHA-256 hashes are unaffected.

## Disclaimer

This is academic research, not investment advice. Results are conditional on a survivorship-biased universe, simplified cost assumptions and a single market and period, and the study itself concludes that no defensible alpha was demonstrated.
