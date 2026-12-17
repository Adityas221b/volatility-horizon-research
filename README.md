# Volatility Horizon Research: Adaptive Power Volatility for Crypto

Research code, experiments and results that test one question: **is there a systematic rule for the "best" power `p*` to use when measuring volatility, and does it depend on the forecast horizon and on market state?**

Volatility is usually measured with squared returns (`p = 2`, variance) or absolute returns (`p = 1`). This project generalises that to any power `p` and, for each date and horizon, finds the `p*` whose measure best tracks future realised volatility. It then asks whether `p*` can be explained or predicted from the horizon, volatility, kurtosis, drawdown and regime, and whether a predicted `p*` gives better volatility forecasts than a fixed `p`.

- **Assets:** BTC-USD (4,379 daily obs, from 2014), ETH-USD (3,230, from 2015), SOL-USD (2,347, from 2020), plus out-of-sample checks on other crypto, FX, equity, bond and commodity series
- **Horizons:** h = 1, 3, 7, 14, 30 days
- **Power grid:** 49 values from 0.10 to 3.00
- **Method:** walk-forward evaluation (expanding window, at least 504 training days), with Diebold-Mariano tests, bootstrap confidence intervals and Monte Carlo null models

## Power measure

$$V_t(p) = \frac{1}{n} \sum_{i=1}^{n} |r_{t-i} - \mu_t|^p, \qquad M_t(p) = V_t(p)^{1/p}$$

`p*` is the power whose z-scored `M_t(p)` is closest to z-scored realised volatility over the training window.

## Headline findings

1. **`p*` falls with horizon for BTC, following a power law:** `p*(h) ≈ 0.96 · h^(-0.136)`, R² = 0.92 on the mean `p*` per horizon. ETH (R² = 0.03) and SOL (R² = 0.46) are much flatter.
2. **`p*` is very persistent** (lag-1 autocorrelation 0.98–1.00). It behaves like a slow-moving regime indicator.
3. **Drawdown is the strongest state driver** (coefficient −0.71 for BTC, −1.06 for ETH; Spearman −0.45 to −0.68).
4. **Predicting `p*` works, but only through its own lags.** An AR(1) + state model reaches out-of-sample R² of 0.57 (BTC), 0.71 (ETH) and 0.48 (SOL), yet the state features add almost nothing beyond lagged `p*`.
5. **Once forecasts are scored in the right units, variance (`p = 2`) is not the best power.** The original evaluation compared a 1-day measure with h-day realised volatility, which made `p = 2` look best (see [Corrected forecast evaluation](#corrected-forecast-evaluation-dec-2026)). After the fix, the adaptive power was **never significantly worse than `p = 2` at any horizon from 1 to 30 days**. It was significantly better at 1–2 days for BTC and ETH, and for SOL at both short and long horizons (up to 7% lower MAE at one month). For BTC beyond about a week, `p = 2` was marginally (not significantly) better.
6. **The horizon law is not stable over time.** Fitted before 2021, the slope is b = −0.39; refitted after 2021, b = +0.03.

## Corrected forecast evaluation (Dec 2026)

The first version of this study concluded that fixed `p = 2` beat every adaptive-power model at horizons of a week or more. Re-checking the evaluation found that this came from a bug in how the forecasts were scored, not from the data.

**What was wrong.**
- **The forecast and the target were in different units.** The forecast for every horizon h was the raw 1-day measure `M_t(p)`, but the target was h-day realised volatility, `sqrt(sum of h squared returns)`, which grows roughly like `sqrt(h)`. On BTC the old `p = 2` forecast averaged 1.46× realised volatility at h = 1, but only 0.43× at h = 7 and 0.19× at h = 30.
- **So MAE simply rewarded the largest forecast.** `M_t(p)` rises with p, so `p = 2` beat lower powers by being bigger. Scored the old way over the full grid, the "best" p at h ≥ 7 is 3.0, the top of the grid, for all three assets.
- **`p*` was chosen without units but used with them.** It was picked on z-scored values, which are scale-free, and then plugged in raw.
- **There was a small look-ahead in picking `p*`.** The last h − 1 training targets overlapped the forecast window. This flattered `p*` slightly, so it does not explain the loss.

**The fix.** Each forecast is put into the target's units using only past data, `f_t = β_t · M_t(p)`, where `log β_t` is the mean of `log RV − log M` over pairs whose target was fully observed by t. The adaptive power picks, at each date, the p whose calibrated forecasts have had the lowest out-of-sample MAE so far. All methods are scored on the same dates, and HAR and EWMA are calibrated the same way as benchmarks. Code: [`scripts/redo_forecast_eval.py`](scripts/redo_forecast_eval.py) and [`scripts/pooled_horizon_test.py`](scripts/pooled_horizon_test.py). Full write-up: [`results/redo/FINDINGS.md`](results/redo/FINDINGS.md).

![BTC MAE by power, original vs corrected](results/redo/figures/btc_mae_by_power_raw_vs_calibrated.png)
*BTC forecast MAE against the power p. Top: the original scoring, where the best p climbs to the top of the grid because larger forecasts are closer to an h-day target. Bottom: after calibration, the best p is below 2 at every horizon and rises with horizon (0.10, 0.85, 1.35, 1.65, 1.75 for h = 1, 3, 7, 14, 30).*

![Adaptive power vs p = 2 at every horizon](results/redo/figures/adaptive_vs_p2_by_horizon.png)
*Change in MAE of the adaptive power relative to `p = 2` at every horizon from 1 to 30 days (below 0: adaptive is better). Circles mark Diebold–Mariano p < 0.05.*

**Adaptive power vs `p = 2`, every horizon h = 1–30** ([`adaptive_vs_p2_h1_30.csv`](results/redo/adaptive_vs_p2_h1_30.csv))

| Asset | Lower MAE at | Significantly better (5%) | Significantly worse | MAE change |
|-------|--------------|---------------------------|---------------------|------------|
| BTC-USD | 8 / 30 horizons (h = 1–8) | h = 1, 2 | none | −1.3% to +3.8% |
| ETH-USD | 30 / 30 | h = 1 | none | −1.4% to −0.1% |
| SOL-USD | 30 / 30 | h = 2–4, 21–23, 27–30 | none | −0.4% to −6.9% |

**Pooled over all 30 horizons** (each horizon's loss difference scaled by its `p = 2` MAE, then averaged; Newey–West, lag 30; [`pooled_tests_h1_30.csv`](results/redo/pooled_tests_h1_30.csv)): SOL −3.7% (p = 0.096), ETH −0.7% (p = 0.69), BTC +1.5% (p = 0.49), and all three assets together over their full samples +0.8% (p = 0.74). Restricted to May 2022 – Aug 2026, when all three assets are scored, the adaptive power is 2.0% better (p = 0.028). This is one of two pooling choices, so it is a secondary result, not the headline.

**Against standard models.** HAR, built from the last 1, 5 and 22 days, beats every 252-day power measure for BTC and ETH, so the long window matters more than the choice of p. For SOL at h ≥ 7 the low-power measure has lower MAE than HAR, and adding the `p = 1` measure to HAR improves on HAR significantly at h = 3–30.

## Key figures

### The horizon law against null models

![Horizon law vs Monte Carlo DGPs](figures/mc_horizon_law.png)
*BTC's actual `p*(h)` (black) and the `0.95·h^(-0.13)` law (red dashed), compared with 5–95% bands from four simulated data-generating processes (i.i.d. Gaussian, Student-t(4), shuffled returns, GARCH bootstrap).*

![BTC actual vs predicted p*](results/figures/btc_horizon_power_actual_vs_predicted.png)
*BTC's walk-forward `p*` over time at each horizon (black) against the fixed horizon-power rule (red dashed).*

![Horizon exponents across assets](reports/reference_hub/img/N1_horizon_exponents.png)
*The fitted horizon exponent `b` in `p*(h) = a·h^b` for each asset, with 90% confidence intervals. Most crypto assets have b < 0; EUR/USD and a few altcoins have b > 0.*

### Robustness and stability

![Top-3 robustness experiments](figures/top3_experiments.png)
*Left: bootstrap distribution of the slope `b` before and after 2021. Middle: mean `p*` against tail heaviness (Student-t ν) in simulations, with BTC marked. Right: simulated pre- vs post-2021 slopes under regime-switching and GARCH models.*

![Out-of-sample calibration by year](figures/calibrate_law.png)
*Year-by-year out-of-sample `p*(h)` for BTC (black), with 95% bands, against laws fitted only on earlier years.*

![Bagged p* by year](figures/pstar_v2_btc.png)
*Bagged `p*(h)` per year on a wider power grid (0.02–6.0), compared with a constant, an expanding power law and the published `0.95·h^(-0.13)` rule.*

### Forecasting performance

![Forecast MAE comparison](results/figures/forecast_mae_comparison.png)
*Volatility-forecast MAE across all methods (fixed p = 0.5/1/2, equation `p*`, hybrid `p*`) from the original evaluation. These forecasts were in the wrong units; see [Corrected forecast evaluation](#corrected-forecast-evaluation-dec-2026).*

![Quantile regression summary](results/figures/quantile_summary_dashboard.png)
*Summary of the linear quantile-regression model for `p*`: fan charts, calibration, coefficients and forecast error.*

![XGBoost summary](results/figures/xgboost_summary_dashboard.png)
*Summary of the XGBoost quantile model: fan charts, calibration, feature importance and coverage by horizon.*

![Network log-ARCH accuracy](reports/reference_hub/img/N3_accuracy.png)
*Network log-ARCH extension: forecast loss (RMSFE, MAFE, QLIKE) of the network variants relative to a univariate log-ARCH model (below 1 is better).*

### Structure of p*

![Horizon x regime heatmap](results/figures/equation_heatmap.png)
*Mean `p*` by horizon and volatility regime.*

![Horizon decay fit](results/figures/horizon_decay_fit.png)
*Power-law fit of mean `p*` against horizon for each asset.*

More figures, per asset and per horizon (p* over time, distributions, regime splits, kurtosis/volatility scatters), are in [`results/figures/`](results/figures/).

## Results

All numbers below come from [`results/RESEARCH_REPORT.md`](results/RESEARCH_REPORT.md) and the summary files in [`results/`](results/).

> **Note:** the volatility-forecast MAE figures in this section (the two MAE tables and the last column of the model comparison) come from the original evaluation, where the forecast and the target were in different units. They are kept for the record. Use the [corrected evaluation](#corrected-forecast-evaluation-dec-2026) instead. The `p*` prediction, power-law and regime tables are not affected by that bug.

### Volatility-forecast MAE (mean across horizons, original evaluation)

| Method | BTC-USD | ETH-USD | SOL-USD |
|--------|---------|---------|---------|
| **fixed p = 2.0** | **0.062** | **0.078** | 0.100 |
| fixed p = 1.0 | 0.068 | 0.086 | 0.109 |
| equation `p*` | 0.072 | 0.091 | 0.106 |
| hybrid `p*` | 0.073 | 0.085 | **0.104** |
| fixed p = 0.5 | 0.071 | 0.090 | 0.115 |

### Per-horizon MAE, BTC-USD (original evaluation)

| Horizon | Equation | Hybrid | p = 0.5 | p = 1.0 | p = 2.0 |
|---------|----------|--------|---------|---------|---------|
| h = 1 | **0.0164** | 0.0176 | **0.0164** | 0.0176 | 0.0226 |
| h = 3 | 0.0312 | 0.0305 | 0.0311 | 0.0281 | **0.0249** |
| h = 7 | 0.0598 | 0.0620 | 0.0597 | 0.0548 | **0.0457** |
| h = 14 | 0.0959 | 0.0986 | 0.0959 | 0.0908 | **0.0800** |
| h = 30 | 0.1543 | 0.1575 | 0.1543 | 0.1492 | **0.1382** |

Across 225 pairwise Diebold-Mariano tests, 195 are significant at 5%.

### Predicting p* itself (walk-forward, out of sample)

| Asset | Hybrid R² | Naive (lag-1) R² | Hybrid MAE | Naive MAE |
|-------|-----------|------------------|------------|-----------|
| BTC-USD | **0.569** | 0.328 | 0.178 | 0.215 |
| ETH-USD | **0.713** | 0.533 | 0.175 | 0.203 |
| SOL-USD | **0.476** | 0.161 | 0.197 | 0.208 |

### Model comparison, BTC

| Method | Q50 MAE of `p*` | 80% interval coverage | Vol-forecast MAE (h = 7) |
|--------|-----------------|-----------------------|--------------------------|
| OLS equation | 0.285 | — | 0.072 |
| Linear quantile | 0.275 | 74.5% | 0.057 |
| XGBoost quantile | 0.303 | 57.3% | 0.060 |
| **Fixed p = 2.0** | — | — | **0.046** |

### Horizon power law

| Asset | a | b | R² |
|-------|---|---|----|
| BTC-USD | 0.960 | −0.136 | **0.919** |
| ETH-USD | 0.541 | −0.032 | 0.034 |
| SOL-USD | 0.722 | −0.032 | 0.463 |

Applying the fixed BTC law `p(h) = 0.960·h^(-0.136)` to every walk-forward observation from 2016-02 to 2026-08 (N = 19,225) gives MAE 0.323, RMSE 0.446 and R² 0.064, with 77.6% of predictions within 0.5 of the actual `p*` ([`btc_horizon_power_law_summary.json`](results/btc_horizon_power_law_summary.json)).

In the Monte Carlo null test (30 replications per model, h = 1 to 30), the share of simulated slopes at least as negative as BTC's (b = −0.139) was 3.3% under a GARCH bootstrap, 16.7% for shuffled returns, 36.7% for i.i.d. Student-t(4) and 43.3% for i.i.d. Gaussian ([`mc_horizon_law_summary.json`](results/mc_horizon_law_summary.json)).

### Regime dependence, BTC (mean p*)

| | HIGH vol | LOW vol | NORMAL |
|---|----------|---------|--------|
| h = 1 | **1.081** | 0.868 | 0.718 |
| h = 7 | 0.747 | **0.817** | 0.647 |
| h = 30 | 0.519 | **0.650** | 0.464 |

### Bottom line

Horizon, drawdown and regime explain why `p*` moves, and `p*` moves slowly. Once forecasts are evaluated in the correct units, lower powers beat variance: the adaptive power was never significantly worse than `p = 2` from 1 to 30 days, and was significantly better at short horizons and for SOL. The gain from adapting p over time is small, and plain `p = 1` does about as well. The larger limitation is the 252-day window: short-memory models such as HAR forecast BTC and ETH better, while for SOL the power measure adds information beyond HAR.

## How to run

```bash
pip install -r requirements.txt
pip install xgboost        # needed for the XGBoost scripts

# Full pipeline: download data, build features, walk-forward p*, baselines, backtests, figures
python scripts/run_full_pipeline.py

# Individual studies
python scripts/run_equation_analysis.py        # parametric p* equation + hybrid model
python scripts/plot_equation_figures.py
python scripts/validate_quantile.py            # linear quantile regression
python scripts/plot_quantile_figures.py
python scripts/validate_xgboost.py             # XGBoost quantile regression
python scripts/plot_xgboost_figures.py
python scripts/test_btc_horizon_power_law.py   # fixed horizon law vs walk-forward p*
python scripts/mc_horizon_law.py               # Monte Carlo null models
python scripts/validity_checks.py              # leakage-free and alternative-measure checks
python scripts/generate_report.py              # writes results/RESEARCH_REPORT.md

# Corrected forecast evaluation (Dec 2026), outputs in results/redo/
python scripts/redo_forecast_eval.py           # unit-calibrated forecasts, HAR/EWMA benchmarks, DM tests
python scripts/pooled_horizon_test.py          # adaptive vs p = 2 at every h = 1..30, pooled tests
```

Settings (assets, horizons, power grid, window sizes) are in [`config/settings.yaml`](config/settings.yaml). Data is fetched with `yfinance`; the processed parquet files used for the results are in `data/`.

## Repository structure

```
config/                 settings.yaml (assets, horizons, power grid, walk-forward settings)
data/
  raw/                  downloaded daily prices (BTC, ETH, SOL)
  processed/            cleaned returns and feature matrices
  unseen/               extra assets for out-of-sample checks (FX pairs; equity, bond and commodity ETFs)
src/
  data/                 fetching and processing
  features/             volatility, distribution, jump, momentum, dependence and power measures
  optimization/         p* finder, walk-forward engine, regime features
  models/               baselines (GARCH, fixed p), p* equation, hybrid, quantile, XGBoost, state analysis
  evaluation/           forecast metrics and Diebold-Mariano tests
  backtest/             portfolio backtests
  visualization/        plotting helpers
scripts/                analysis, validation and plotting entry points
  volstudy/             which volatility model makes a market maker the most money (1-minute data)
  regime_trader/        exploratory trading bots built on the regime ideas
experiments/
  network_logarch/      network log-ARCH extension (cross-asset spillovers)
figures/                headline figures
results/                CSV/JSON/parquet outputs, RESEARCH_REPORT.md, results/figures/
reports/                LaTeX write-ups, summary PDFs and a reference hub with figures
```
