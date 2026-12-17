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
5. **For forecasting volatility, fixed `p = 2` (variance) still wins at h ≥ 7.** It beats the equation, hybrid, linear-quantile and XGBoost-quantile `p*` models by about 19–26% MAE.
6. **The horizon law is not stable over time.** Fitted before 2021, the slope is b = −0.39; refitted after 2021, b = +0.03.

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
*Volatility-forecast MAE across all methods (fixed p = 0.5/1/2, equation `p*`, hybrid `p*`).*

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

### Volatility-forecast MAE (mean across horizons)

| Method | BTC-USD | ETH-USD | SOL-USD |
|--------|---------|---------|---------|
| **fixed p = 2.0** | **0.062** | **0.078** | 0.100 |
| fixed p = 1.0 | 0.068 | 0.086 | 0.109 |
| equation `p*` | 0.072 | 0.091 | 0.106 |
| hybrid `p*` | 0.073 | 0.085 | **0.104** |
| fixed p = 0.5 | 0.071 | 0.090 | 0.115 |

### Per-horizon MAE, BTC-USD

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

The relationships are real but **descriptive rather than predictive**. Horizon, drawdown and regime explain why `p*` moves. However, `p*` moves slowly, and the deviations from `p = 2` cannot be predicted well enough to beat plain variance for forecasting at horizons of a week or more.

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
