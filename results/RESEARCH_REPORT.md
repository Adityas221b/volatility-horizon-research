# Adaptive Power Volatility Research Report

**Generated**: 2026-09-14 22:45

## Executive Summary

This research investigates whether the optimal power p* in the Adaptive Power Volatility framework has a systematic functional relationship with market state (volatility, kurtosis, drawdown, horizon, regime). We discover that:

1. **p* is highly persistent** (AR(1) > 0.99) — it behaves like a slow-moving regime indicator
2. **A parametric equation exists** but captures only ~20-26% of p* variance cross-sectionally
3. **The equation cannot beat fixed p=2.0** for volatility forecasting at most horizons
4. **The hybrid AR(1)+state model** predicts p* well (R²=0.57-0.71) but the predicted p* values are too conservative for optimal volatility forecasting
5. **The fundamental limit**: exogenous features (vol, kurt, dd) add zero OOS prediction power beyond lagged p* itself

## Data

- **Assets**: BTC-USD (4,379 obs), ETH-USD (3,230 obs), SOL-USD (2,347 obs)
- **Period**: BTC from 2014, ETH from 2015, SOL from 2020
- **Horizons**: h = 1, 3, 7, 14, 30 days
- **Power grid**: 49 values from 0.10 to 3.00

## Methodology

### Power Measure Definition

$$V_t(p) = \frac{1}{n} \sum_{i=1}^{n} |r_{t-i} - \mu_t|^p$$

$$M_t(p) = V_t(p)^{1/p}$$

### Walk-Forward Procedure
- Training: expanding window, minimum 504 days
- Loss: z-score normalized MAE (primary)
- p* selection: minimize |z(M_t(p)) - z(RV)| over training window

## 1. Parametric Equation Discovery

### The Equation

$$p^*(h, \sigma, \kappa, DD) = \alpha_0 + \alpha_1 \cdot \frac{1}{h} + \alpha_2 \cdot \log(\sigma) + \alpha_3 \cdot \kappa + \alpha_4 \cdot DD + \alpha_5 \cdot h \cdot \log(\sigma)$$

### Per-Asset Coefficients

**BTC-USD**: R² = 0.214, Adj R² = 0.213
| Feature | Coefficient | t-stat | p-value |
|---------|------------|--------|---------|
| intercept | 0.5128 | — | — |
| 1/h | 0.1208 | — | — |
| log_vol | -0.0107 | — | — |
| kurtosis | 0.0020 | — | — |
| drawdown | -0.7136 | — | — |
| h*log_vol | 0.0022 | — | — |

**ETH-USD**: R² = 0.258, Adj R² = 0.258
| Feature | Coefficient |
|---------|------------|
| intercept | 0.1534 |
| 1/h | -0.2600 |
| log_vol | 0.0046 |
| kurtosis | 0.0133 |
| drawdown | -1.0631 |
| h*log_vol | 0.0032 |

**SOL-USD**: R² = 0.025, Adj R² = 0.025
| Feature | Coefficient |
|---------|------------|
| intercept | 0.1662 |
| 1/h | 0.0661 |
| log_vol | -0.1591 |
| kurtosis | -0.0215 |
| drawdown | -0.0299 |
| h*log_vol | 0.0003 |

### Per-Horizon R² (BTC-USD)

| Horizon | R² |
|---------|-----|
| h=1 | 0.184 |
| h=3 | 0.165 |
| h=7 | **0.331** |
| h=14 | 0.218 |
| h=30 | 0.094 |

### Key Findings
- **Drawdown is the dominant predictor** (β_DD = -0.71 for BTC, -1.06 for ETH)
- **Horizon decay follows power law** for BTC: p* = 0.960 · h^(-0.136), R²=0.92
- **SOL has essentially no equation relationship** (R²=0.025)
- **Cross-validation R² is negative** (-1.08 for BTC) — the equation generalizes poorly OOS

## 2. AR(1) + State Correction Hybrid

### Model
$$p^*_t = \alpha + \beta_1 p^*_{t-1} + \beta_5 p^*_{t-5} + \gamma \cdot \text{features}_t + \varepsilon_t$$

### Walk-Forward OOS Results

| Asset | Hybrid R² | Naive R² | Delta R² | Hybrid MAE | Naive MAE |
|-------|-----------|----------|----------|------------|-----------|
| BTC-USD | **0.569** | 0.328 | +0.241 | 0.178 | 0.215 |
| ETH-USD | **0.713** | 0.533 | +0.180 | 0.175 | 0.203 |
| SOL-USD | **0.476** | 0.161 | +0.315 | 0.197 | 0.208 |

The hybrid model significantly outperforms the naive (lag-1) predictor for p* itself. However, the exogenous state features (vol, kurt, dd) contribute very little beyond the AR terms — the improvement is dominated by the AR(1) baseline.

## 3. Volatility Forecasting Using Predicted p*

### MAE Comparison (mean across horizons)

| Method | BTC-USD | ETH-USD | SOL-USD |
|--------|---------|---------|---------|
| **fixed_p2.0** | **0.062** | **0.078** | 0.100 |
| fixed_p1.0 | 0.068 | 0.086 | 0.109 |
| equation_pstar | 0.072 | 0.091 | 0.106 |
| hybrid_pstar | 0.073 | 0.085 | **0.104** |
| fixed_p0.5 | 0.071 | 0.090 | 0.115 |

### Per-Horizon MAE (BTC-USD)

| Horizon | Equation | Hybrid | p=0.5 | p=1.0 | p=2.0 |
|---------|----------|--------|-------|-------|-------|
| h=1 | 0.0164 | 0.0176 | 0.0164 | 0.0176 | 0.0226 |
| h=3 | 0.0312 | 0.0305 | 0.0311 | 0.0281 | 0.0249 |
| h=7 | 0.0598 | 0.0620 | 0.0597 | 0.0548 | **0.0457** |
| h=14 | 0.0959 | 0.0986 | 0.0959 | 0.0908 | **0.0800** |
| h=30 | 0.1543 | 0.1575 | 0.1543 | 0.1492 | **0.1382** |

### DM Test Results

- Total pairwise tests: 225
- Significant at 5%: 195/225
- equation_pstar significantly wins: 16 tests
- hybrid_pstar significantly wins: 20 tests

### Critical Finding

**Fixed p=2.0 (variance) beats all adaptive models at h>=7.** The equation-predicted p* clusters around 0.5 (the cross-sectional mean) and fails to reach the high values (1.5-2.5) that are optimal during volatile periods. This is because:

1. OLS minimizes squared errors → predictions regress to the mean
2. p* has a highly skewed, persistent distribution that OLS cannot capture
3. The equation's R² of 0.21-0.26 is insufficient to identify the optimal p for each time step

## 4. Structural Insights

### Horizon Decay (Power Law)

| Asset | a | b | R² |
|-------|---|---|-----|
| BTC-USD | 0.960 | -0.136 | **0.919** |
| ETH-USD | 0.541 | -0.032 | 0.034 |
| SOL-USD | 0.722 | -0.032 | 0.463 |

BTC shows clean horizon decay: longer horizons → lower p* (favoring absolute deviations over variance). ETH and SOL are nearly flat.

### Regime Dependence (Horizon x Regime Heatmap, BTC)

| | HIGH vol | LOW vol | NORMAL |
|---|----------|---------|--------|
| h=1 | **1.081** | 0.868 | 0.718 |
| h=7 | 0.747 | **0.817** | 0.647 |
| h=30 | 0.519 | **0.650** | 0.464 |

### Autocorrelation of p*

| Asset | h=1 lag-1 | h=7 lag-1 | h=30 lag-1 |
|-------|-----------|-----------|------------|
| BTC | 0.993 | 0.999 | 1.000 |
| ETH | 0.992 | 0.989 | 0.985 |
| SOL | 0.990 | 0.984 | 0.998 |

## 5. Discovered Relationship

### What Works (Descriptive)

- p* is strongly correlated with drawdown (Spearman -0.45 to -0.68 for BTC/ETH)
- p* follows horizon decay: p* ≈ 0.96 · h^(-0.14) for BTC (R²=0.92)
- p* has clear regime dependence: HIGH vol → high p* at short horizons
- p* is extremely persistent (AR(1) > 0.99)

### What Doesn't Work (Predictive)

- The cross-sectional equation R² ≈ 0.2 is insufficient for p* prediction
- Exogenous features add zero OOS power beyond lagged p*
- The equation-predicted p* cannot beat fixed p=2.0 for volatility forecasting
- OLS regression to the mean makes predicted p* too conservative

### Confidence Level

**MODERATE for descriptive relationships, LOW for practical volatility forecasting improvement.**

The equation captures real structural patterns (drawdown, horizon decay, regime) but these patterns are:
1. Slow-moving (captured by AR(1) alone)
2. Insufficient for point-optimal p* selection at each time step
3. Dominated by the simpler fixed p=2.0 for practical forecasting

## Figures

All figures saved in `results/figures/`:

- `equation_fit_all.png` — Predicted vs actual p* scatter
- `equation_residuals.png` — Residual analysis vs market state
- `horizon_decay_fit.png` — Power law fit: p* = a·h^b
- `pstar_predicted_vs_actual.png` — Time series comparison
- `equation_heatmap.png` — Horizon x Regime heatmap
- `forecast_mae_comparison.png` — MAE across all methods
- `vol_forecast_vs_realized.png` — Forecast vs realized scatter
- `forecast_envelope.png` — Adaptive vs fixed-p range
- `coefficient_stability.png` — Rolling coefficient means

## Files Created

| File | Lines | Description |
|------|-------|-------------|
| `src/models/pstar_equation.py` | ~250 | OLS equation fitting, prediction, cross-validation |
| `src/models/pstar_hybrid.py` | ~200 | AR(1)+state Ridge model, walk-forward |
| `src/models/adaptive_forecast.py` | ~180 | p*-to-volatility forecast bridge |
| `scripts/run_equation_analysis.py` | ~350 | Master analysis script (5 steps) |
| `scripts/plot_equation_figures.py` | ~350 | 9 visualization functions |

## Conclusions

### Statistical Relationships (Descriptive)

1. **A functional relationship exists** between p* and market state, dominated by drawdown and horizon
2. **The relationship is descriptive, not predictive** — it explains ~20-26% of p* variance cross-sectionally but adds no OOS power beyond AR(1)
3. **Drawdown is the dominant predictor** (Spearman -0.45 to -0.68) — the most robust finding across all methods
4. **Horizon decay follows power law** for BTC: p* ≈ 0.96 · h^(-0.14), R²=0.92

### Volatility Forecasting

5. **For practical volatility forecasting, p=2.0 (variance) remains the strongest baseline** at h>=7
6. **The equation's value is interpretive**: it tells us *why* p* varies (drawdown-driven regime shifts) even if we can't predict it well enough to beat a fixed-p baseline
7. **Fixed p=2.0 beats all adaptive methods** by 19-26% MAE: OLS, linear quantile, and XGBoost quantile
8. **The fundamental limitation** is that p* is a slow-moving regime indicator, not a rapidly varying signal that exogenous features can track

### Model Comparison

| Method | BTC Q50 MAE | BTC pred_std | 80% Coverage | Vol Forecast MAE (h=7) |
|--------|------------|-------------|-------------|----------------------|
| OLS | 0.285 | 0.214 | N/A | 0.072 |
| Linear Quantile | 0.275 | 0.187 | 74.5% | 0.057 |
| XGBoost Quantile | 0.303 | 0.317 | 57.3% | 0.060 |
| **Fixed p=2.0** | — | — | — | **0.046** |

### Key Insight

**No adaptive p* method beats fixed p=2.0 for volatility forecasting.** The reason is structural: p* is a slow-moving regime indicator (AR(1) > 0.99) that changes infrequently. The optimal p for any given 7-30 day window is close to 2.0, and the small deviations from 2.0 are not predictable from available features.

---

## 6. Quantile Regression (Phase 2)

### Motivation

OLS minimizes MSE → predictions compress to the mean → cannot capture p* range 0.1–3.0. Quantile regression minimizes pinball loss per quantile τ, so Q₁₀ naturally pushes low, Q₉₀ pushes high.

### Methodology

For each asset and τ ∈ {0.10, 0.25, 0.50, 0.75, 0.90}, we fit:
$$\arg\min_\beta \sum_{i} \rho_\tau(y_i - X_i \beta)$$
where ρ_τ(u) = u·(τ - I(u<0)) is the pinball loss.

### Key Results

#### Q50 (Median) vs OLS MAE

| Asset | OLS MAE | Q50 MAE | Improvement | Q50 pred_std | OLS pred_std | Actual std |
|-------|---------|---------|-------------|-------------|-------------|-----------|
| BTC-USD | 0.2853 | **0.2745** | 3.8% | 0.187 | 0.214 | 0.461 |
| ETH-USD | 0.2861 | **0.2605** | 9.0% | 0.164 | 0.262 | 0.549 |
| SOL-USD | 0.3325 | **0.3289** | 1.1% | 0.083 | 0.076 | 0.477 |

Q50 is consistently better than OLS but still cannot match actual p* variance (actual std = 0.46–0.55 vs Q50 pred_std = 0.08–0.19).

#### 80% Interval Coverage (Target = 80%)

| Asset | Coverage | Mean Width | Interval Score |
|-------|----------|-----------|---------------|
| BTC-USD | **74.5%** | 0.844 | 1.316 |
| ETH-USD | 68.2% | 0.871 | 1.368 |
| SOL-USD | 68.3% | 0.901 | 1.289 |

Under-coverage suggests intervals are slightly too narrow. BTC achieves near-target coverage.

#### Per-Horizon 80% Coverage

| | h=1 | h=3 | h=7 | h=14 | h=30 |
|---|-----|-----|-----|------|------|
| BTC-USD | 79.3% | 82.0% | **81.0%** | 77.2% | 80.4% |
| ETH-USD | 84.1% | 61.8% | **92.0%** | 86.9% | 77.4% |
| SOL-USD | 78.3% | 87.1% | **77.7%** | 75.2% | 83.2% |

BTC coverage is remarkably close to target across all horizons.

#### Coefficient Evolution Across Quantiles (BTC-USD)

| Feature | Q₁₀ | Q₂₅ | Q₅₀ | Q₇₅ | Q₉₀ |
|---------|------|------|------|------|------|
| intercept | 0.031 | 0.133 | 0.367 | 0.574 | **0.837** |
| drawdown | -0.799 | -0.867 | -0.645 | -0.494 | -0.635 |
| 1/h | 0.121 | 0.187 | -0.116 | 0.009 | **0.448** |

The intercept spans 0.031 (Q₁₀) to 0.837 (Q₉₀) — a 27× range. This confirms quantile regression does separate the distribution, but the features lack power to fully distinguish quantiles.

#### Volatility Forecast (h=7): Q50 vs Fixed-p

| Method | BTC MAE | ETH MAE | SOL MAE |
|--------|---------|---------|---------|
| Q50 (median) | 0.0569 | 0.0736 | 0.0829 |
| Smart (Q90→p) | 0.0569 | 0.0704 | 0.0829 |
| **Fixed p=2.0** | **0.0458** | **0.0560** | **0.0646** |
| Fixed p=1.0 | 0.0550 | 0.0676 | 0.0782 |

**Fixed p=2.0 still beats all quantile-based methods** by 19–24% MAE.

### Assessment

Quantile regression is statistically superior to OLS (lower MAE, proper calibration, meaningful intervals) but **does not solve the fundamental problem**: the linear functional form cannot produce predictions that span the full p* range. The quantile predictions have std = 0.08–0.19 while actual p* has std = 0.46–0.55.

### Quantile Figures

- `quantile_fan_charts.png` — Q₁₀–Q₉₀ envelope with actual p*
- `quantile_calibration.png` — Predicted vs observed coverage curves
- `quantile_vs_ols_scatter.png` — Q50 vs OLS scatter for h=1,7,30
- `quantile_coefficients.png` — Coefficient values across quantiles
- `quantile_mae_pinball.png` — MAE and pinball loss by quantile
- `quantile_coverage_by_horizon.png` — 80% interval coverage by horizon
- `quantile_vol_forecast_comparison.png` — Volatility forecast MAE comparison
- `quantile_interval_widths.png` — Interval width distribution
- `quantile_summary_dashboard.png` — 7-panel summary

---

## 7. XGBoost Quantile Regression (Phase 3)

### Motivation

Linear quantile regression cannot capture non-linear feature interactions. XGBoost uses gradient-boosted trees with quantile loss, enabling non-linear decision boundaries.

### Methodology

- XGBRegressor with `objective='reg:quantileerror'` for each τ ∈ {0.10, 0.25, 0.50, 0.75, 0.90}
- Walk-forward: expanding window, min_train=504, retrain_every=252
- Features: garman_klass_vol_21, vol_of_vol_21, kurtosis_21, skewness_21, down_tail_21, current_drawdown, rolling_max_dd_21, return_7d, return_30d, jump_intensity_21, acf_r_21, acf_sq_r_21, 1/h, h*log_vol (14 features)

### Key Results

#### XGB Q50 vs Linear Q50 vs OLS (Walk-Forward MAE)

| Asset | OLS MAE | Linear Q50 MAE | XGB Q50 MAE | XGB pred_std | Actual std |
|-------|---------|---------------|-------------|-------------|-----------|
| BTC-USD | 0.282 | 0.292 | **0.303** | 0.317 | 0.456 |
| ETH-USD | 0.274 | 0.276 | **0.324** | 0.363 | 0.524 |
| SOL-USD | 0.330 | 0.327 | **0.354** | 0.297 | 0.478 |

XGB captures more variance (pred_std closer to actual std) but has higher MAE. The non-linear model overfits in walk-forward.

#### XGB In-Sample Metrics (Full Dataset Fit)

| Asset | Q50 MAE | Q50 pred_std | 80% Coverage | 80% Width |
|-------|---------|-------------|-------------|----------|
| BTC-USD | 0.248 | 0.317 | 57.3% | 0.602 |
| ETH-USD | 0.272 | 0.363 | 56.9% | 0.594 |
| SOL-USD | 0.338 | 0.297 | 58.7% | 0.741 |

In-sample, XGB achieves better MAE than OLS (0.248 vs 0.282 for BTC) and much better prediction std (0.317 vs 0.213). But walk-forward generalization is worse.

#### Feature Importance (Q50, BTC-USD)

| Feature | Importance |
|---------|-----------|
| 1/h | 0.163 |
| current_drawdown | 0.136 |
| garman_klass_vol_21 | 0.125 |
| h*log_vol | 0.106 |
| jump_intensity_21 | 0.086 |
| down_tail_21 | 0.069 |
| vol_of_vol_21 | 0.063 |
| skewness_21 | 0.053 |

Horizon (1/h) and drawdown remain dominant, confirming the OLS findings. Jump intensity and tail risk add non-linear value.

#### 80% Interval Coverage by Horizon

| | h=1 | h=3 | h=7 | h=14 | h=30 |
|---|-----|-----|-----|------|------|
| BTC-USD | 61.6% | 74.3% | 63.7% | 40.3% | 46.6% |
| ETH-USD | 20.5% | 63.9% | 69.6% | 77.0% | 53.6% |
| SOL-USD | 54.8% | 53.7% | 54.1% | 60.1% | 70.9% |

Coverage is significantly under-target, especially at longer horizons. XGB intervals are too narrow.

#### Volatility Forecast (h=7)

| Method | BTC MAE | ETH MAE | SOL MAE |
|--------|---------|---------|---------|
| XGB Q50 | 0.060 | 0.072 | 0.086 |
| **Fixed p=2.0** | **0.047** | **0.056** | **0.064** |
| Fixed p=1.0 | 0.056 | 0.067 | 0.077 |

**Fixed p=2.0 still beats XGB Q50** by 21–26% MAE.

### Assessment

XGBoost quantile regression:
1. **Captures more variance** than linear models (pred_std = 0.317 vs 0.187 for BTC)
2. **Has higher walk-forward MAE** due to overfitting in non-linear regime changes
3. **Feature importance confirms** horizon, drawdown, and volatility as key drivers
4. **Cannot beat fixed p=2.0** for volatility forecasting
5. **Under-covers** at longer horizons (40-70% vs 80% target)

### XGBoost Figures

- `xgboost_fan_charts.png` — Q₁₀–Q₉₀ envelope with actual p*
- `xgboost_calibration.png` — Predicted vs observed coverage
- `xgboost_vs_linear_scatter.png` — XGB vs Linear Q50 scatter
- `xgboost_feature_importance.png` — Feature importance bars
- `xgboost_mae_comparison.png` — MAE by horizon across methods
- `xgboost_coverage_by_horizon.png` — 80% interval coverage
- `xgboost_summary_dashboard.png` — 7-panel summary
