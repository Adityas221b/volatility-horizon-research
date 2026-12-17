# Why p = 2 "won": the forecasts were in the wrong units (Dec 2026 re-run)

Script: `scripts/redo_forecast_eval.py`. Outputs: `forecast_metrics_corrected.csv`,
`dm_tests_corrected.csv`, `mae_by_power.json`, `figures/`.

## What was wrong

1. **The forecast never matched the target's units.** In `src/models/adaptive_forecast.py` the
   forecast for every horizon is the raw 1-day measure `M_t(p)`, computed from the past 252 days.
   The target is h-day realised volatility, `sqrt(sum of h squared returns)`, which grows roughly
   like `sqrt(h)`. On BTC the original p = 2 forecast averaged 1.46x realised volatility at h = 1,
   but only 0.43x at h = 7 and 0.19x at h = 30. Every method was the same number at every horizon.
2. **So MAE rewarded whichever forecast was biggest.** `M_t(p)` rises with p (power-mean
   inequality), so p = 2 beat p = 1 and p = 0.5 simply by being the largest. Scored the original
   way over the whole grid, the "best" p at h >= 7 is **3.0**, the top edge of the grid, for all
   three assets. The original comparison stopped at p = 2, so p = 2 looked like the winner.
3. **p\* was chosen without units but used with them.** `find_pstar_from_surface` picks p\* on
   z-scored values, which ignores scale. Its p\* (mostly below 1) was then plugged in raw, which made
   the forecast even smaller. Before the fix, the equation-p\* forecast had a *higher* correlation
   with realised volatility than p = 2 (BTC h = 7: 0.323 against 0.301) but a worse MAE.
4. **There was a small look-ahead in choosing p\*.** The training targets `realized[i]` for the last
   h-1 days before t use returns after t. This made p\* look slightly *better* than it was, so it
   does not explain the loss, but it should be fixed.

## The fix

Each forecast is put into the target's units using only past data:
`f_t = beta_t * M_t(p)`, where `log beta_t` is the mean of `log RV_i - log M_i` over pairs whose
target was fully observed by t (i + h <= t). All methods are scored on the same dates
(t >= 756; BTC n = 3,593, ETH 2,444, SOL 1,561 per horizon). p\*-adaptive picks, at each t, the p
whose calibrated forecasts had the lowest out-of-sample MAE so far. EWMA and HAR are calibrated
the same way, as standard benchmarks.

## Results after the fix

**MAE (lower is better).**

| | BTC h=1 | h=7 | h=30 | ETH h=1 | h=7 | h=30 | SOL h=1 | h=7 | h=30 |
|---|---|---|---|---|---|---|---|---|---|
| original method, raw p = 2 | 0.0224 | 0.0472 | 0.1423 | 0.0264 | 0.0563 | 0.1720 | 0.0299 | 0.0637 | 0.1948 |
| fixed p = 2, calibrated | 0.0170 | 0.0328 | 0.0566 | 0.0199 | 0.0362 | 0.0634 | 0.0228 | 0.0390 | 0.0682 |
| fixed p = 1, calibrated | 0.0168 | 0.0326 | 0.0583 | 0.0198 | 0.0356 | 0.0613 | 0.0227 | 0.0380 | 0.0631 |
| p\*-adaptive, calibrated | 0.0168 | 0.0327 | 0.0588 | 0.0197 | 0.0360 | 0.0632 | 0.0227 | 0.0382 | 0.0636 |
| HAR (1/5/22 days) | 0.0163 | 0.0294 | 0.0525 | 0.0194 | 0.0343 | 0.0587 | 0.0220 | 0.0398 | 0.0849 |
| HAR + p = 1 measure | 0.0162 | 0.0292 | 0.0528 | 0.0195 | 0.0342 | 0.0576 | 0.0222 | 0.0365 | 0.0666 |

- **Fixing the units cuts forecast error by 25-65%** for every method. Most of the reported
  "error" was the unit mismatch, not the choice of p.
- **Once the units are fixed, p = 2 is not the best power at any horizon for any asset.** The
  in-sample best calibrated p for BTC rises with horizon: 0.10, 0.85, 1.35, 1.65 and 1.75 for
  h = 1, 3, 7, 14 and 30. ETH's best p is 0.1-1.0 and SOL's is 0.1-0.8.
- **Out of sample, p = 1 beats p = 2** (Diebold-Mariano, Newey-West variance):
  - significantly at h = 1 and 3 for all three assets;
  - at h = 7 for ETH;
  - at every horizon for SOL.
  - For BTC at h = 14-30, p = 2 is slightly better, but not significantly.
- **Choosing p adaptively adds little over just using p = 1.** It beats p = 2 significantly only
  for BTC at h = 1, ETH at h = 1 and SOL at h = 3 and h = 30.
- **The bigger weakness is the 252-day window, not p.** HAR, which uses the last 1, 5 and 22 days,
  beats every 252-day measure for BTC and ETH. For SOL at h >= 7, the low-power measure does
  better, and adding the p = 1 measure to HAR improves on HAR significantly (h = 3-30).

## Adaptive power vs p = 2 at every horizon from 1 to 30 days

Script: `scripts/pooled_horizon_test.py`. Outputs: `adaptive_vs_p2_h1_30.csv`,
`pooled_tests_h1_30.csv`, `figures/adaptive_vs_p2_by_horizon.png`.

| Asset | Lower MAE at | Significantly better (5%) | Significantly worse | MAE change |
|-------|--------------|---------------------------|---------------------|------------|
| BTC | 8 / 30 horizons (h = 1-8) | h = 1, 2 | none | -1.3% to +3.8% |
| ETH | 30 / 30 | h = 1 | none | -1.4% to -0.1% |
| SOL | 30 / 30 | h = 2-4, 21-23, 27-30 | none | -0.4% to -6.9% |

**Pooled tests.** Each horizon's loss difference was divided by its p = 2 MAE, then averaged over
h = 1-30 for each date and tested with Newey-West (lag 30). Results:

| Scope | Adaptive vs p = 2 | p-value |
|-------|-------------------|---------|
| SOL | -3.7% | 0.096 |
| ETH | -0.7% | 0.69 |
| BTC | +1.5% | 0.49 |
| All three, full samples | +0.8% | 0.74 |
| All three, common dates only (May 2022 - Aug 2026) | -2.0% | 0.028 |

The last row is one of two pooling choices, so treat it as secondary.

**Defensible claim:** once the units are fixed, the adaptive power was never significantly worse
than p = 2 at any horizon from 1 to 30 days. It was significantly better at 1-2 days for BTC and
ETH, and for SOL at short and long horizons (up to 6.9% lower MAE). For BTC beyond about 8 days,
p = 2 was marginally, but not significantly, better. The data do not support "the adaptive power
beats p = 2 at every horizon."

## Still to check

- The "naive lag-1 R^2" for p\* (0.33 for BTC) does not fit the reported lag-1 autocorrelation
  of 0.98-1.00. This was not investigated here.
- The p\* rule should be re-fitted on a calibrated loss, without the look-ahead in item 4.
- The power measure could be computed over shorter windows (for example 22 or 63 days), or
  added to HAR, which is where it shows real value.
