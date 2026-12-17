from __future__ import annotations

import sys
import time
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, AppConfig
from src.data.fetcher import fetch_all_assets
from src.data.processor import process_all_assets
from src.features.build_features import build_feature_matrix
from src.optimization.regimes import build_regime_features
from src.optimization.walk_forward import run_walk_forward
from src.optimization.pstar_finder import find_p_star_fast
from src.evaluation.forecast_metrics import compute_all_metrics, compare_forecast_methods
from src.models.baselines import walk_forward_garch, fixed_p_forecast, global_p_forecast, historical_vol_forecast
from src.models.discovery import (
    correlation_analysis, univariate_regressions, power_law_regression,
    regularized_regression, random_forest_discovery,
)
from src.backtest.portfolio import (
    run_backtest_strategy, run_buy_and_hold, run_fixed_p_strategy,
    run_garch_strategy, compare_all_strategies, compute_all_backtest_metrics,
)
from src.visualization.plots import (
    plot_loss_vs_p, plot_pstar_over_time, plot_volatility_vs_pstar,
    plot_kurtosis_vs_pstar, plot_pstar_distribution, plot_pstar_by_regime,
    plot_pstar_by_horizon, plot_horizon_regime_heatmap,
    plot_forecast_error_comparison, plot_cumulative_performance,
    plot_drawdown_comparison, plot_rolling_relationship, plot_predicted_vs_observed,
)


def ensure_dirs():
    for d in ["data/raw", "data/processed", "results", "results/figures"]:
        Path(d).mkdir(parents=True, exist_ok=True)


def phase1_fetch_and_process(config: AppConfig) -> dict[str, pd.DataFrame]:
    print("=" * 60)
    print("PHASE 1: Data Fetching & Processing")
    print("=" * 60)

    raw = fetch_all_assets(
        config.data.assets,
        config.data.start_date,
        config.data.end_date,
        config.data.cache_dir,
    )

    processed = process_all_assets(raw)

    for ticker, df in processed.items():
        safe = ticker.replace("-", "_")
        df.to_parquet(f"data/processed/{safe}.parquet")

    return processed


def phase2_build_features(processed: dict[str, pd.DataFrame],
                           config: AppConfig) -> dict[str, pd.DataFrame]:
    print("\n" + "=" * 60)
    print("PHASE 2: Feature Engineering")
    print("=" * 60)

    all_features = {}
    for ticker, asset_data in processed.items():
        print(f"  Building features for {ticker}...")
        feats = build_feature_matrix(asset_data, config.features)
        regime_feats = build_regime_features(asset_data["log_return"], config.regimes.rolling_window)
        combined = pd.concat([feats, regime_feats], axis=1)
        all_features[ticker] = combined

        safe = ticker.replace("-", "_")
        combined.to_parquet(f"data/processed/{safe}_features.parquet")
        print(f"    {ticker}: {combined.shape[1]} features, {len(combined)} observations")

    return all_features


def phase3_walk_forward(processed: dict[str, pd.DataFrame],
                         config: AppConfig) -> dict[str, pd.DataFrame]:
    print("\n" + "=" * 60)
    print("PHASE 3: Walk-Forward Optimization")
    print("=" * 60)

    power_grid = np.array(config.power.grid_values)

    all_results = {}
    need_compute = False

    for ticker in processed:
        for window_name in ["expanding"] + [f"rolling_{w}" for w in config.walkforward.rolling_windows]:
            key = f"{ticker}_{window_name}"
            safe = key.replace("-", "_")
            path = f"results/{safe}_wf.parquet"
            if Path(path).exists():
                print(f"  Loading cached {key}...")
                all_results[key] = pd.read_parquet(path)
            else:
                need_compute = True

    if need_compute:
        print("  Some results missing, running walk-forward...")
        wf_results = run_walk_forward(
            processed, power_grid, config.horizons, config.walkforward,
        )
        for key, df in wf_results.items():
            safe = key.replace("-", "_")
            df.to_parquet(f"results/{safe}_wf.parquet")
            all_results[key] = df

    total = sum(len(v) for v in all_results.values())
    print(f"  Total: {len(all_results)} datasets, {total} forecast steps")
    return all_results


def phase4_find_pstar(wf_results: dict[str, pd.DataFrame],
                       processed: dict[str, pd.DataFrame],
                       config: AppConfig) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("PHASE 4: Assemble p* Dataset")
    print("=" * 60)

    all_dfs = []
    for key, wf_df in wf_results.items():
        parts = key.split("_", 1)
        ticker = parts[0] if len(parts) == 1 else key.rsplit("_", 1)[0]

        if ticker not in processed:
            for t in config.data.assets:
                if t.replace("-", "_") in key:
                    ticker = t
                    break

        asset_data = processed.get(ticker)
        if asset_data is None:
            continue

        wf_df = wf_df.copy()
        wf_df["asset"] = ticker

        if "p_star" in wf_df.columns:
            all_dfs.append(wf_df)

    if not all_dfs:
        print("  No walk-forward results found!")
        return pd.DataFrame()

    master = pd.concat(all_dfs, ignore_index=True)
    return master


def phase5_feature_merge(master: pd.DataFrame,
                          features: dict[str, pd.DataFrame]) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("PHASE 5: Merge Features with p*")
    print("=" * 60)

    merged_parts = []
    for ticker, feat_df in features.items():
        asset_master = master[master["asset"] == ticker].copy()
        if asset_master.empty:
            continue

        feat_reset = feat_df.reset_index()
        if "timestamp" in feat_reset.columns:
            merge_on = "timestamp"
        else:
            merge_on = feat_reset.columns[0]

        asset_master["timestamp"] = pd.to_datetime(asset_master["timestamp"])
        feat_reset[merge_on] = pd.to_datetime(feat_reset[merge_on])

        merged = asset_master.merge(feat_reset, on=merge_on, how="left")
        merged_parts.append(merged)

    if not merged_parts:
        return master

    result = pd.concat(merged_parts, ignore_index=True)
    print(f"  Merged dataset: {result.shape[0]} rows, {result.shape[1]} columns")
    return result


def phase6_discovery(master: pd.DataFrame) -> dict:
    print("\n" + "=" * 60)
    print("PHASE 6: p* Discovery — Functional Relationship Analysis")
    print("=" * 60)

    results = {}

    print("  Correlation analysis...")
    corr = correlation_analysis(master)
    results["correlations"] = corr
    print(f"    Top correlations:\n{corr.head(10).to_string()}")

    print("  Univariate regressions...")
    uni_reg = univariate_regressions(master)
    results["univariate_regressions"] = uni_reg
    print(f"    Top R²:\n{uni_reg.head(10)[['feature', 'r_squared', 'slope', 'p_value']].to_string()}")

    print("  Power-law regression...")
    for vol_col in ["rolling_std_21", "rolling_std_14", "ewma_vol"]:
        if vol_col in master.columns:
            plr = power_law_regression(master, vol_col=vol_col)
            results[f"power_law_{vol_col}"] = plr
            print(f"    {plr.get('form', 'N/A')}: b={plr.get('b', 'N/A'):.4f}, R²={plr.get('r_squared', 'N/A'):.4f}")

    print("  Regularized regression (Ridge)...")
    ridge = regularized_regression(master, method="ridge", alpha=1.0)
    results["ridge"] = ridge
    if "error" not in ridge:
        print(f"    CV R²: {ridge['cv_r2_mean']:.4f} ± {ridge['cv_r2_std']:.4f}")
        print(f"    Top features:\n{ridge['feature_importance'].head(10).to_string()}")

    print("  Regularized regression (Lasso)...")
    lasso = regularized_regression(master, method="lasso", alpha=0.01)
    results["lasso"] = lasso
    if "error" not in lasso:
        print(f"    CV R²: {lasso['cv_r2_mean']:.4f} ± {lasso['cv_r2_std']:.4f}")
        print(f"    Non-zero features: {lasso['n_features']}")

    print("  Random Forest discovery...")
    rf = random_forest_discovery(master, n_estimators=100)
    results["random_forest"] = rf
    if "error" not in rf:
        print(f"    CV R²: {rf['cv_r2_mean']:.4f} ± {rf['cv_r2_std']:.4f}")
        print(f"    OOB R²: {rf['oob_r2']:.4f}")
        print(f"    Top features:\n{rf['feature_importance'].head(10).to_string()}")

    return results


def phase7_baselines(processed: dict[str, pd.DataFrame],
                      config: AppConfig) -> dict[str, pd.DataFrame]:
    print("\n" + "=" * 60)
    print("PHASE 7: Baseline Models")
    print("=" * 60)

    baselines = {}

    for p_val in config.baselines_fixed_p:
        for ticker, asset_data in processed.items():
            key = f"{ticker}_fixed_p{p_val}"
            print(f"  Running {key}...")
            returns = asset_data["log_return"]
            timestamps = asset_data.index.values

            result = fixed_p_forecast(
                returns.values, timestamps, p_val, config.horizons,
                config.walkforward.primary_window, True, config.walkforward.min_train_size,
            )
            result["asset"] = ticker
            result["method"] = f"fixed_p{p_val}"
            baselines[key] = result

    for ticker, asset_data in processed.items():
        for model_type in ["garch", "gjr", "egarch"]:
            key = f"{ticker}_{model_type}"
            print(f"  Running {key}...")
            returns = asset_data["log_return"]
            timestamps = asset_data.index.values

            try:
                result = walk_forward_garch(
                    returns.values, timestamps, config.horizons,
                    config.walkforward.primary_window, True, config.walkforward.min_train_size,
                    model_type=model_type,
                )
                result["asset"] = ticker
                result["method"] = model_type
                baselines[key] = result
                print(f"    {key}: {len(result)} forecast steps")
            except Exception as e:
                print(f"    {key} failed: {e}")

    for ticker, asset_data in processed.items():
        key = f"{ticker}_global_p"
        print(f"  Running {key}...")
        returns = asset_data["log_return"]
        timestamps = asset_data.index.values
        power_grid = np.array(config.power.grid_values)

        try:
            result = global_p_forecast(
                returns.values, timestamps, power_grid, config.horizons,
                config.walkforward.primary_window, True, config.walkforward.min_train_size,
                refit_every=252,
            )
            result["asset"] = ticker
            result["method"] = "global_p"
            baselines[key] = result
            print(f"    {key}: {len(result)} forecast steps")
        except Exception as e:
            print(f"    {key} failed: {e}")

    for ticker, asset_data in processed.items():
        key = f"{ticker}_hist_vol"
        print(f"  Running {key}...")
        returns = asset_data["log_return"]
        timestamps = asset_data.index.values

        result = historical_vol_forecast(returns.values, timestamps, config.horizons)
        result["asset"] = ticker
        result["method"] = "hist_vol"
        baselines[key] = result
        print(f"    {key}: {len(result)} forecast steps")

    return baselines


def phase8_evaluate(wf_results: dict[str, pd.DataFrame],
                     baselines: dict[str, pd.DataFrame],
                     config: AppConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    print("\n" + "=" * 60)
    print("PHASE 8: Forecast Evaluation")
    print("=" * 60)

    all_metrics = []

    print(f"  Evaluating {len(wf_results)} walk-forward + {len(baselines)} baseline datasets...")

    for key, wf_df in wf_results.items():
        for h in config.horizons:
            subset = wf_df[wf_df["horizon"] == h].dropna(subset=["M_t_pstar", "realized_target"])
            if len(subset) < 10:
                continue

            metrics = compute_all_metrics(subset["M_t_pstar"].values, subset["realized_target"].values)
            metrics["method"] = f"adaptive_p_{key}"
            metrics["horizon"] = h
            metrics["asset"] = key.split("_")[0]
            all_metrics.append(metrics)

    print(f"  Adaptive-p metrics: {len(all_metrics)} rows so far...")

    for key, base_df in baselines.items():
        for h in config.horizons:
            subset_h = base_df[base_df["horizon"] == h]
            forecast_col = "forecast" if "forecast" in subset_h.columns else "M_t"
            target_col = "realized" if "realized" in subset_h.columns else "realized_target"
            subset = subset_h.dropna(subset=[forecast_col, target_col])
            if len(subset) < 10:
                continue

            metrics = compute_all_metrics(subset[forecast_col].values, subset[target_col].values)
            metrics["method"] = key
            metrics["horizon"] = h
            metrics["asset"] = key.split("_")[0]
            all_metrics.append(metrics)

    metrics_df = pd.DataFrame(all_metrics)
    print(f"  Metrics complete: {len(metrics_df)} method x horizon combinations")
    print(metrics_df.groupby("asset")[["mae", "rmse", "qlike"]].mean().round(6).to_string())

    dm_tests = []
    assets = list(set(r.split("_")[0] for r in list(wf_results.keys()) + list(baselines.keys())))
    for asset in assets:
        for h in config.horizons:
            method_results = {}
            for key, wf_df in wf_results.items():
                if not key.startswith(asset):
                    continue
                subset = wf_df[wf_df["horizon"] == h].dropna(subset=["M_t_pstar", "realized_target"])
                if len(subset) >= 10:
                    method_results[f"adaptive_{key}"] = subset.set_index("timestamp")

            for key, base_df in baselines.items():
                if not key.startswith(asset):
                    continue
                fc = "forecast" if "forecast" in base_df.columns else "M_t"
                tc = "realized" if "realized" in base_df.columns else "realized_target"
                subset = base_df[base_df["horizon"] == h].dropna(subset=[fc, tc])
                if len(subset) >= 10:
                    method_results[key] = subset.set_index("timestamp")

            if len(method_results) >= 2:
                dm = compare_forecast_methods(method_results)
                if not dm.empty:
                    dm["asset"] = asset
                    dm_tests.append(dm)

    dm_df = pd.concat(dm_tests, ignore_index=True) if dm_tests else pd.DataFrame()
    print(f"  DM tests complete: {len(dm_df)} pairwise comparisons")
    if not dm_df.empty:
        sig = dm_df[dm_df["p_value"] < 0.05]
        print(f"  Significant at 5%: {len(sig)}/{len(dm_df)}")

    return metrics_df, dm_df


def phase9_visualization(master: pd.DataFrame, metrics_df: pd.DataFrame,
                          wf_results: dict, baselines: dict,
                          processed: dict, config: AppConfig):
    print("\n" + "=" * 60)
    print("PHASE 9: Visualization")
    print("=" * 60)

    fig_dir = config.figures_dir

    for asset in config.data.assets:
        safe = asset.replace("-", "_")
        print(f"  Generating figures for {asset}...")

        for h in config.horizons:
            subset = master[(master["asset"] == asset) & (master["horizon"] == h)]
            if subset.empty:
                continue

            plot_pstar_over_time(subset, asset, h, fig_dir)
            plot_pstar_distribution(subset, asset, h, fig_dir)
            plot_pstar_by_regime(subset, asset, h, regime_col="regime_3", figures_dir=fig_dir)
            plot_volatility_vs_pstar(subset, asset, h, figures_dir=fig_dir)
            plot_kurtosis_vs_pstar(subset, asset, h, figures_dir=fig_dir)
            plot_rolling_relationship(subset, asset, h, figures_dir=fig_dir)

        plot_pstar_by_horizon(master[master["asset"] == asset], asset, fig_dir)
        plot_horizon_regime_heatmap(master[master["asset"] == asset], asset, figures_dir=fig_dir)

    print("  Visualization complete.")


def phase10_save_results(master: pd.DataFrame, discovery_results: dict,
                          metrics_df: pd.DataFrame, dm_df: pd.DataFrame,
                          config: AppConfig):
    print("\n" + "=" * 60)
    print("PHASE 10: Save Results")
    print("=" * 60)

    master.to_parquet(config.output.master_dataset if hasattr(config, 'output') else "results/master_pstar_dataset.parquet", index=False)

    if "correlations" in discovery_results:
        discovery_results["correlations"].to_csv("results/pstar_relationships.csv", index=False)
    if "univariate_regressions" in discovery_results:
        discovery_results["univariate_regressions"].to_csv("results/univariate_regressions.csv", index=False)

    metrics_df.to_csv("results/forecast_results.csv", index=False)

    if not dm_df.empty:
        dm_df.to_csv("results/statistical_tests.csv", index=False)

    for name, result in discovery_results.items():
        if isinstance(result, dict) and "feature_importance" in result:
            result["feature_importance"].to_csv(f"results/feature_importance_{name}.csv")

    print("  All results saved to results/")


def main():
    t_start = time.time()
    ensure_dirs()

    config = load_config()

    print("Adaptive Power Volatility Research")
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Assets: {config.data.assets}")
    print(f"Power grid: {len(config.power.grid_values)} values")
    print(f"Horizons: {config.horizons}")

    processed = phase1_fetch_and_process(config)

    features = phase2_build_features(processed, config)

    wf_results = phase3_walk_forward(processed, config)

    master = phase4_find_pstar(wf_results, processed, config)

    if not master.empty:
        master = phase5_feature_merge(master, features)

        discovery = phase6_discovery(master)

        baselines = phase7_baselines(processed, config)

        metrics_df, dm_df = phase8_evaluate(wf_results, baselines, config)

        phase9_visualization(master, metrics_df, wf_results, baselines, processed, config)

        phase10_save_results(master, discovery, metrics_df, dm_df, config)

    t_end = time.time()
    print(f"\n{'=' * 60}")
    print(f"COMPLETED in {t_end - t_start:.1f} seconds")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
