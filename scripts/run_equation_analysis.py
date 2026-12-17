from __future__ import annotations

import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.pstar_equation import (
    fit_pstar_equation,
    fit_pstar_equation_per_horizon,
    cross_validate_equation,
    predict_pstar_from_equation,
    fit_full_equation_pipeline,
)
from src.models.pstar_hybrid import (
    prepare_hybrid_features,
    walk_forward_hybrid,
    compute_hybrid_coefficients_summary,
)
from src.models.adaptive_forecast import (
    adaptive_pstar_forecast,
    fixed_p_forecast_from_grid,
    evaluate_equation_vs_baselines,
    generate_envelope_forecast,
)
from src.evaluation.forecast_metrics import compute_all_metrics, compare_forecast_methods


ASSETS = ["BTC-USD", "ETH-USD", "SOL-USD"]
HORIZONS = [1, 3, 7, 14, 30]
MIN_TRAIN = 504
MU_WINDOW = 252
RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"


def ensure_dirs():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_master() -> pd.DataFrame:
    path = RESULTS_DIR / "master_pstar_dataset.parquet"
    if not path.exists():
        print(f"ERROR: {path} not found. Run the main pipeline first.")
        sys.exit(1)
    df = pd.read_parquet(path)
    print(f"Loaded master dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def step1_fit_equations(master: pd.DataFrame) -> dict:
    print("\n" + "=" * 70)
    print("STEP 1: Parametric Equation Fitting")
    print("=" * 70)

    pipeline_result = fit_full_equation_pipeline(master)

    for asset, res in pipeline_result["per_asset"].items():
        overall = res["overall"]
        cv = res["cross_validation"]
        print(f"\n  {asset}:")
        print(f"    Formula: {overall['formula']}")
        print(f"    R-squared: {overall['r_squared']:.4f}")
        print(f"    Adj R-squared: {overall['adj_r_squared']:.4f}")
        print(f"    CV R2: {cv['mean_r2']:.4f} +/- {cv['std_r2']:.4f}")
        print(f"    CV MAE: {cv['mean_mae']:.4f} +/- {cv['std_mae']:.4f}")
        print(f"    N obs: {overall['n_obs']}")

        print(f"    Per-horizon R-squared:")
        for h, h_res in sorted(res["per_horizon"].items()):
            print(f"      h={h:2d}: R2={h_res['r_squared']:.4f}")

    coeff_df = pipeline_result["coefficients_summary"]
    coeff_df.to_csv(RESULTS_DIR / "pstar_equation_coefficients.csv", index=False)
    print(f"\n  Coefficients saved to {RESULTS_DIR / 'pstar_equation_coefficients.csv'}")

    return pipeline_result


def step2_hybrid_model(master: pd.DataFrame) -> dict:
    print("\n" + "=" * 70)
    print("STEP 2: AR(1) + State Correction Hybrid Model (Walk-Forward)")
    print("=" * 70)

    predictions, coefs = walk_forward_hybrid(
        master, min_train=MIN_TRAIN, alpha=1.0,
        include_lags=True, include_state=True,
    )

    summary = compute_hybrid_coefficients_summary(coefs)
    if not summary.empty:
        print(f"\n  Coefficient stability:")
        print(summary.to_string())

    predictions.to_csv(RESULTS_DIR / "hybrid_predictions.csv", index=False)

    if not predictions.empty:
        print(f"\n  Hybrid model predictions: {len(predictions)} rows")
        for asset in predictions["asset"].unique():
            mask = predictions["asset"] == asset
            sub = predictions[mask].dropna(subset=["p_star_actual", "p_star_hybrid"])
            if len(sub) > 0:
                actuals = sub["p_star_actual"].values
                hybrid = sub["p_star_hybrid"].values
                naive = sub["p_star_lag1"].values
                valid = ~np.isnan(naive)
                if valid.sum() > 0:
                    r2_h = 1 - np.sum((actuals[valid] - hybrid[valid]) ** 2) / np.sum((actuals[valid] - actuals[valid].mean()) ** 2)
                    r2_n = 1 - np.sum((actuals[valid] - naive[valid]) ** 2) / np.sum((actuals[valid] - actuals[valid].mean()) ** 2)
                    mae_h = np.mean(np.abs(actuals[valid] - hybrid[valid]))
                    mae_n = np.mean(np.abs(actuals[valid] - naive[valid]))
                    print(f"  {asset}: Hybrid R2={r2_h:.4f}  Naive R2={r2_n:.4f}  "
                          f"Hybrid MAE={mae_h:.4f}  Naive MAE={mae_n:.4f}  n={valid.sum()}")

    return {"predictions": predictions, "coefficients": coefs, "summary": summary}


def step3_volatility_forecasts(
    master: pd.DataFrame,
    equation_result: dict,
    hybrid_result: dict,
    processed: dict[str, pd.DataFrame],
) -> dict:
    print("\n" + "=" * 70)
    print("STEP 3: Volatility Forecasts Using Predicted p*")
    print("=" * 70)

    all_forecasts = {}

    for ticker in ASSETS:
        if ticker not in processed:
            print(f"  WARNING: {ticker} not in processed data")
            continue

        asset_data = processed[ticker]
        returns = asset_data["log_return"].values
        timestamps = asset_data.index.values

        master_asset = master[master["asset"] == ticker]
        if master_asset.empty:
            continue

        eq_combined = equation_result["combined_df"]
        eq_asset = eq_combined[eq_combined["asset"] == ticker].copy()

        eq_pred = pd.DataFrame({
            "time_index": eq_asset["time_index"].values,
            "horizon": eq_asset["horizon"].values,
            "p_star_predicted": eq_asset["p_star_predicted"].values,
        })

        eq_forecast = adaptive_pstar_forecast(
            returns, timestamps, eq_pred, HORIZONS,
            mu_window=MU_WINDOW, method_name="equation_pstar",
        )
        eq_forecast["asset"] = ticker
        all_forecasts[f"{ticker}_equation_pstar"] = eq_forecast
        print(f"  {ticker} equation forecast: {len(eq_forecast)} rows")

        hybrid_pred = hybrid_result["predictions"]
        hybrid_asset = hybrid_pred[hybrid_pred["asset"] == ticker].copy()
        hyb_pred = pd.DataFrame({
            "time_index": hybrid_asset["time_index"].values,
            "horizon": hybrid_asset["horizon"].values,
            "p_star_hybrid": hybrid_asset["p_star_hybrid"].values,
        })

        hyb_forecast = adaptive_pstar_forecast(
            returns, timestamps, hyb_pred, HORIZONS,
            mu_window=MU_WINDOW, method_name="hybrid_pstar",
        )
        hyb_forecast["asset"] = ticker
        all_forecasts[f"{ticker}_hybrid_pstar"] = hyb_forecast
        print(f"  {ticker} hybrid forecast: {len(hyb_forecast)} rows")

        for p_val in [0.5, 1.0, 2.0]:
            fixed_fc = fixed_p_forecast_from_grid(
                returns, timestamps, p_val, HORIZONS, mu_window=MU_WINDOW,
            )
            fixed_fc["asset"] = ticker
            all_forecasts[f"{ticker}_fixed_p{p_val}"] = fixed_fc
        print(f"  {ticker} fixed-p baselines: done")

        envelope = generate_envelope_forecast(
            returns, timestamps, eq_pred, HORIZONS, mu_window=MU_WINDOW,
        )
        envelope["asset"] = ticker
        all_forecasts[f"{ticker}_envelope"] = envelope
        print(f"  {ticker} envelope: {len(envelope)} rows")

    return all_forecasts


def step4_evaluate(all_forecasts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    print("\n" + "=" * 70)
    print("STEP 4: Forecast Evaluation")
    print("=" * 70)

    metrics_rows = []

    for name, df in all_forecasts.items():
        asset = name.split("_")[0]
        for h in df["horizon"].unique():
            subset = df[df["horizon"] == h].dropna(subset=["forecast", "realized"])
            if len(subset) < 10:
                continue
            metrics = compute_all_metrics(subset["forecast"].values, subset["realized"].values)
            metrics["method"] = name
            metrics["asset"] = asset
            metrics["horizon"] = h
            metrics_rows.append(metrics)

    metrics_df = pd.DataFrame(metrics_rows)

    print("\n  Summary by method:")
    summary = metrics_df.groupby(["method"]).agg({
        "mae": "mean",
        "rmse": "mean",
        "qlike": "mean",
        "correlation": "mean",
        "oos_r_squared": "mean",
    }).round(6)
    print(summary.to_string())

    print("\n  Summary by asset x method:")
    for asset in ASSETS:
        asset_df = metrics_df[metrics_df["asset"] == asset]
        if not asset_df.empty:
            print(f"\n  --- {asset} ---")
            asset_summary = asset_df.groupby(["method"]).agg({
                "mae": "mean",
                "rmse": "mean",
                "qlike": "mean",
            }).round(6)
            print(asset_summary.to_string())

    print("\n  Summary by horizon:")
    horizon_summary = metrics_df.groupby(["horizon", "method"])["mae"].mean().unstack(0).round(6)
    print(horizon_summary.to_string())

    metrics_df.to_csv(RESULTS_DIR / "equation_forecast_results.csv", index=False)
    print(f"\n  Results saved to {RESULTS_DIR / 'equation_forecast_results.csv'}")

    return metrics_df


def step5_dm_tests(all_forecasts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    print("\n" + "=" * 70)
    print("STEP 5: Diebold-Mariano Pairwise Tests")
    print("=" * 70)

    dm_results = []

    for asset in ASSETS:
        asset_forecasts = {k: v for k, v in all_forecasts.items() if k.startswith(asset)}
        if len(asset_forecasts) < 2:
            continue

        method_names = list(asset_forecasts.keys())

        for i in range(len(method_names)):
            for j in range(i + 1, len(method_names)):
                m1, m2 = method_names[i], method_names[j]
                df1 = asset_forecasts[m1].dropna(subset=["forecast", "realized"])
                df2 = asset_forecasts[m2].dropna(subset=["forecast", "realized"])

                common = df1.merge(df2, on=["timestamp", "horizon"], suffixes=("_1", "_2"))
                if len(common) < 10:
                    continue

                for h in common["horizon"].unique():
                    mask = common["horizon"] == h
                    e1 = (common.loc[mask, "forecast_1"] - common.loc[mask, "realized_1"]).values
                    e2 = (common.loc[mask, "forecast_2"] - common.loc[mask, "realized_2"]).values

                    d = e1 ** 2 - e2 ** 2
                    n = len(d)
                    d_mean = np.mean(d)
                    gamma_0 = np.var(d, ddof=1)
                    var_d = gamma_0 / n

                    if var_d > 0:
                        dm_stat = d_mean / np.sqrt(var_d)
                        from scipy import stats
                        p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))
                    else:
                        dm_stat = 0.0
                        p_value = 1.0

                    from src.evaluation.forecast_metrics import mae
                    mae_1 = mae(common.loc[mask, "forecast_1"].values, common.loc[mask, "realized_1"].values)
                    mae_2 = mae(common.loc[mask, "forecast_2"].values, common.loc[mask, "realized_2"].values)

                    dm_results.append({
                        "asset": asset,
                        "method_1": m1,
                        "method_2": m2,
                        "horizon": h,
                        "n_obs": n,
                        "dm_stat": dm_stat,
                        "p_value": p_value,
                        "mae_1": mae_1,
                        "mae_2": mae_2,
                    })

    dm_df = pd.DataFrame(dm_results)
    if not dm_df.empty:
        sig = dm_df[dm_df["p_value"] < 0.05]
        print(f"  Total DM tests: {len(dm_df)}")
        print(f"  Significant at 5%: {len(sig)}/{len(dm_df)}")

        eq_methods = [m for m in dm_df["method_1"].unique() if "equation" in m or "hybrid" in m]
        for em in eq_methods:
            eq_wins = sig[(sig["method_1"] == em) & (sig["mae_1"] < sig["mae_2"]) |
                          (sig["method_2"] == em) & (sig["mae_2"] < sig["mae_1"])]
            print(f"  {em} significantly wins: {len(eq_wins)} tests")

        dm_df.to_csv(RESULTS_DIR / "equation_dm_tests.csv", index=False)

    return dm_df


def main():
    t_start = time.time()
    ensure_dirs()

    print("=" * 70)
    print("EQUATION ANALYSIS: Parametric p* and Volatility Forecasting")
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    master = load_master()

    processed = {}
    for ticker in ASSETS:
        safe = ticker.replace("-", "_")
        path = Path(f"data/processed/{safe}.parquet")
        if path.exists():
            processed[ticker] = pd.read_parquet(path)
            print(f"  Loaded {ticker}: {len(processed[ticker])} obs")

    eq_result = step1_fit_equations(master)
    hybrid_result = step2_hybrid_model(master)

    if not processed:
        print("ERROR: No processed data found.")
        sys.exit(1)

    all_forecasts = step3_volatility_forecasts(master, eq_result, hybrid_result, processed)
    metrics_df = step4_evaluate(all_forecasts)
    dm_df = step5_dm_tests(all_forecasts)

    print("\n" + "=" * 70)
    print("STEP 6: Save All Results")
    print("=" * 70)

    eq_result["combined_df"].to_parquet(RESULTS_DIR / "equation_predictions.parquet", index=False)
    hybrid_result["predictions"].to_csv(RESULTS_DIR / "hybrid_predictions.csv", index=False)
    if not hybrid_result["summary"].empty:
        hybrid_result["summary"].to_csv(RESULTS_DIR / "hybrid_coefficients_summary.csv", index=False)
    for name, df in all_forecasts.items():
        safe = name.replace("/", "_").replace("\\", "_")
        df.to_csv(RESULTS_DIR / f"forecast_{safe}.csv", index=False)

    t_end = time.time()
    print(f"\n  All results saved to {RESULTS_DIR}/")
    print(f"  Completed in {t_end - t_start:.1f} seconds")


if __name__ == "__main__":
    main()
