from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional


def mae(forecast: np.ndarray, actual: np.ndarray) -> float:
    return float(np.mean(np.abs(forecast - actual)))


def rmse(forecast: np.ndarray, actual: np.ndarray) -> float:
    return float(np.sqrt(np.mean((forecast - actual) ** 2)))


def qlike(forecast: np.ndarray, actual: np.ndarray) -> float:
    f = np.maximum(forecast, 1e-300)
    a = np.maximum(actual, 1e-300)
    return float(np.mean(np.log(f ** 2 / a) + a / f ** 2))


def correlation(forecast: np.ndarray, actual: np.ndarray) -> float:
    return float(np.corrcoef(forecast, actual)[0, 1])


def bias(forecast: np.ndarray, actual: np.ndarray) -> float:
    return float(np.mean(forecast - actual))


def out_of_sample_r_squared(forecast: np.ndarray, actual: np.ndarray) -> float:
    ss_res = np.sum((forecast - actual) ** 2)
    naive = np.mean(actual)
    ss_tot = np.sum((actual - naive) ** 2)
    if ss_tot == 0:
        return np.nan
    return float(1 - ss_res / ss_tot)


def compute_all_metrics(forecast: np.ndarray, actual: np.ndarray) -> dict:
    return {
        "mae": mae(forecast, actual),
        "rmse": rmse(forecast, actual),
        "qlike": qlike(forecast, actual),
        "correlation": correlation(forecast, actual),
        "bias": bias(forecast, actual),
        "oos_r_squared": out_of_sample_r_squared(forecast, actual),
    }


def diebold_mariano_test(
    errors_1: np.ndarray,
    errors_2: np.ndarray,
    h: int = 1,
) -> dict:
    d = errors_1 ** 2 - errors_2 ** 2
    n = len(d)
    d_mean = np.mean(d)

    gamma_0 = np.var(d, ddof=1)
    gamma_sum = 0.0
    for k in range(1, h):
        gamma_k = np.cov(d[k:], d[:-k], ddof=1)[0, 1] if len(d) > k else 0
        gamma_sum += 2 * (1 - k / h) * gamma_k

    var_d = (gamma_0 + gamma_sum) / n
    if var_d <= 0:
        var_d = gamma_0 / n

    if var_d <= 0:
        return {"dm_stat": 0.0, "p_value": 1.0}

    dm_stat = d_mean / np.sqrt(var_d)
    from scipy import stats
    p_value = 2 * (1 - stats.norm.cdf(abs(dm_stat)))

    return {
        "dm_stat": float(dm_stat),
        "p_value": float(p_value),
    }


def compare_forecast_methods(
    results_dict: dict[str, pd.DataFrame],
    forecast_col: str = "forecast",
    actual_col: str = "realized",
    horizon_col: str = "horizon",
) -> pd.DataFrame:
    comparisons = []

    normalized: dict[str, pd.DataFrame] = {}
    for k, df in results_dict.items():
        df = df.copy()
        if forecast_col not in df.columns:
            for alt in ("M_t", "M_t_pstar"):
                if alt in df.columns:
                    df = df.rename(columns={alt: forecast_col})
                    break
        if actual_col not in df.columns:
            for alt in ("realized_target", "realized"):
                if alt in df.columns:
                    df = df.rename(columns={alt: actual_col})
                    break
        if forecast_col in df.columns and actual_col in df.columns:
            normalized[k] = df

    methods = list(normalized.keys())

    for i in range(len(methods)):
        for j in range(i + 1, len(methods)):
            m1, m2 = methods[i], methods[j]
            df1 = normalized[m1].dropna(subset=[forecast_col, actual_col]).reset_index()
            df2 = normalized[m2].dropna(subset=[forecast_col, actual_col]).reset_index()

            common = df1.merge(df2, on=["timestamp", horizon_col], suffixes=("_1", "_2"))

            if len(common) < 10:
                continue

            for h in common[horizon_col].unique():
                mask = common[horizon_col] == h
                e1 = (common.loc[mask, f"{forecast_col}_1"] - common.loc[mask, f"{actual_col}_1"]).values
                e2 = (common.loc[mask, f"{forecast_col}_2"] - common.loc[mask, f"{actual_col}_2"]).values

                dm = diebold_mariano_test(e1, e2, h=h)

                comparisons.append({
                    "method_1": m1,
                    "method_2": m2,
                    "horizon": h,
                    "n_obs": len(e1),
                    "dm_stat": dm["dm_stat"],
                    "p_value": dm["p_value"],
                    "mae_1": mae(common.loc[mask, f"{forecast_col}_1"].values, common.loc[mask, f"{actual_col}_1"].values),
                    "mae_2": mae(common.loc[mask, f"{forecast_col}_2"].values, common.loc[mask, f"{actual_col}_2"].values),
                })

    return pd.DataFrame(comparisons)


def compare_equation_vs_baselines(
    equation_results: dict[str, pd.DataFrame],
    baseline_results: dict[str, pd.DataFrame],
    horizons: list[int],
) -> pd.DataFrame:
    comparisons = []

    for eq_name, eq_df in equation_results.items():
        for bl_name, bl_df in baseline_results.items():
            if not eq_name.split("_")[0] == bl_name.split("_")[0]:
                continue

            eq_fc = "forecast" if "forecast" in eq_df.columns else "M_t"
            eq_tc = "realized" if "realized" in eq_df.columns else "realized_target"
            bl_fc = "forecast" if "forecast" in bl_df.columns else "M_t"
            bl_tc = "realized" if "realized" in bl_df.columns else "realized_target"

            eq_norm = eq_df.rename(columns={eq_fc: "forecast", eq_tc: "realized"})
            bl_norm = bl_df.rename(columns={bl_fc: "forecast", bl_tc: "realized"})

            common = eq_norm.merge(bl_norm, on=["timestamp", "horizon"], suffixes=("_eq", "_bl"))
            if len(common) < 10:
                continue

            for h in horizons:
                mask = common["horizon"] == h
                subset = common[mask]
                if len(subset) < 10:
                    continue

                e1 = (subset["forecast_eq"] - subset["realized_eq"]).values
                e2 = (subset["forecast_bl"] - subset["realized_bl"]).values
                dm = diebold_mariano_test(e1, e2, h=h)

                comparisons.append({
                    "method_equation": eq_name,
                    "method_baseline": bl_name,
                    "horizon": h,
                    "n_obs": len(subset),
                    "dm_stat": dm["dm_stat"],
                    "dm_p_value": dm["p_value"],
                    "mae_equation": mae(subset["forecast_eq"].values, subset["realized_eq"].values),
                    "mae_baseline": mae(subset["forecast_bl"].values, subset["realized_bl"].values),
                    "rmse_equation": rmse(subset["forecast_eq"].values, subset["realized_eq"].values),
                    "rmse_baseline": rmse(subset["forecast_bl"].values, subset["realized_bl"].values),
                    "wins_equation": mae(subset["forecast_eq"].values, subset["realized_eq"].values) <
                                     mae(subset["forecast_bl"].values, subset["realized_bl"].values),
                })

    return pd.DataFrame(comparisons)


def pinball_loss(forecast: np.ndarray, actual: np.ndarray, tau: float) -> float:
    error = actual - forecast
    return float(np.mean(np.where(error >= 0, tau * error, (tau - 1) * error)))


def interval_score(
    lower: np.ndarray, upper: np.ndarray, actual: np.ndarray, alpha: float = 0.20,
) -> float:
    width = upper - lower
    penalty_lower = np.where(actual < lower, 2 / alpha * (lower - actual), 0)
    penalty_upper = np.where(actual > upper, 2 / alpha * (actual - upper), 0)
    return float(np.mean(width + penalty_lower + penalty_upper))


def quantile_coverage(actual: np.ndarray, predicted_quantile: np.ndarray) -> float:
    return float(np.mean(actual <= predicted_quantile))


def compute_quantile_metrics(
    actual: np.ndarray, predicted: np.ndarray, tau: float,
) -> dict:
    valid = ~np.isnan(predicted) & ~np.isnan(actual)
    a, p = actual[valid], predicted[valid]
    if len(a) == 0:
        return {}
    return {
        "pinball_loss": pinball_loss(p, a, tau),
        "coverage": quantile_coverage(a, p),
        "mae": mae(p, a),
        "rmse": rmse(p, a),
        "bias": bias(p, a),
        "n_obs": len(a),
        "pred_mean": float(p.mean()),
        "pred_std": float(p.std()),
        "actual_mean": float(a.mean()),
        "actual_std": float(a.std()),
    }
