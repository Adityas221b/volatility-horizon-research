from __future__ import annotations

import numpy as np
import pandas as pd
from ..features.power_measures import compute_M_single


def predict_volatility_from_pstar(
    returns: np.ndarray,
    predicted_pstar: float,
    mu_window: int = 252,
) -> float:
    lookback = min(mu_window, len(returns))
    window = returns[-lookback:]
    mu = window.mean()
    p = np.clip(predicted_pstar, 0.1, 3.0)
    return compute_M_single(window, mu, p)


def adaptive_pstar_forecast(
    returns: np.ndarray,
    timestamps: np.ndarray,
    predicted_pstars: pd.DataFrame,
    horizons: list[int],
    mu_window: int = 252,
    method_name: str = "equation_pstar",
) -> pd.DataFrame:
    n = len(returns)
    results = []

    pstar_map = {}
    for _, row in predicted_pstars.iterrows():
        t_idx = row["time_index"] if "time_index" in predicted_pstars.columns else None
        h_val = row["horizon"] if "horizon" in predicted_pstars.columns else None
        p_val = row.get("p_star_predicted", row.get("p_star_hybrid", np.nan))

        if t_idx is not None and h_val is not None:
            key = (int(t_idx), int(h_val))
            pstar_map[key] = p_val

    min_t = min((k[0] for k in pstar_map.keys()), default=0)
    max_t = max((k[0] for k in pstar_map.keys()), default=n)

    for t in range(max(min_t, mu_window), min(max_t + 1, n - max(horizons))):
        lookback = min(mu_window, t)
        window = returns[t - lookback: t]
        mu = window.mean()

        for h in horizons:
            if t + h >= n:
                continue

            key = (t, h)
            predicted_p = pstar_map.get(key, np.nan)

            if np.isnan(predicted_p):
                continue

            predicted_p = np.clip(predicted_p, 0.1, 3.0)
            M_val = compute_M_single(window, mu, predicted_p)
            realized = np.sqrt(np.sum(returns[t:t + h] ** 2))

            results.append({
                "timestamp": timestamps[t] if t < len(timestamps) else t,
                "horizon": h,
                "forecast": M_val,
                "realized": realized,
                "p_star_used": predicted_p,
                "time_index": t,
            })

    return pd.DataFrame(results)


def fixed_p_forecast_from_grid(
    returns: np.ndarray,
    timestamps: np.ndarray,
    p: float,
    horizons: list[int],
    mu_window: int = 252,
) -> pd.DataFrame:
    n = len(returns)
    results = []
    p = np.clip(p, 0.1, 3.0)

    for t in range(mu_window, n - max(horizons)):
        lookback = min(mu_window, t)
        window = returns[t - lookback: t]
        mu = window.mean()
        M_val = compute_M_single(window, mu, p)

        for h in horizons:
            if t + h >= n:
                continue
            realized = np.sqrt(np.sum(returns[t:t + h] ** 2))
            results.append({
                "timestamp": timestamps[t] if t < len(timestamps) else t,
                "horizon": h,
                "forecast": M_val,
                "realized": realized,
                "p_star_used": p,
                "time_index": t,
            })

    return pd.DataFrame(results)


def evaluate_equation_vs_baselines(
    equation_forecasts: dict[str, pd.DataFrame],
    baseline_forecasts: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    from ..evaluation.forecast_metrics import compute_all_metrics

    all_results = []

    for name, df in equation_forecasts.items():
        parts = name.rsplit("_", 1)
        asset = parts[0] if len(parts) == 1 else name.split("_")[0]

        for h in df["horizon"].unique():
            subset = df[df["horizon"] == h].dropna(subset=["forecast", "realized"])
            if len(subset) < 10:
                continue
            metrics = compute_all_metrics(subset["forecast"].values, subset["realized"].values)
            metrics["method"] = name
            metrics["asset"] = asset
            metrics["horizon"] = h
            all_results.append(metrics)

    for name, df in baseline_forecasts.items():
        asset = name.split("_")[0]
        fc = "forecast" if "forecast" in df.columns else "M_t"

        for h in df["horizon"].unique():
            subset = df[df["horizon"] == h]
            if fc in subset.columns and "realized" in subset.columns:
                subset = subset.dropna(subset=[fc, "realized"])
            if len(subset) < 10:
                continue
            metrics = compute_all_metrics(subset[fc].values, subset["realized"].values)
            metrics["method"] = name
            metrics["asset"] = asset
            metrics["horizon"] = h
            all_results.append(metrics)

    return pd.DataFrame(all_results)


def generate_envelope_forecast(
    returns: np.ndarray,
    timestamps: np.ndarray,
    predicted_pstars: pd.DataFrame,
    horizons: list[int],
    p_grid: np.ndarray | None = None,
    mu_window: int = 252,
) -> pd.DataFrame:
    if p_grid is None:
        p_grid = np.array([0.1, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0])

    n = len(returns)
    results = []

    pstar_map = {}
    for _, row in predicted_pstars.iterrows():
        t_idx = row.get("time_index", None)
        h_val = row.get("horizon", None)
        p_val = row.get("p_star_predicted", row.get("p_star_hybrid", np.nan))
        if t_idx is not None and h_val is not None:
            pstar_map[(int(t_idx), int(h_val))] = p_val

    min_t = min((k[0] for k in pstar_map.keys()), default=0)
    max_t = max((k[0] for k in pstar_map.keys()), default=n)

    for t in range(max(min_t, mu_window), min(max_t + 1, n - max(horizons))):
        lookback = min(mu_window, t)
        window = returns[t - lookback: t]
        mu = window.mean()

        for h in horizons:
            if t + h >= n:
                continue

            predicted_p = pstar_map.get((t, h), np.nan)
            if np.isnan(predicted_p):
                continue

            predicted_p = np.clip(predicted_p, 0.1, 3.0)
            M_opt = compute_M_single(window, mu, predicted_p)
            realized = np.sqrt(np.sum(returns[t:t + h] ** 2))

            p_vals = []
            M_vals = []
            for p in p_grid:
                p_clipped = np.clip(p, 0.1, 3.0)
                M_vals.append(compute_M_single(window, mu, p_clipped))
                p_vals.append(p_clipped)

            min_M = min(M_vals)
            max_M = max(M_vals)

            results.append({
                "timestamp": timestamps[t] if t < len(timestamps) else t,
                "horizon": h,
                "forecast": M_opt,
                "realized": realized,
                "p_star_used": predicted_p,
                "envelope_min": min_M,
                "envelope_max": max_M,
                "envelope_spread": max_M - min_M,
                "time_index": t,
            })

    return pd.DataFrame(results)
