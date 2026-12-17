from __future__ import annotations

import numpy as np
import pandas as pd
from ..features.power_measures import compute_M_batch


def compute_power_surface(returns: np.ndarray, power_grid: np.ndarray,
                          lookback: int = 252) -> np.ndarray:
    n = len(returns)
    n_p = len(power_grid)
    surface = np.full((n, n_p), np.nan)

    for t in range(lookback, n):
        window = returns[t - lookback: t]
        mu = window.mean()
        surface[t] = compute_M_batch(window, mu, power_grid)

    return surface


def compute_realized_targets(returns: np.ndarray, horizons: list[int]) -> dict[int, np.ndarray]:
    n = len(returns)
    targets = {}
    for h in horizons:
        t = np.full(n, np.nan)
        for i in range(n - h):
            t[i] = np.sqrt(np.sum(returns[i:i + h] ** 2))
        targets[h] = t
    return targets


def find_pstar_from_surface(
    power_surface: np.ndarray,
    realized: np.ndarray,
    train_start: int,
    train_end: int,
    power_grid: np.ndarray,
    loss_type: str = "mae",
) -> float:
    M_slice = power_surface[train_start:train_end]
    r_slice = realized[train_start:train_end]

    valid = ~np.isnan(r_slice) & ~np.any(np.isnan(M_slice), axis=1)
    M_valid = M_slice[valid]
    r_valid = r_slice[valid]

    if len(r_valid) < 10:
        return power_grid[len(power_grid) // 2]

    n_p = M_valid.shape[1]

    M_std = M_valid.std(axis=0, keepdims=True)
    M_std[M_std == 0] = 1.0
    M_norm = (M_valid - M_valid.mean(axis=0, keepdims=True)) / M_std

    r_std = r_valid.std()
    if r_std == 0:
        r_std = 1.0
    r_norm = (r_valid - r_valid.mean()) / r_std

    if loss_type == "mae":
        diffs = np.abs(M_norm - r_norm[:, None])
        losses = diffs.mean(axis=0)
    elif loss_type == "rmse":
        diffs = (M_norm - r_norm[:, None]) ** 2
        losses = np.sqrt(diffs.mean(axis=0))
    elif loss_type == "qlike":
        r_safe = np.maximum(np.abs(r_norm), 1e-300)
        M_safe = np.maximum(np.abs(M_norm), 1e-300)
        losses = np.mean(np.log(M_safe ** 2 / r_safe[:, None]) + r_safe[:, None] / M_safe ** 2, axis=0)
    else:
        diffs = np.abs(M_norm - r_norm[:, None])
        losses = diffs.mean(axis=0)

    return float(power_grid[np.argmin(losses)])


def walk_forward_single_asset(
    returns: np.ndarray,
    timestamps: np.ndarray,
    power_grid: np.ndarray,
    horizons: list[int],
    train_window: int,
    expanding: bool,
    min_train: int,
    loss_fn_name: str = "mae",
    lookback: int = 252,
) -> pd.DataFrame:
    import sys

    n = len(returns)
    n_p = len(power_grid)

    print(f"    Pre-computing power surface ({n} x {n_p})...", flush=True)
    power_surface = compute_power_surface(returns, power_grid, lookback)

    print(f"    Pre-computing realized targets...", flush=True)
    realized_targets = compute_realized_targets(returns, horizons)

    results = []
    start_idx = min_train
    end_idx = n - max(horizons)
    total_steps = end_idx - start_idx

    print(f"    Walk-forward: {total_steps} steps, horizons={horizons}", flush=True)

    for i, t in enumerate(range(start_idx, end_idx)):
        if i % 500 == 0 or i == total_steps - 1:
            pct = 100.0 * i / total_steps if total_steps > 0 else 100
            print(f"      [{pct:5.1f}%] step {i}/{total_steps} (t={t})", flush=True)

        if expanding:
            train_start = 0
        else:
            train_start = max(0, t - train_window)
        train_end = t

        for h in horizons:
            if t + h >= n:
                continue

            realized = realized_targets[h]

            p_star = find_pstar_from_surface(
                power_surface, realized, train_start, train_end,
                power_grid, loss_fn_name,
            )

            p_star_idx = np.argmin(np.abs(power_grid - p_star))
            M_star = power_surface[t, p_star_idx]

            results.append({
                "timestamp": timestamps[t] if t < len(timestamps) else t,
                "horizon": h,
                "p_star": p_star,
                "M_t_pstar": M_star,
                "realized_target": realized[t] if t < len(realized) else np.nan,
                "time_index": t,
            })

    print(f"    Completed: {len(results)} forecast steps", flush=True)
    return pd.DataFrame(results)


def run_walk_forward(
    processed_data: dict[str, pd.DataFrame],
    power_grid: np.ndarray,
    horizons: list[int],
    config,
) -> dict[str, pd.DataFrame]:
    all_results = {}

    for ticker, asset_data in processed_data.items():
        print(f"\n  Walk-forward for {ticker}...")
        returns = asset_data["log_return"].values
        timestamps = asset_data.index.values

        for window_name, train_window in [("expanding", 999999)] + \
                [(f"rolling_{w}", w) for w in config.rolling_windows]:

            print(f"    Window: {window_name}...")
            wf_result = walk_forward_single_asset(
                returns, timestamps, power_grid, horizons,
                train_window,
                expanding=(window_name == "expanding"),
                min_train=config.min_train_size,
                loss_fn_name=config.primary_loss,
            )

            key = f"{ticker}_{window_name}"
            wf_result["asset"] = ticker
            wf_result["window_type"] = window_name
            all_results[key] = wf_result

            print(f"    {key}: {len(wf_result)} forecast steps")

    return all_results
