from __future__ import annotations

import numpy as np
import pandas as pd
from ..features.power_measures import compute_M_batch


def forecast_loss_mae(M_values: np.ndarray, realized: float) -> float:
    return float(np.mean(np.abs(M_values - realized)))


def forecast_loss_rmse(M_values: np.ndarray, realized: float) -> float:
    return float(np.sqrt(np.mean((M_values - realized) ** 2)))


def forecast_loss_qlike(M_values: np.ndarray, realized: float) -> float:
    realized = max(realized, 1e-300)
    M_safe = np.maximum(M_values, 1e-300)
    return float(np.mean(np.log(M_safe ** 2 / realized) + realized / M_safe ** 2))


LOSS_FUNCTIONS = {
    "mae": forecast_loss_mae,
    "rmse": forecast_loss_rmse,
    "qlike": forecast_loss_qlike,
}


def compute_realized_target(
    future_returns: np.ndarray,
    horizon: int,
) -> float:
    if len(future_returns) < horizon:
        return np.nan
    return float(np.sqrt(np.sum(future_returns[:horizon] ** 2)))


def find_p_star_in_window(
    returns: np.ndarray,
    train_start: int,
    train_end: int,
    power_grid: np.ndarray,
    horizon: int,
    loss_fn,
    mu_window: int = 252,
) -> float:
    n_p = len(power_grid)
    accumulated_losses = np.zeros(n_p)
    n_evaluations = 0

    lookback = min(mu_window, train_start)

    for s in range(train_start + lookback, train_end):
        if s + horizon >= len(returns):
            break

        window = returns[s - lookback: s]
        mu = window.mean()
        M_vals = compute_M_batch(window, mu, power_grid)

        realized = compute_realized_target(returns[s:], horizon)
        if np.isnan(realized):
            continue

        for j in range(n_p):
            accumulated_losses[j] += loss_fn(np.array([M_vals[j]]), realized)
        n_evaluations += 1

    if n_evaluations == 0:
        return power_grid[len(power_grid) // 2]

    avg_losses = accumulated_losses / n_evaluations
    best_idx = np.argmin(avg_losses)
    return float(power_grid[best_idx])


def find_p_star_fast(
    returns: np.ndarray,
    train_start: int,
    train_end: int,
    power_grid: np.ndarray,
    horizon: int,
    loss_fn,
    mu_window: int = 252,
) -> float:
    n_p = len(power_grid)
    lookback = min(mu_window, train_start)

    actual_starts = list(range(train_start + lookback, train_end))
    actual_starts = [s for s in actual_starts if s + horizon < len(returns)]

    if len(actual_starts) == 0:
        return power_grid[len(power_grid) // 2]

    n_steps = len(actual_starts)
    all_M = np.zeros((n_steps, n_p))
    all_realized = np.zeros(n_steps)

    for i, s in enumerate(actual_starts):
        window = returns[s - lookback: s]
        mu = window.mean()
        all_M[i] = compute_M_batch(window, mu, power_grid)
        all_realized[i] = compute_realized_target(returns[s:], horizon)

    valid = ~np.isnan(all_realized)
    all_M = all_M[valid]
    all_realized = all_realized[valid]

    if len(all_realized) == 0:
        return power_grid[len(power_grid) // 2]

    total_losses = np.zeros(n_p)
    for j in range(n_p):
        total_losses[j] = np.mean([
            loss_fn(np.array([all_M[i, j]]), all_realized[i])
            for i in range(len(all_realized))
        ])

    return float(power_grid[np.argmin(total_losses)])
