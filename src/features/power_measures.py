from __future__ import annotations

import numpy as np


def compute_V_batch(
    returns_window: np.ndarray,
    mu: float,
    power_grid: np.ndarray,
) -> np.ndarray:
    r = np.asarray(returns_window, dtype=np.float64)
    p = np.asarray(power_grid, dtype=np.float64)
    diffs = np.abs(r - mu)
    diffs = np.maximum(diffs, 1e-300)
    powered = diffs[:, None] ** p[None, :]
    V = powered.mean(axis=0)
    return V


def compute_M_batch(
    returns_window: np.ndarray,
    mu: float,
    power_grid: np.ndarray,
) -> np.ndarray:
    V = compute_V_batch(returns_window, mu, power_grid)
    p = np.asarray(power_grid, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_p = np.where(p > 0, 1.0 / p, np.nan)
        M = np.where(p > 0, V ** inv_p, np.nan)
    return M


def compute_V_single(
    returns_window: np.ndarray,
    mu: float,
    p: float,
) -> float:
    diffs = np.abs(returns_window - mu)
    diffs = np.maximum(diffs, 1e-300)
    return float(np.mean(diffs ** p))


def compute_M_single(
    returns_window: np.ndarray,
    mu: float,
    p: float,
) -> float:
    V = compute_V_single(returns_window, mu, p)
    if p > 0:
        return V ** (1.0 / p)
    return np.nan


def compute_normalized_M_batch(
    returns_window: np.ndarray,
    mu: float,
    power_grid: np.ndarray,
    method: str = "standard",
) -> np.ndarray:
    M = compute_M_batch(returns_window, mu, power_grid)
    if method == "rank":
        from scipy.stats import rankdata
        ranks = rankdata(M) / len(M)
        return ranks
    elif method == "log":
        return np.log(np.maximum(M, 1e-300))
    return M


def build_power_surface(
    returns: np.ndarray,
    window_size: int,
    power_grid: np.ndarray,
    method: str = "standard",
) -> np.ndarray:
    n_obs = len(returns)
    n_p = len(power_grid)
    surface = np.full((n_obs, n_p), np.nan)

    for t in range(window_size, n_obs):
        window = returns[t - window_size: t]
        mu = window.mean()
        surface[t] = compute_normalized_M_batch(window, mu, power_grid, method)

    return surface
