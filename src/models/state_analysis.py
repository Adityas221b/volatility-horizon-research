from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional
from src.optimization.walk_forward import (
    compute_power_surface,
    compute_realized_targets,
    find_pstar_from_surface,
)
from src.config import load_config, AppConfig


def get_power_grid(config: Optional[AppConfig] = None) -> np.ndarray:
    if config is None:
        config = load_config()
    return np.array(config.power.grid_values)


def load_returns(asset: str) -> tuple[np.ndarray, pd.DatetimeIndex]:
    ticker = asset.replace("-", "_")
    df = pd.read_parquet(f"data/processed/{ticker}.parquet")
    return df["log_return"].values, df.index


def compute_pstar_series(
    returns: np.ndarray,
    power_grid: np.ndarray,
    horizon: int = 7,
    expanding: bool = True,
    train_window: int = 504,
    min_train: int = 504,
    loss_fn: str = "mae",
    lookback: int = 252,
    verbose: bool = False,
) -> np.ndarray:
    n = len(returns)
    surface = compute_power_surface(returns, power_grid, lookback=lookback)
    realized = compute_realized_targets(returns, [horizon])
    rv = realized[horizon]

    pstars = np.full(n, np.nan)
    for t in range(min_train, n - horizon):
        train_start = 0 if expanding else max(0, t - train_window)
        p = find_pstar_from_surface(surface, rv, train_start, t, power_grid, loss_fn)
        pstars[t] = p

    return pstars


def compute_acf(x: np.ndarray, max_lag: int = 50) -> np.ndarray:
    valid = x[~np.isnan(x)]
    if len(valid) < max_lag + 10:
        return np.full(max_lag + 1, np.nan)
    mean = valid.mean()
    var = valid.var()
    if var == 0:
        return np.zeros(max_lag + 1)
    acf_vals = np.zeros(max_lag + 1)
    acf_vals[0] = 1.0
    for lag in range(1, max_lag + 1):
        acf_vals[lag] = np.mean((valid[lag:] - mean) * (valid[:-lag] - mean)) / var
    return acf_vals


def block_permute(x: np.ndarray, block_size: int) -> np.ndarray:
    n = len(x)
    n_blocks = int(np.ceil(n / block_size))
    blocks = [x[i * block_size: min((i + 1) * block_size, n)] for i in range(n_blocks)]
    np.random.shuffle(blocks)
    return np.concatenate(blocks)


def compute_transition_matrix(states: np.ndarray) -> tuple[np.ndarray, list]:
    unique = sorted(set(states[~np.isnan(states)]))
    k = len(unique)
    mat = np.zeros((k, k))
    for i in range(1, len(states)):
        if np.isnan(states[i]) or np.isnan(states[i - 1]):
            continue
        idx_prev = unique.index(states[i - 1])
        idx_curr = unique.index(states[i])
        mat[idx_prev, idx_curr] += 1
    row_sums = mat.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    mat = mat / row_sums
    return mat, unique


def compute_expected_duration(trans_matrix: np.ndarray) -> np.ndarray:
    diag = np.diag(trans_matrix)
    diag = np.clip(diag, 0, 0.9999)
    return 1.0 / (1.0 - diag)


def cross_correlate(x: np.ndarray, y: np.ndarray, max_lag: int = 30) -> tuple[np.ndarray, np.ndarray]:
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    valid = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[valid], y[valid]
    if len(x) < max_lag + 10:
        return np.arange(-max_lag, max_lag + 1), np.full(2 * max_lag + 1, np.nan)

    lags = np.arange(-max_lag, max_lag + 1)
    corrs = np.zeros(len(lags))
    mx, my = x.mean(), y.mean()
    sx, sy = x.std(), y.std()
    if sx == 0 or sy == 0:
        return lags, corrs

    for i, lag in enumerate(lags):
        if lag < 0:
            corrs[i] = np.mean((x[:lag] - mx) * (y[-lag:] - my)) / (sx * sy)
        elif lag == 0:
            corrs[i] = np.mean((x - mx) * (y - my)) / (sx * sy)
        else:
            corrs[i] = np.mean((x[lag:] - mx) * (y[:-lag] - my)) / (sx * sy)
    return lags, corrs


def fit_garch(returns: np.ndarray) -> dict:
    from arch import arch_model
    scaled = returns * 100
    model = arch_model(scaled, vol="Garch", p=1, q=1, mean="Constant")
    result = model.fit(disp="off")
    return {
        "mu": result.params.get("mu", 0),
        "omega": result.params.get("omega", 0),
        "alpha": result.params.get("alpha[1]", 0),
        "beta": result.params.get("beta[1]", 0),
        "residuals": result.resid / result.conditional_volatility,
        "conditional_vol": np.asarray(result.conditional_volatility),
    }


def generate_garch_surrogate(garch_params: dict, n_obs: int) -> np.ndarray:
    omega = garch_params["omega"]
    alpha = garch_params["alpha"]
    beta = garch_params["beta"]
    mu = garch_params["mu"]
    std_resid = garch_params["residuals"]

    boot_idx = np.random.choice(len(std_resid), size=n_obs, replace=True)
    boot_std = std_resid[boot_idx]

    surr = np.zeros(n_obs)
    h = np.zeros(n_obs)
    h[0] = omega / (1 - alpha - beta + 1e-10)

    for t in range(1, n_obs):
        h[t] = omega + alpha * (surr[t - 1] * 100) ** 2 + beta * h[t - 1]
        surr[t] = mu / 100 + boot_std[t] * np.sqrt(h[t]) / 100

    return surr


def generate_regime_garch_surrogate(
    garch_params: dict, n_obs: int, p_stay_high: float = 0.90, vol_ratio: float = 2.5,
) -> np.ndarray:
    omega = garch_params["omega"]
    alpha = garch_params["alpha"]
    beta = garch_params["beta"]
    mu = garch_params["mu"]

    surr = np.zeros(n_obs)
    h = np.zeros(n_obs)
    h[0] = omega / (1 - alpha - beta + 1e-10)

    state = 0
    P = np.array([[1 - p_stay_high, p_stay_high], [0.10, 0.90]])

    for t in range(1, n_obs):
        state = np.random.choice([0, 1], p=P[state])
        vol_scale = 1.0 if state == 0 else vol_ratio
        h[t] = omega + alpha * (surr[t - 1] * 100) ** 2 + beta * h[t - 1]
        surr[t] = mu / 100 + np.random.normal(0, vol_scale * np.sqrt(h[t]) / 100)
    return surr


def characterize_states(
    pstar: np.ndarray, features: pd.DataFrame, states: np.ndarray,
) -> pd.DataFrame:
    rows = []
    unique_states = sorted(set(states[~np.isnan(states)]))
    for s in unique_states:
        mask = states == s
        row = {"state": int(s), "count": int(mask.sum()), "p_star_mean": pstar[mask].mean()}
        for col in ["garman_klass_vol_21", "kurtosis_21", "current_drawdown",
                     "vol_of_vol_21", "return_7d", "jump_intensity_21"]:
            if col in features.columns:
                row[f"E[{col}]"] = features[col].values[mask].mean()
        rows.append(row)
    return pd.DataFrame(rows)
