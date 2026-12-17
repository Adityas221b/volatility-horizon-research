from __future__ import annotations

import numpy as np
import pandas as pd
from arch import arch_model
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def fit_garch(returns_pct: pd.Series, p: int = 1, q: int = 1, dist: str = "Normal"):
    try:
        am = arch_model(returns_pct, vol="GARCH", p=p, o=0, q=q, dist=dist)
        res = am.fit(disp="off", show_warning=False)
        return res
    except Exception:
        return None


def fit_gjr_garch(returns_pct: pd.Series, dist: str = "Normal"):
    try:
        am = arch_model(returns_pct, vol="GARCH", p=1, o=1, q=1, dist=dist)
        res = am.fit(disp="off", show_warning=False)
        return res
    except Exception:
        return None


def fit_egarch(returns_pct: pd.Series, dist: str = "Normal"):
    try:
        am = arch_model(returns_pct, vol="EGARCH", p=1, o=1, q=1, dist=dist)
        res = am.fit(disp="off", show_warning=False)
        return res
    except Exception:
        return None


def forecast_garch_volatility(
    returns_pct: pd.Series,
    horizon: int,
    model_type: str = "garch",
    dist: str = "Normal",
) -> float:
    if model_type == "garch":
        res = fit_garch(returns_pct, dist=dist)
    elif model_type == "gjr":
        res = fit_gjr_garch(returns_pct, dist=dist)
    elif model_type == "egarch":
        res = fit_egarch(returns_pct, dist=dist)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    if res is None:
        return np.nan

    try:
        if model_type in ("gjr", "egarch") and horizon > 1:
            fcast = res.forecast(horizon=horizon, method="simulation")
            var_forecast = fcast.variance.iloc[-1].mean()
        else:
            fcast = res.forecast(horizon=horizon)
            var_forecast = fcast.variance.iloc[-1].mean()
        return float(np.sqrt(var_forecast))
    except Exception:
        return np.nan


def walk_forward_garch(
    returns: np.ndarray,
    timestamps: np.ndarray,
    horizons: list[int],
    train_window: int,
    expanding: bool,
    min_train: int,
    model_type: str = "garch",
    refit_every: int = 21,
) -> pd.DataFrame:
    returns_pct = pd.Series(returns * 100)
    n = len(returns)
    results = []

    start_idx = min_train
    last_res = None
    last_fit_t = -refit_every

    for t in range(start_idx, n - max(horizons)):
        need_refit = (t - last_fit_t) >= refit_every or last_res is None

        if need_refit:
            if expanding:
                train_slice = returns_pct.iloc[:t]
            else:
                train_slice = returns_pct.iloc[max(0, t - train_window): t]

            if len(train_slice) < 50:
                continue

            try:
                if model_type == "garch":
                    last_res = fit_garch(train_slice)
                elif model_type == "gjr":
                    last_res = fit_gjr_garch(train_slice)
                elif model_type == "egarch":
                    last_res = fit_egarch(train_slice)
                last_fit_t = t
            except Exception:
                continue

        if last_res is None:
            continue

        for h in horizons:
            if t + h >= n:
                continue

            try:
                if model_type in ("gjr", "egarch") and h > 1:
                    fcast = last_res.forecast(horizon=h, method="simulation")
                else:
                    fcast = last_res.forecast(horizon=h)
                var_forecast = fcast.variance.iloc[-1].mean()
                vol_forecast = float(np.sqrt(var_forecast))
            except Exception:
                vol_forecast = np.nan

            realized = np.sqrt(np.sum(returns[t:t + h] ** 2))

            results.append({
                "timestamp": timestamps[t] if t < len(timestamps) else t,
                "horizon": h,
                "forecast": vol_forecast,
                "realized": realized,
                "time_index": t,
            })

    return pd.DataFrame(results)


def fixed_p_forecast(
    returns: np.ndarray,
    timestamps: np.ndarray,
    p: float,
    horizons: list[int],
    train_window: int,
    expanding: bool,
    min_train: int,
    mu_window: int = 252,
) -> pd.DataFrame:
    from ..features.power_measures import compute_M_batch

    n = len(returns)
    results = []

    for t in range(min_train, n - max(horizons)):
        lookback = min(mu_window, t)
        window = returns[t - lookback: t]
        mu = window.mean()
        M_val = compute_M_batch(window, mu, np.array([p]))[0]

        for h in horizons:
            if t + h >= n:
                continue
            realized = np.sqrt(np.sum(returns[t:t + h] ** 2))
            results.append({
                "timestamp": timestamps[t] if t < len(timestamps) else t,
                "horizon": h,
                "p": p,
                "M_t": M_val,
                "realized": realized,
                "time_index": t,
            })

    return pd.DataFrame(results)


def find_global_p(
    returns: np.ndarray,
    power_grid: np.ndarray,
    horizon: int,
    train_end: int,
    mu_window: int = 252,
) -> float:
    from ..optimization.walk_forward import compute_power_surface, compute_realized_targets, find_pstar_from_surface
    surface = compute_power_surface(returns, power_grid, mu_window)
    targets = compute_realized_targets(returns, [horizon])
    realized = targets[horizon]
    return find_pstar_from_surface(surface, realized, mu_window, train_end, power_grid, "mae")


def global_p_forecast(
    returns: np.ndarray,
    timestamps: np.ndarray,
    power_grid: np.ndarray,
    horizons: list[int],
    train_window: int,
    expanding: bool,
    min_train: int,
    refit_every: int = 252,
    mu_window: int = 252,
) -> pd.DataFrame:
    from ..features.power_measures import compute_M_batch
    from ..optimization.walk_forward import compute_power_surface, compute_realized_targets

    n = len(returns)
    results = []

    cached_p = {}
    last_fit_t = -refit_every

    for t in range(min_train, n - max(horizons)):
        need_refit = (t - last_fit_t) >= refit_every or not cached_p

        if need_refit:
            train_end = t
            for h in horizons:
                cached_p[h] = find_global_p(returns, power_grid, h, train_end, mu_window)
            last_fit_t = t

        lookback = min(mu_window, t)
        window = returns[t - lookback: t]
        mu = window.mean()

        for h in horizons:
            if t + h >= n:
                continue
            p = cached_p[h]
            M_val = compute_M_batch(window, mu, np.array([p]))[0]
            realized = np.sqrt(np.sum(returns[t:t + h] ** 2))
            results.append({
                "timestamp": timestamps[t] if t < len(timestamps) else t,
                "horizon": h,
                "p": p,
                "M_t": M_val,
                "realized": realized,
                "time_index": t,
            })

    return pd.DataFrame(results)


def historical_vol_forecast(
    returns: np.ndarray,
    timestamps: np.ndarray,
    horizons: list[int],
    mu_window: int = 252,
) -> pd.DataFrame:
    n = len(returns)
    results = []

    for t in range(mu_window, n - max(horizons)):
        window = returns[t - mu_window: t]
        hvol = np.std(window)

        for h in horizons:
            if t + h >= n:
                continue
            realized = np.sqrt(np.sum(returns[t:t + h] ** 2))
            results.append({
                "timestamp": timestamps[t] if t < len(timestamps) else t,
                "horizon": h,
                "forecast": hvol,
                "realized": realized,
                "time_index": t,
            })

    return pd.DataFrame(results)
