from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional


def compute_cagr(equity_curve: pd.Series) -> float:
    if len(equity_curve) < 2:
        return 0.0
    total_return = equity_curve.iloc[-1] / equity_curve.iloc[0]
    n_years = len(equity_curve) / 252
    if n_years <= 0 or total_return <= 0:
        return 0.0
    return float(total_return ** (1 / n_years) - 1)


def compute_sharpe(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    excess = returns - risk_free_rate / 252
    if excess.std() == 0:
        return 0.0
    return float(excess.mean() / excess.std() * np.sqrt(252))


def compute_sortino(returns: pd.Series, risk_free_rate: float = 0.0) -> float:
    excess = returns - risk_free_rate / 252
    downside = excess[excess < 0]
    if len(downside) == 0 or downside.std() == 0:
        return 0.0
    return float(excess.mean() / downside.std() * np.sqrt(252))


def compute_max_drawdown(equity_curve: pd.Series) -> float:
    cummax = equity_curve.cummax()
    drawdown = (equity_curve - cummax) / cummax
    return float(drawdown.min())


def compute_calmar(equity_curve: pd.Series) -> float:
    cagr = compute_cagr(equity_curve)
    max_dd = abs(compute_max_drawdown(equity_curve))
    if max_dd == 0:
        return 0.0
    return float(cagr / max_dd)


def compute_turnover(weights: pd.Series) -> float:
    return float((weights.diff().abs()).sum())


def compute_all_backtest_metrics(equity_curve: pd.Series, returns: pd.Series,
                                   weights: Optional[pd.Series] = None,
                                   risk_free_rate: float = 0.0) -> dict:
    metrics = {
        "total_return": float(equity_curve.iloc[-1] / equity_curve.iloc[0] - 1),
        "cagr": compute_cagr(equity_curve),
        "sharpe": compute_sharpe(returns, risk_free_rate),
        "sortino": compute_sortino(returns, risk_free_rate),
        "max_drawdown": compute_max_drawdown(equity_curve),
        "calmar": compute_calmar(equity_curve),
        "volatility": float(returns.std() * np.sqrt(252)),
    }
    if weights is not None:
        metrics["turnover"] = compute_turnover(weights)
    return metrics


def vol_target_position_size(forecast_vol: float, target_vol: float = 0.15,
                              max_leverage: float = 2.0) -> float:
    if forecast_vol <= 0 or np.isnan(forecast_vol):
        return 0.0
    raw = target_vol / forecast_vol
    return float(np.clip(raw, -max_leverage, max_leverage))


def run_backtest_strategy(
    returns: pd.Series,
    forecast_vol: pd.Series,
    target_vol: float = 0.15,
    tx_cost_bps: float = 0.0,
    risk_free_rate: float = 0.0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    aligned = pd.concat([returns, forecast_vol], axis=1).dropna()
    aligned.columns = ["returns", "forecast_vol"]

    weights = aligned["forecast_vol"].apply(
        lambda v: vol_target_position_size(v, target_vol)
    )

    tx_costs = weights.diff().abs() * tx_cost_bps / 10000
    strategy_returns = weights.shift(1) * aligned["returns"] - tx_costs
    strategy_returns = strategy_returns.fillna(0)

    equity = (1 + strategy_returns).cumprod()

    return equity, strategy_returns, weights


def run_buy_and_hold(returns: pd.Series) -> tuple[pd.Series, pd.Series]:
    equity = (1 + returns).cumprod()
    return equity, returns


def run_fixed_p_strategy(
    returns: pd.Series,
    p: float,
    timestamps: np.ndarray,
    target_vol: float = 0.15,
    tx_cost_bps: float = 0.0,
    lookback: int = 252,
) -> tuple[pd.Series, pd.Series]:
    from ..features.power_measures import compute_M_batch

    n = len(returns)
    forecast_vols = pd.Series(np.nan, index=returns.index)

    for t in range(lookback, n):
        window = returns.values[t - lookback: t]
        mu = window.mean()
        M_val = compute_M_batch(window, mu, np.array([p]))[0]
        forecast_vols.iloc[t] = M_val

    return run_backtest_strategy(returns, forecast_vols, target_vol, tx_cost_bps)


def run_garch_strategy(
    returns: pd.Series,
    returns_pct: pd.Series,
    target_vol: float = 0.15,
    tx_cost_bps: float = 0.0,
    lookback: int = 252,
) -> tuple[pd.Series, pd.Series]:
    from ..models.baselines import fit_garch

    n = len(returns)
    forecast_vols = pd.Series(np.nan, index=returns.index)

    for t in range(lookback, n):
        train = returns_pct.iloc[:t]
        if len(train) < 50:
            continue
        try:
            res = fit_garch(train)
            if res is not None:
                fcast = res.forecast(horizon=1)
                forecast_vols.iloc[t] = np.sqrt(fcast.variance.iloc[-1].values[0]) / 100
        except Exception:
            continue

    return run_backtest_strategy(returns, forecast_vols, target_vol, tx_cost_bps)


def compare_all_strategies(
    returns: pd.Series,
    timestamps: np.ndarray,
    strategy_results: dict[str, tuple[pd.Series, pd.Series]],
    tx_cost_bps_list: list[int] = [0, 2, 5, 10, 20],
    risk_free_rate: float = 0.0,
) -> pd.DataFrame:
    all_metrics = []

    for strat_name, (equity, strat_returns) in strategy_results.items():
        for tx_cost in tx_cost_bps_list:
            metrics = compute_all_backtest_metrics(equity, strat_returns, risk_free_rate=risk_free_rate)
            metrics["strategy"] = strat_name
            metrics["tx_cost_bps"] = tx_cost
            all_metrics.append(metrics)

    return pd.DataFrame(all_metrics)
