from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_std(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).std()


def rolling_mean(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).mean()


def ewma_volatility(returns: pd.Series, lam: float = 0.94) -> pd.Series:
    return returns.ewm(alpha=1 - lam, min_periods=1).std()


def realized_volatility(returns: pd.Series, window: int) -> pd.Series:
    return returns.rolling(window=window, min_periods=window).apply(
        lambda x: np.sqrt(np.sum(x ** 2)), raw=True
    )


def volatility_of_volatility(returns: pd.Series, inner_window: int, outer_window: int) -> pd.Series:
    inner_vol = rolling_std(returns, inner_window)
    return inner_vol.rolling(window=outer_window, min_periods=outer_window).std()


def atr_ratio(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=window, min_periods=window).mean()
    return atr / close


def parkinson_volatility(high: pd.Series, low: pd.Series, window: int) -> pd.Series:
    log_hl = np.log(high / low)
    return np.sqrt((log_hl ** 2).rolling(window=window, min_periods=window).mean() / (4 * np.log(2)))


def garman_klass_volatility(open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series, window: int) -> pd.Series:
    log_hl = np.log(high / low)
    log_co = np.log(close / open_)
    gk = 0.5 * log_hl ** 2 - (2 * np.log(2) - 1) * log_co ** 2
    return np.sqrt(gk.rolling(window=window, min_periods=window).mean())


def build_volatility_features(returns: pd.Series, high: pd.Series, low: pd.Series,
                               close: pd.Series, open_: pd.Series,
                               lookbacks: list[int], ewma_lambda: float = 0.94) -> pd.DataFrame:
    features = pd.DataFrame(index=returns.index)

    for w in lookbacks:
        features[f"rolling_std_{w}"] = rolling_std(returns, w)
        features[f"realized_vol_{w}"] = realized_volatility(returns, w)
        features[f"vol_of_vol_{w}"] = volatility_of_volatility(returns, w, w)
        features[f"parkinson_vol_{w}"] = parkinson_volatility(high, low, w)
        features[f"garman_klass_vol_{w}"] = garman_klass_volatility(open_, high, low, close, w)
        features[f"atr_ratio_{w}"] = atr_ratio(high, low, close, w)

    features["ewma_vol"] = ewma_volatility(returns, ewma_lambda)
    return features
