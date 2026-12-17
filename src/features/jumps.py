from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_zscore(returns: pd.Series, window: int) -> pd.Series:
    mu = returns.rolling(window=window, min_periods=window).mean()
    sigma = returns.rolling(window=window, min_periods=window).std()
    return (returns - mu) / sigma.replace(0, np.nan)


def jump_indicator(returns: pd.Series, window: int, threshold: float = 3.0) -> pd.Series:
    z = rolling_zscore(returns, window)
    return (z.abs() > threshold).astype(float)


def jump_intensity(returns: pd.Series, window: int, threshold: float = 3.0) -> pd.Series:
    jumps = jump_indicator(returns, window, threshold)
    return jumps.rolling(window=window, min_periods=window).mean()


def jump_size(returns: pd.Series, window: int, threshold: float = 3.0) -> pd.Series:
    z = rolling_zscore(returns, window)
    jumps = z[z.abs() > threshold]
    abs_jumps = jumps.abs()
    return abs_jumps.rolling(window=window, min_periods=1).mean()


def build_jump_features(returns: pd.Series, lookbacks: list[int],
                         threshold: float = 3.0) -> pd.DataFrame:
    features = pd.DataFrame(index=returns.index)

    for w in lookbacks:
        features[f"jump_intensity_{w}"] = jump_intensity(returns, w, threshold)
        features[f"jump_size_{w}"] = jump_size(returns, w, threshold)
        features[f"zscore_{w}"] = rolling_zscore(returns, w)

    return features
