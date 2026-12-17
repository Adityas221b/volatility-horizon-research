from __future__ import annotations

import numpy as np
import pandas as pd


def multi_horizon_returns(close: pd.Series, horizons: list[int]) -> pd.DataFrame:
    features = pd.DataFrame(index=close.index)
    for h in horizons:
        features[f"return_{h}d"] = np.log(close / close.shift(h))
    return features


def current_drawdown(close: pd.Series) -> pd.Series:
    rolling_max = close.expanding().max()
    return (close - rolling_max) / rolling_max


def rolling_max_drawdown(close: pd.Series, window: int) -> pd.Series:
    def _mdd(x):
        cummax = np.maximum.accumulate(x)
        dd = (x - cummax) / cummax
        return dd.min()
    return close.rolling(window=window, min_periods=window).apply(_mdd, raw=True)


def build_momentum_features(close: pd.Series, horizons: list[int]) -> pd.DataFrame:
    features = pd.DataFrame(index=close.index)
    returns = multi_horizon_returns(close, horizons)
    features = pd.concat([features, returns], axis=1)
    features["current_drawdown"] = current_drawdown(close)

    for w in [21, 60, 120]:
        features[f"rolling_max_dd_{w}"] = rolling_max_drawdown(close, w)

    return features
