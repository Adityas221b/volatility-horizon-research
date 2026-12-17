from __future__ import annotations

import numpy as np
import pandas as pd


def acf(series: pd.Series, lag: int) -> pd.Series:
    return series.rolling(window=lag + 10, min_periods=lag + 1).apply(
        lambda x: pd.Series(x).autocorr(lag=lag) if len(x) > lag else np.nan,
        raw=False,
    )


def acf_fast(series: pd.Series, lag: int) -> pd.Series:
    def _acf(x):
        n = len(x)
        if n <= lag:
            return np.nan
        m = np.mean(x)
        var = np.var(x)
        if var == 0:
            return np.nan
        return np.sum((x[:n - lag] - m) * (x[lag:] - m)) / (n * var)
    return series.rolling(window=max(lag + 10, 30), min_periods=lag + 1).apply(_acf, raw=True)


def build_dependence_features(returns: pd.Series, lags: list[int]) -> pd.DataFrame:
    features = pd.DataFrame(index=returns.index)
    abs_ret = returns.abs()
    sq_ret = returns ** 2

    for lag in lags:
        features[f"acf_r_{lag}"] = acf_fast(returns, lag)
        features[f"acf_abs_r_{lag}"] = acf_fast(abs_ret, lag)
        features[f"acf_sq_r_{lag}"] = acf_fast(sq_ret, lag)

    return features
