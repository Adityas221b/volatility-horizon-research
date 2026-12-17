from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sp_stats


def rolling_skewness(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).skew()


def rolling_kurtosis(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).kurt()


def excess_kurtosis(series: pd.Series, window: int) -> pd.Series:
    return rolling_kurtosis(series, window)


def rolling_quantile(series: pd.Series, window: int, q: float) -> pd.Series:
    return series.rolling(window=window, min_periods=window).quantile(q)


def downside_tail_quantile(returns: pd.Series, window: int, q: float = 0.05) -> pd.Series:
    neg_returns = returns.copy()
    neg_returns[neg_returns > 0] = np.nan
    return neg_returns.rolling(window=window, min_periods=max(1, int(window * 0.1))).quantile(q)


def upside_tail_quantile(returns: pd.Series, window: int, q: float = 0.95) -> pd.Series:
    pos_returns = returns.copy()
    pos_returns[pos_returns < 0] = np.nan
    return pos_returns.rolling(window=window, min_periods=max(1, int(window * 0.1))).quantile(q)


def abs_return_quantile(returns: pd.Series, window: int, q: float = 0.95) -> pd.Series:
    return returns.abs().rolling(window=window, min_periods=window).quantile(q)


def tail_ratio(returns: pd.Series, window: int) -> pd.Series:
    upper = returns.rolling(window=window, min_periods=window).quantile(0.95)
    lower = returns.rolling(window=window, min_periods=window).quantile(0.05)
    lower = lower.replace(0, np.nan)
    return upper.abs() / lower.abs()


def extreme_return_frequency(returns: pd.Series, window: int, threshold_sigma: float = 2.0) -> pd.Series:
    mu = returns.rolling(window=window, min_periods=window).mean()
    sigma = returns.rolling(window=window, min_periods=window).std()
    z = ((returns - mu) / sigma.replace(0, np.nan)).abs()
    return z.rolling(window=window, min_periods=window).apply(lambda x: np.mean(x > threshold_sigma), raw=True)


def hill_tail_estimator(returns: pd.Series, window: int, k: int | None = None) -> pd.Series:
    if k is None:
        k = max(5, window // 10)

    def _hill(x):
        abs_x = np.abs(x)
        sorted_x = np.sort(abs_x)[::-1]
        top_k = sorted_x[:k]
        top_k = top_k[top_k > 0]
        if len(top_k) < 2:
            return np.nan
        log_ratios = np.log(top_k[:-1] / top_k[-1])
        return 1.0 / np.mean(log_ratios) if np.mean(log_ratios) > 0 else np.nan

    return returns.rolling(window=window, min_periods=window).apply(_hill, raw=True)


def build_distribution_features(returns: pd.Series, lookbacks: list[int]) -> pd.DataFrame:
    features = pd.DataFrame(index=returns.index)

    for w in lookbacks:
        features[f"skewness_{w}"] = rolling_skewness(returns, w)
        features[f"kurtosis_{w}"] = rolling_kurtosis(returns, w)
        features[f"excess_kurt_{w}"] = excess_kurtosis(returns, w)
        features[f"down_tail_{w}"] = downside_tail_quantile(returns, w, 0.05)
        features[f"up_tail_{w}"] = upside_tail_quantile(returns, w, 0.95)
        features[f"abs_ret_q95_{w}"] = abs_return_quantile(returns, w, 0.95)
        features[f"tail_ratio_{w}"] = tail_ratio(returns, w)
        features[f"extreme_freq_{w}"] = extreme_return_frequency(returns, w, 2.0)
        features[f"hill_tail_{w}"] = hill_tail_estimator(returns, w)

    return features
