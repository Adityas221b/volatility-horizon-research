from __future__ import annotations

import numpy as np
import pandas as pd


def classify_regime_3(rolling_vol: pd.Series, window: int = 252) -> pd.Series:
    q33 = rolling_vol.rolling(window=window, min_periods=window).quantile(0.33)
    q67 = rolling_vol.rolling(window=window, min_periods=window).quantile(0.67)

    regime = pd.Series("NORMAL", index=rolling_vol.index, dtype="object")
    regime[rolling_vol <= q33] = "LOW"
    regime[rolling_vol >= q67] = "HIGH"
    regime[rolling_vol.isna()] = np.nan
    return regime


def classify_regime_4(rolling_vol: pd.Series, window: int = 252) -> pd.Series:
    q25 = rolling_vol.rolling(window=window, min_periods=window).quantile(0.25)
    q50 = rolling_vol.rolling(window=window, min_periods=window).quantile(0.50)
    q75 = rolling_vol.rolling(window=window, min_periods=window).quantile(0.75)
    q95 = rolling_vol.rolling(window=window, min_periods=window).quantile(0.95)

    regime = pd.Series("NORMAL", index=rolling_vol.index, dtype="object")
    regime[rolling_vol <= q25] = "LOW"
    regime[(rolling_vol > q25) & (rolling_vol <= q75)] = "NORMAL"
    regime[(rolling_vol > q75) & (rolling_vol <= q95)] = "HIGH"
    regime[rolling_vol > q95] = "EXTREME"
    regime[rolling_vol.isna()] = np.nan
    return regime


def build_regime_features(returns: pd.Series, window: int = 252) -> pd.DataFrame:
    features = pd.DataFrame(index=returns.index)
    realized_vol = np.sqrt(returns.rolling(window=window, min_periods=window).apply(
        lambda x: np.sum(x ** 2), raw=True
    ))
    features["realized_vol_rv"] = realized_vol
    features["regime_3"] = classify_regime_3(realized_vol, window)
    features["regime_4"] = classify_regime_4(realized_vol, window)
    return features
