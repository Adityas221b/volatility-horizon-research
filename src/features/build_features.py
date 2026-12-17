from __future__ import annotations

import pandas as pd

from .volatility import build_volatility_features
from .distribution import build_distribution_features
from .dependence import build_dependence_features
from .momentum import build_momentum_features
from .jumps import build_jump_features


def build_feature_matrix(asset_data: pd.DataFrame, feature_config) -> pd.DataFrame:
    returns = asset_data["log_return"]
    high = asset_data["high"]
    low = asset_data["low"]
    close = asset_data["close"]
    open_ = asset_data["open"]

    vol_feats = build_volatility_features(
        returns, high, low, close, open_,
        feature_config.vol_lookbacks, feature_config.ewma_lambda,
    )
    dist_feats = build_distribution_features(returns, feature_config.vol_lookbacks)
    dep_feats = build_dependence_features(returns, feature_config.acf_lags)
    mom_feats = build_momentum_features(close, feature_config.momentum_horizons)
    jump_feats = build_jump_features(returns, feature_config.vol_lookbacks, feature_config.jump_threshold)

    all_feats = pd.concat([vol_feats, dist_feats, dep_feats, mom_feats, jump_feats], axis=1)
    return all_feats
