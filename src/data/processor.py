from __future__ import annotations

import numpy as np
import pandas as pd


def compute_log_returns(prices: pd.Series) -> pd.Series:
    log_ret = np.log(prices / prices.shift(1))
    return log_ret.dropna()


def process_asset(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["open"] = df["open"]
    out["high"] = df["high"]
    out["low"] = df["low"]
    out["close"] = df["close"]
    out["volume"] = df["volume"]
    out["log_return"] = compute_log_returns(df["close"])
    out["abs_return"] = out["log_return"].abs()
    out["squared_return"] = out["log_return"] ** 2
    return out.dropna(subset=["log_return"])


def process_all_assets(raw_data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    processed = {}
    for ticker, df in raw_data.items():
        processed[ticker] = process_asset(df)
        print(f"  Processed {ticker}: {len(processed[ticker])} observations")
    return processed
