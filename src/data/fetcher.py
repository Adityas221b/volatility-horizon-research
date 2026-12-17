from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf


def fetch_asset(
    ticker: str,
    start_date: str = "2014-09-17",
    end_date: Optional[str] = None,
    cache_dir: str = "data/raw",
) -> pd.DataFrame:
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    safe_name = ticker.replace("-", "_")
    cache_file = cache_path / f"{safe_name}.parquet"

    if cache_file.exists():
        df = pd.read_parquet(cache_file)
        print(f"  Loaded {ticker} from cache: {len(df)} rows")
        return df

    print(f"  Downloading {ticker} from yfinance...")
    end = end_date or pd.Timestamp.now().strftime("%Y-%m-%d")

    for attempt in range(3):
        try:
            data = yf.download(ticker, start=start_date, end=end, progress=False, auto_adjust=True)
            break
        except Exception as e:
            if attempt < 2:
                print(f"  Attempt {attempt+1} failed: {e}. Retrying in 5s...")
                time.sleep(5)
            else:
                raise RuntimeError(f"Failed to download {ticker} after 3 attempts: {e}")

    if data.empty:
        raise ValueError(f"No data returned for {ticker}")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data.index = pd.to_datetime(data.index)
    data.index.name = "timestamp"

    required = ["Open", "High", "Low", "Close", "Volume"]
    for col in required:
        if col not in data.columns:
            raise ValueError(f"Missing column {col} for {ticker}")

    data = data[required].copy()
    data.columns = ["open", "high", "low", "close", "volume"]
    data = data.dropna()

    data.to_parquet(cache_file)
    print(f"  Saved {ticker}: {len(df) if 'df' in dir() else len(data)} rows to {cache_file}")

    return data


def fetch_all_assets(
    tickers: list[str],
    start_date: str = "2014-09-17",
    end_date: Optional[str] = None,
    cache_dir: str = "data/raw",
) -> dict[str, pd.DataFrame]:
    results = {}
    for ticker in tickers:
        results[ticker] = fetch_asset(ticker, start_date, end_date, cache_dir)
    return results
