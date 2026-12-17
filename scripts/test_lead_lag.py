from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from src.models.state_analysis import (
    load_returns, compute_pstar_series, cross_correlate, get_power_grid,
)

RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures"
ASSETS = ["BTC-USD", "ETH-USD", "SOL-USD"]
HORIZON = 7
MAX_LAG = 30
N_BOOT = 1000


def main():
    print("=" * 70)
    print("PHASE 3: LEAD-LAG ANALYSIS")
    print("=" * 70)
    print("Goal: Does p* lead or lag market state changes?")
    print()

    power_grid = get_power_grid()
    all_results = {}

    for asset in ASSETS:
        print(f"\n{'='*70}")
        print(f"  {asset}")
        print(f"{'='*70}")

        returns, timestamps = load_returns(asset)
        pstar = compute_pstar_series(returns, power_grid, horizon=HORIZON, verbose=False)
        dpstar = np.diff(pstar)

        # Load features
        ticker = asset.replace("-", "_")
        features = pd.read_parquet(f"data/processed/{ticker}_features.parquet")
        features = features.iloc[:len(returns)]

        # Market state variables
        variables = {}
        for col in ["garman_klass_vol_21", "kurtosis_21", "current_drawdown",
                     "vol_of_vol_21", "return_7d", "jump_intensity_21"]:
            if col in features.columns:
                variables[col] = features[col].values

        asset_results = {"dpstar": dpstar}

        # Cross-correlation for each variable
        for var_name, var_values in variables.items():
            print(f"\n  Variable: {var_name}")

            # Align lengths
            n = min(len(dpstar), len(var_values) - 1)
            x = dpstar[:n]
            y = var_values[1:n + 1]  # shift by 1 to align timestamps

            lags, corrs = cross_correlate(x, y, MAX_LAG)

            # Bootstrap confidence bands
            corr_boot = np.zeros((N_BOOT, len(lags)))
            for b in range(N_BOOT):
                x_shuf = np.random.permutation(x)
                _, corr_boot[b] = cross_correlate(x_shuf, y, MAX_LAG)

            ci_lower = np.percentile(corr_boot, 2.5, axis=0)
            ci_upper = np.percentile(corr_boot, 97.5, axis=0)

            # Find peak
            peak_lag = lags[np.argmax(np.abs(corrs))]
            peak_corr = corrs[np.argmax(np.abs(corrs))]

            # Check significance
            peak_idx = np.argmax(np.abs(corrs))
            significant = corrs[peak_idx] > ci_upper[peak_idx] or corrs[peak_idx] < ci_lower[peak_idx]

            print(f"    Peak: lag={peak_lag}, corr={peak_corr:.4f}, significant={significant}")
            if peak_lag < 0:
                print(f"    -> p* LEADS {var_name} by {-peak_lag} days")
            elif peak_lag > 0:
                print(f"    -> p* LAGS {var_name} by {peak_lag} days")
            else:
                print(f"    -> Contemporaneous relationship")

            asset_results[var_name] = {
                "lags": lags, "corrs": corrs,
                "ci_lower": ci_lower, "ci_upper": ci_upper,
                "peak_lag": peak_lag, "peak_corr": peak_corr,
                "significant": significant,
            }

        all_results[asset] = asset_results

    # Save
    with open(RESULTS_DIR / "lead_lag_results.pkl", "wb") as f:
        pickle.dump(all_results, f)

    # Print summary table
    print(f"\n\n{'='*70}")
    print("SUMMARY: Lead-Lag Relationships")
    print(f"{'='*70}")
    print(f"{'Asset':<12s} {'Variable':<25s} {'Peak lag':>8s} {'Peak corr':>10s} {'Sig?':>6s}")
    print(f"{'-'*12} {'-'*25} {'-'*8} {'-'*10} {'-'*6}")
    for asset, data in all_results.items():
        for var_name, var_data in data.items():
            if var_name == "dpstar":
                continue
            lag = var_data["peak_lag"]
            corr = var_data["peak_corr"]
            sig = "YES" if var_data["significant"] else "no"
            direction = "LEADS" if lag < 0 else ("LAGS" if lag > 0 else "SAME")
            print(f"  {asset:<12s} {var_name:<25s} {lag:>+5d}d ({direction}) {corr:>+10.4f} {sig:>6s}")

    print(f"\nSaved: results/lead_lag_results.pkl")
    print("=" * 70)


if __name__ == "__main__":
    main()
