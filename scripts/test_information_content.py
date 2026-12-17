from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from src.models.state_analysis import load_returns, get_power_grid

RESULTS_DIR = Path("results")
ASSETS = ["BTC-USD", "ETH-USD", "SOL-USD"]
HORIZON = 7
MIN_TRAIN = 504


def main():
    print("=" * 70)
    print("PHASE 4: INFORMATION CONTENT TEST")
    print("=" * 70)
    print("Does p* contain information beyond ordinary volatility?")
    print()

    power_grid = get_power_grid()
    all_results = {}

    for asset in ASSETS:
        print(f"\n{'='*70}")
        print(f"  {asset}")
        print(f"{'='*70}")

        ticker = asset.replace("-", "_")
        returns, timestamps = load_returns(asset)
        features = pd.read_parquet(f"data/processed/{ticker}_features.parquet")
        master = pd.read_parquet(RESULTS_DIR / "master_pstar_dataset.parquet")

        asset_master = master[(master["asset"] == asset) & (master["horizon"] == HORIZON)].copy()
        asset_master = asset_master.sort_values("timestamp").reset_index(drop=True)

        # Align features
        n = len(asset_master)
        pstar = asset_master["p_star"].values
        vol = asset_master["garman_klass_vol_21"].values
        kurt = asset_master["kurtosis_21"].values
        dd = asset_master["current_drawdown"].values
        realized = asset_master["realized_target"].values

        # Walk-forward OOS
        pred1, pred2, pred3 = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)

        for t in range(MIN_TRAIN, n):
            # Train
            X1_train = vol[:t].reshape(-1, 1)
            X2_train = np.column_stack([vol[:t], pstar[:t]])
            X3_train = np.column_stack([vol[:t], pstar[:t], kurt[:t], dd[:t]])
            y_train = realized[:t]

            valid_train = ~(np.isnan(X1_train).any(axis=1) | np.isnan(y_train))
            if valid_train.sum() < 50:
                continue

            # Test
            if np.isnan(vol[t]) or np.isnan(pstar[t]):
                continue

            X1_test = vol[t:t + 1].reshape(-1, 1)
            X2_test = np.array([[vol[t], pstar[t]]])
            X3_test = np.array([[vol[t], pstar[t], kurt[t], dd[t]]])

            m1 = LinearRegression().fit(X1_train[valid_train], y_train[valid_train])
            m2 = LinearRegression().fit(X2_train[valid_train], y_train[valid_train])
            m3 = LinearRegression().fit(X3_train[valid_train], y_train[valid_train])

            pred1[t] = m1.predict(X1_test)[0]
            pred2[t] = m2.predict(X2_test)[0]
            pred3[t] = m3.predict(X3_test)[0]

        # Compute OOS errors
        valid_oos = ~np.isnan(pred1) & ~np.isnan(pred2) & ~np.isnan(pred3) & ~np.isnan(realized)

        models = {"baseline_vol": pred1, "vol+pstar": pred2, "vol+pstar+kurt+dd": pred3}
        metrics = {}
        for name, pred in models.items():
            err = realized[valid_oos] - pred[valid_oos]
            mae = np.mean(np.abs(err))
            rmse = np.sqrt(np.mean(err ** 2))
            metrics[name] = {"mae": mae, "rmse": rmse}
            print(f"  {name:<25s}: MAE={mae:.4f}, RMSE={rmse:.4f}")

        # Improvement from adding p*
        imp_mae = (metrics["baseline_vol"]["mae"] - metrics["vol+pstar"]["mae"]) / metrics["baseline_vol"]["mae"] * 100
        imp_rmse = (metrics["baseline_vol"]["rmse"] - metrics["vol+pstar"]["rmse"]) / metrics["baseline_vol"]["rmse"] * 100
        print(f"\n  Improvement from adding p*:")
        print(f"    MAE:  {imp_mae:+.2f}%")
        print(f"    RMSE: {imp_rmse:+.2f}%")

        # DM test: baseline vs vol+pstar
        err1 = (realized[valid_oos] - pred1[valid_oos]) ** 2
        err2 = (realized[valid_oos] - pred2[valid_oos]) ** 2
        d = err1 - err2
        dm_stat = d.mean() / (d.std() / np.sqrt(len(d)) + 1e-10)
        dm_pval = 2 * (1 - __import__("scipy").stats.norm.cdf(abs(dm_stat)))
        print(f"    DM test (baseline vs vol+pstar): stat={dm_stat:.4f}, p={dm_pval:.4f}")

        # Full model improvement
        imp_full_mae = (metrics["baseline_vol"]["mae"] - metrics["vol+pstar+kurt+dd"]["mae"]) / metrics["baseline_vol"]["mae"] * 100
        print(f"\n  Full model improvement (vol+pstar+kurt+dd):")
        print(f"    MAE:  {imp_full_mae:+.2f}%")

        all_results[asset] = {
            "metrics": metrics,
            "dm_stat": dm_stat, "dm_pval": dm_pval,
            "improvement_pstar": imp_mae,
            "improvement_full": imp_full_mae,
        }

    # Summary
    print(f"\n\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"{'Asset':<12s} {'MAE baseline':>14s} {'MAE+pstar':>14s} {'Improvement':>12s} {'DM p-val':>10s}")
    print(f"{'-'*12} {'-'*14} {'-'*14} {'-'*12} {'-'*10}")
    for asset, data in all_results.items():
        m = data["metrics"]
        print(f"  {asset:<12s} {m['baseline_vol']['mae']:>14.4f} {m['vol+pstar']['mae']:>14.4f} "
              f"{data['improvement_pstar']:>+11.2f}% {data['dm_pval']:>10.4f}")

    with open(RESULTS_DIR / "information_content_results.pkl", "wb") as f:
        pickle.dump(all_results, f)

    print(f"\nSaved: results/information_content_results.pkl")
    print("=" * 70)


if __name__ == "__main__":
    main()
