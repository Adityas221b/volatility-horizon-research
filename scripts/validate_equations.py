from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"
ASSETS = ["BTC-USD", "ETH-USD", "SOL-USD"]
HORIZONS = [1, 3, 7, 14, 30]

EQUATION_COEFFS = {
    "BTC-USD": {
        "intercept": 0.5128,
        "inv_h": 0.1208,
        "log_vol": -0.0107,
        "kurtosis": 0.0020,
        "drawdown": -0.7136,
        "h_logvol": 0.0022,
    },
    "ETH-USD": {
        "intercept": 0.1534,
        "inv_h": -0.2600,
        "log_vol": 0.0046,
        "kurtosis": 0.0133,
        "drawdown": -1.0631,
        "h_logvol": 0.0032,
    },
    "SOL-USD": {
        "intercept": 0.1662,
        "inv_h": 0.0661,
        "log_vol": -0.1591,
        "kurtosis": -0.0215,
        "drawdown": -0.0299,
        "h_logvol": 0.0003,
    },
}

# Per-horizon coefficients (from the per-horizon fit)
PER_HORIZON_COEFFS = {
    "BTC-USD": {
        1:   {"intercept": 0.479, "log_vol": 0.0247, "kurtosis": 0.01928, "drawdown": -0.8319},
        3:   {"intercept": 0.555, "log_vol": 0.0314, "kurtosis": 0.01720, "drawdown": -0.7528},
        7:   {"intercept": 0.458, "log_vol": 0.0119, "kurtosis": 0.00908, "drawdown": -0.9083},
        14:  {"intercept": 0.413, "log_vol": -0.0317, "kurtosis": -0.00591, "drawdown": -0.6622},
        30:  {"intercept": 0.187, "log_vol": -0.0910, "kurtosis": -0.00662, "drawdown": -0.3131},
    },
}


def apply_equation(df: pd.DataFrame, coeffs: dict) -> np.ndarray:
    log_vol = np.log(df["garman_klass_vol_21"].clip(lower=1e-6)).values
    kurt = df["kurtosis_21"].fillna(0).values
    dd = df["current_drawdown"].fillna(0).values
    h = df["horizon"].values.astype(float)

    p_star_pred = (
        coeffs["intercept"]
        + coeffs.get("inv_h", 0) / h
        + coeffs.get("log_vol", 0) * log_vol
        + coeffs.get("kurtosis", 0) * kurt
        + coeffs.get("drawdown", 0) * dd
        + coeffs.get("h_logvol", 0) * h * log_vol
    )
    return np.clip(p_star_pred, 0.1, 3.0)


def apply_per_horizon_equation(df: pd.DataFrame, coeffs: dict) -> np.ndarray:
    log_vol = np.log(df["garman_klass_vol_21"].clip(lower=1e-6)).values
    kurt = df["kurtosis_21"].fillna(0).values
    dd = df["current_drawdown"].fillna(0).values
    h = df["horizon"].values

    p_star_pred = np.full(len(df), np.nan)
    for hi in coeffs:
        mask = h == hi
        c = coeffs[hi]
        p_star_pred[mask] = (
            c["intercept"]
            + c.get("log_vol", 0) * log_vol[mask]
            + c.get("kurtosis", 0) * kurt[mask]
            + c.get("drawdown", 0) * dd[mask]
        )
    return np.clip(p_star_pred, 0.1, 3.0)


def validate():
    master = pd.read_parquet(RESULTS_DIR / "master_pstar_dataset.parquet")
    master = master[master["window_type"] == "expanding"].copy()

    print("=" * 80)
    print("VALIDATION: Equation-Predicted p* vs Actual p*")
    print("=" * 80)

    # === 1. Overall metrics ===
    print("\n--- 1. OVERALL FIT METRICS (Unified Equation) ---")
    for asset in ASSETS:
        sub = master[master["asset"] == asset].copy()
        coeffs = EQUATION_COEFFS[asset]
        sub["p_pred"] = apply_equation(sub, coeffs)

        valid = sub[["p_star", "p_pred"]].dropna()
        actual = valid["p_star"].values
        predicted = valid["p_pred"].values

        ss_res = np.sum((actual - predicted) ** 2)
        ss_tot = np.sum((actual - actual.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot
        mae = np.mean(np.abs(actual - predicted))
        rmse = np.sqrt(np.mean((actual - predicted) ** 2))
        corr = np.corrcoef(actual, predicted)[0, 1]

        print(f"\n  {asset} (unified equation, n={len(valid)}):")
        print(f"    R²={r2:.4f}  MAE={mae:.4f}  RMSE={rmse:.4f}  Corr={corr:.4f}")
        print(f"    Actual  p*: mean={actual.mean():.3f}  std={actual.std():.3f}  "
              f"min={actual.min():.3f}  max={actual.max():.3f}")
        print(f"    Predicted:  mean={predicted.mean():.3f}  std={predicted.std():.3f}  "
              f"min={predicted.min():.3f}  max={predicted.max():.3f}")

    # === 2. Per-horizon metrics ===
    print("\n\n--- 2. PER-HORIZON FIT METRICS (Unified Equation) ---")
    for asset in ASSETS:
        print(f"\n  {asset}:")
        for h in HORIZONS:
            sub = master[(master["asset"] == asset) & (master["horizon"] == h)].copy()
            coeffs = EQUATION_COEFFS[asset]
            sub["p_pred"] = apply_equation(sub, coeffs)
            valid = sub[["p_star", "p_pred"]].dropna()
            actual = valid["p_star"].values
            predicted = valid["p_pred"].values

            if len(actual) < 10:
                continue

            ss_res = np.sum((actual - predicted) ** 2)
            ss_tot = np.sum((actual - actual.mean()) ** 2)
            r2 = 1 - ss_res / ss_tot
            mae = np.mean(np.abs(actual - predicted))
            bias = np.mean(predicted - actual)
            print(f"    h={h:2d}: R²={r2:7.4f}  MAE={mae:.4f}  Bias={bias:+.4f}  "
                  f"n={len(valid)}  pred_range=[{predicted.min():.3f},{predicted.max():.3f}]")

    # === 3. Per-horizon equation (better fit) ===
    print("\n\n--- 3. PER-HORIZON EQUATION FIT (separate coefficients per h) ---")
    for asset in ASSETS:
        if asset not in PER_HORIZON_COEFFS:
            continue
        print(f"\n  {asset}:")
        for h in HORIZONS:
            sub = master[(master["asset"] == asset) & (master["horizon"] == h)].copy()
            coeffs = PER_HORIZON_COEFFS[asset]
            sub["p_pred"] = apply_per_horizon_equation(sub, {h: coeffs[h]})
            valid = sub[["p_star", "p_pred"]].dropna()
            actual = valid["p_star"].values
            predicted = valid["p_pred"].values

            if len(actual) < 10:
                continue

            ss_res = np.sum((actual - predicted) ** 2)
            ss_tot = np.sum((actual - actual.mean()) ** 2)
            r2 = 1 - ss_res / ss_tot
            mae = np.mean(np.abs(actual - predicted))
            bias = np.mean(predicted - actual)
            print(f"    h={h:2d}: R²={r2:7.4f}  MAE={mae:.4f}  Bias={bias:+.4f}  "
                  f"pred_range=[{predicted.min():.3f},{predicted.max():.3f}]")

    # === 4. Regime breakdown ===
    print("\n\n--- 4. REGIME BREAKDOWN (Unified Equation, h=7) ---")
    for asset in ASSETS:
        sub = master[(master["asset"] == asset) & (master["horizon"] == 7)].copy()
        sub["p_pred"] = apply_equation(sub, EQUATION_COEFFS[asset])
        v25 = sub["garman_klass_vol_21"].quantile(0.25)
        v75 = sub["garman_klass_vol_21"].quantile(0.75)
        sub["vol_regime"] = np.where(sub["garman_klass_vol_21"] > v75, "HIGH",
                            np.where(sub["garman_klass_vol_21"] < v25, "LOW", "NORMAL"))

        print(f"\n  {asset} h=7:")
        for regime in ["LOW", "NORMAL", "HIGH"]:
            rr = sub[sub["vol_regime"] == regime]
            if len(rr) < 10:
                continue
            actual_mean = rr["p_star"].mean()
            pred_mean = rr["p_pred"].mean()
            mae = np.mean(np.abs(rr["p_star"].values - rr["p_pred"].values))
            print(f"    {regime:7s}: actual_p*={actual_mean:.3f}  pred_p*={pred_mean:.3f}  "
                  f"MAE={mae:.4f}  n={len(rr)}")

    # === 5. Error distribution ===
    print("\n\n--- 5. ERROR DISTRIBUTION (actual - predicted, unified, all assets) ---")
    for asset in ASSETS:
        sub = master[master["asset"] == asset].copy()
        sub["p_pred"] = apply_equation(sub, EQUATION_COEFFS[asset])
        error = sub["p_star"] - sub["p_pred"]
        error = error.dropna()
        print(f"\n  {asset} (n={len(error)}):")
        print(f"    Mean error:   {error.mean():+.4f}")
        print(f"    Median error: {error.median():+.4f}")
        print(f"    Std error:    {error.std():.4f}")
        print(f"    MAE:          {np.abs(error).mean():.4f}")
        print(f"    P10: {error.quantile(0.10):+.4f}  P25: {error.quantile(0.25):+.4f}  "
              f"P50: {error.quantile(0.50):+.4f}  P75: {error.quantile(0.75):+.4f}  "
              f"P90: {error.quantile(0.90):+.4f}")
        print(f"    % within 0.2: {(np.abs(error) < 0.2).mean()*100:.1f}%")
        print(f"    % within 0.5: {(np.abs(error) < 0.5).mean()*100:.1f}%")
        print(f"    % within 1.0: {(np.abs(error) < 1.0).mean()*100:.1f}%")

    # === 6. Time-series breakdown (early vs late) ===
    print("\n\n--- 6. TIME PERIOD BREAKDOWN (unified equation) ---")
    for asset in ASSETS:
        sub = master[master["asset"] == asset].copy()
        sub["p_pred"] = apply_equation(sub, EQUATION_COEFFS[asset])
        sub["timestamp"] = pd.to_datetime(sub["timestamp"])

        print(f"\n  {asset}:")
        periods = [
            ("2014-2017", "2014-01-01", "2017-12-31"),
            ("2018-2019", "2018-01-01", "2019-12-31"),
            ("2020-COVID", "2020-01-01", "2020-12-31"),
            ("2021-2022", "2021-01-01", "2022-12-31"),
            ("2023-2026", "2023-01-01", "2026-12-31"),
        ]
        for label, start, end in periods:
            period = sub[(sub["timestamp"] >= start) & (sub["timestamp"] <= end)]
            valid = period[["p_star", "p_pred"]].dropna()
            if len(valid) < 10:
                continue
            actual = valid["p_star"].values
            predicted = valid["p_pred"].values
            ss_res = np.sum((actual - predicted) ** 2)
            ss_tot = np.sum((actual - actual.mean()) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
            mae = np.mean(np.abs(actual - predicted))
            print(f"    {label:12s}: R²={r2:7.4f}  MAE={mae:.4f}  "
                  f"actual_mean={actual.mean():.3f}  pred_mean={predicted.mean():.3f}  n={len(valid)}")

    # === 7. Where equation works vs fails ===
    print("\n\n--- 7. WHEN DOES THE EQUATION WORK vs FAIL? ---")
    for asset in ASSETS:
        sub = master[master["asset"] == asset].copy()
        sub["p_pred"] = apply_equation(sub, EQUATION_COEFFS[asset])
        sub["abs_error"] = np.abs(sub["p_star"] - sub["p_pred"])

        best_20 = sub.nsmallest(int(len(sub) * 0.2), "abs_error")
        worst_20 = sub.nlargest(int(len(sub) * 0.2), "abs_error")

        print(f"\n  {asset}:")
        print(f"    Best 20% (MAE={best_20['abs_error'].mean():.4f}):")
        print(f"      mean_p*={best_20['p_star'].mean():.3f}  mean_vol={best_20['garman_klass_vol_21'].mean():.4f}  "
              f"mean_dd={best_20['current_drawdown'].mean():.3f}  mean_h={best_20['horizon'].mean():.1f}")
        print(f"    Worst 20% (MAE={worst_20['abs_error'].mean():.4f}):")
        print(f"      mean_p*={worst_20['p_star'].mean():.3f}  mean_vol={worst_20['garman_klass_vol_21'].mean():.4f}  "
              f"mean_dd={worst_20['current_drawdown'].mean():.3f}  mean_h={worst_20['horizon'].mean():.1f}")

    # === 8. Volatility forecast validation ===
    print("\n\n--- 8. VOLATILITY FORECAST: EQUATION p* vs FIXED p=2.0 ---")
    print("  (Using M_t(p*) as forecast for realized RV)")
    for asset in ASSETS:
        from src.features.power_measures import compute_M_single

        sub_raw = pd.read_parquet(f"data/processed/{asset.replace('-', '_')}.parquet")
        returns = sub_raw["log_return"].values
        timestamps = sub_raw.index.values

        master_sub = master[(master["asset"] == asset) & (master["horizon"] == 7)].copy()
        master_sub["p_pred"] = apply_equation(master_sub, EQUATION_COEFFS[asset])
        master_sub["timestamp"] = pd.to_datetime(master_sub["timestamp"])

        eq_errors = []
        fixed2_errors = []
        fixed1_errors = []

        for _, row in master_sub.iterrows():
            ts = row["timestamp"]
            t_idx = np.where(timestamps == ts)[0]
            if len(t_idx) == 0:
                continue
            t = t_idx[0]
            if t < 252 or t + 7 >= len(returns):
                continue

            window = returns[t - 252: t]
            mu = window.mean()
            realized = np.sqrt(np.sum(returns[t:t + 7] ** 2))

            p_eq = row["p_pred"]
            M_eq = compute_M_single(window, mu, p_eq)
            M_p2 = compute_M_single(window, mu, 2.0)
            M_p1 = compute_M_single(window, mu, 1.0)

            eq_errors.append(abs(M_eq - realized))
            fixed2_errors.append(abs(M_p2 - realized))
            fixed1_errors.append(abs(M_p1 - realized))

        if eq_errors:
            eq_errors = np.array(eq_errors)
            fixed2_errors = np.array(fixed2_errors)
            fixed1_errors = np.array(fixed1_errors)
            print(f"\n  {asset} h=7 (n={len(eq_errors)}):")
            print(f"    Equation p*: MAE={eq_errors.mean():.4f}  RMSE={np.sqrt(np.mean(eq_errors**2)):.4f}")
            print(f"    Fixed p=2.0: MAE={fixed2_errors.mean():.4f}  RMSE={np.sqrt(np.mean(fixed2_errors**2)):.4f}")
            print(f"    Fixed p=1.0: MAE={fixed1_errors.mean():.4f}  RMSE={np.sqrt(np.mean(fixed1_errors**2)):.4f}")


if __name__ == "__main__":
    validate()
