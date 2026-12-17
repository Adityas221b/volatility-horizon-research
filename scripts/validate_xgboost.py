from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from src.models.pstar_xgboost import (
    full_xgb_pipeline, compute_xgb_metrics, walk_forward_xgb,
    fit_xgb_quantile_per_asset, predict_xgb_envelope,
    summarize_xgb_importance, pinball_loss, quantile_coverage,
)
from src.models.pstar_quantile import build_design_matrix as linear_build
from src.evaluation.forecast_metrics import pinball_loss as pb_linear

RESULTS_DIR = Path("results")
ASSETS = ["BTC-USD", "ETH-USD", "SOL-USD"]
HORIZONS = [1, 3, 7, 14, 30]
TAUS = [0.10, 0.25, 0.50, 0.75, 0.90]


def validate():
    master = pd.read_parquet(RESULTS_DIR / "master_pstar_dataset.parquet")
    master = master[master["window_type"] == "expanding"].copy()

    print("=" * 80)
    print("XGBOOST QUANTILE REGRESSION VALIDATION")
    print("=" * 80)

    # === 1. Full pipeline ===
    pipeline = full_xgb_pipeline(master, taus=TAUS, min_train=504, retrain_every=252)
    envelope = pipeline["envelope"]
    per_asset_metrics = pipeline["per_asset_metrics"]
    importance = pipeline["importance"]

    # === 1. Overall metrics ===
    print("\n" + "=" * 80)
    print("1. OVERALL XGBOOST QUANTILE METRICS")
    print("=" * 80)
    for asset in ASSETS:
        print(f"\n  {asset}:")
        m = per_asset_metrics.get(asset, {})
        for tau in TAUS:
            if tau in m:
                mm = m[tau]
                print(f"    Q{int(tau*100):02d}: MAE={mm['mae']:.4f}  "
                      f"Pinball={mm['pinball_loss']:.4f}  "
                      f"Cov={mm['coverage']:.3f}  "
                      f"Bias={mm['bias']:+.4f}  "
                      f"pred_std={mm['pred_std']:.3f}  "
                      f"n={mm['n_obs']}")
        if "interval_80" in m:
            iv = m["interval_80"]
            print(f"    80% Interval: coverage={iv['coverage']:.3f}  "
                  f"width={iv['mean_width']:.3f}  score={iv['score']:.4f}")
        if "interval_50" in m:
            iv = m["interval_50"]
            print(f"    50% Interval: coverage={iv['coverage']:.3f}  "
                  f"width={iv['mean_width']:.3f}  score={iv['score']:.4f}")

    # === 2. XGB Q50 vs Linear Q50 vs OLS ===
    print("\n" + "=" * 80)
    print("2. XGB Q50 vs LINEAR Q50 vs OLS (MAE)")
    print("=" * 80)

    linear_envelope = pd.read_parquet(RESULTS_DIR / "quantile_predictions.parquet")

    ols_coeffs = {
        "BTC-USD": {"intercept": 0.5128, "1/h": 0.1208, "log_vol": -0.0107,
                     "kurtosis": 0.0020, "drawdown": -0.7136, "h*log_vol": 0.0022},
        "ETH-USD": {"intercept": 0.1534, "1/h": -0.2600, "log_vol": 0.0046,
                     "kurtosis": 0.0133, "drawdown": -1.0631, "h*log_vol": 0.0032},
        "SOL-USD": {"intercept": 0.1662, "1/h": 0.0661, "log_vol": -0.1591,
                     "kurtosis": -0.0215, "drawdown": -0.0299, "h*log_vol": 0.0003},
    }

    for asset in ASSETS:
        sub = master[master["asset"] == asset].copy()

        # OLS
        X, feat_names, valid = linear_build(sub)
        X_c = np.column_stack([np.ones(valid.sum()), X])
        ols_coefs = np.array([ols_coeffs[asset]["intercept"]] +
                             [ols_coeffs[asset].get(f, 0) for f in feat_names])
        ols_pred = np.clip(X_c @ ols_coefs, 0.1, 3.0)
        sub = sub.copy()
        sub["ols"] = np.nan
        sub.loc[sub.index[valid], "ols"] = ols_pred

        # Linear Q50
        lin = linear_envelope[linear_envelope["asset"] == asset][["timestamp", "p_pred_50"]].copy()
        lin = lin.rename(columns={"p_pred_50": "lin_q50"})

        # XGB Q50
        xgb = envelope[envelope["asset"] == asset][["timestamp", "p_pred_50"]].copy()
        xgb = xgb.rename(columns={"p_pred_50": "xgb_q50"})

        merged = sub[["timestamp", "p_star", "ols"]].merge(lin, on="timestamp", how="inner")
        merged = merged.merge(xgb, on="timestamp", how="inner")
        merged = merged.dropna()

        a = merged["p_star"].values
        ols_mae = np.mean(np.abs(a - merged["ols"].values))
        lin_mae = np.mean(np.abs(a - merged["lin_q50"].values))
        xgb_mae = np.mean(np.abs(a - merged["xgb_q50"].values))

        ols_std = np.std(merged["ols"].values)
        lin_std = np.std(merged["lin_q50"].values)
        xgb_std = np.std(merged["xgb_q50"].values)
        act_std = np.std(a)

        print(f"\n  {asset} (n={len(a)}):")
        print(f"    Actual p*:    std={act_std:.3f}  range=[{a.min():.3f},{a.max():.3f}]")
        print(f"    OLS:          MAE={ols_mae:.4f}  std={ols_std:.3f}")
        print(f"    Linear Q50:   MAE={lin_mae:.4f}  std={lin_std:.3f}")
        print(f"    XGB Q50:      MAE={xgb_mae:.4f}  std={xgb_std:.3f}")

    # === 3. Per-horizon XGB Q50 ===
    print("\n" + "=" * 80)
    print("3. PER-HORIZON XGB Q50 METRICS")
    print("=" * 80)
    for asset in ASSETS:
        print(f"\n  {asset}:")
        for h in HORIZONS:
            mask = (envelope["asset"] == asset) & (envelope["horizon"] == h)
            sub = envelope[mask].dropna(subset=["p_star", "p_pred_50"])
            if len(sub) < 10:
                continue
            a = sub["p_star"].values
            p = sub["p_pred_50"].values
            mae_val = np.mean(np.abs(a - p))
            bias_val = np.mean(p - a)
            print(f"    h={h:2d}: MAE={mae_val:.4f}  Bias={bias_val:+.4f}  "
                  f"pred_std={np.std(p):.3f}  n={len(sub)}")

    # === 4. Coverage by horizon ===
    print("\n" + "=" * 80)
    print("4. 80% INTERVAL COVERAGE BY HORIZON")
    print("=" * 80)
    for asset in ASSETS:
        print(f"\n  {asset}:")
        for h in HORIZONS:
            mask = (envelope["asset"] == asset) & (envelope["horizon"] == h)
            sub = envelope[mask].dropna(subset=["p_star", "p_pred_10", "p_pred_90"])
            if len(sub) < 10:
                continue
            a = sub["p_star"].values
            lo = sub["p_pred_10"].values
            hi = sub["p_pred_90"].values
            covered = np.sum((a >= lo) & (a <= hi))
            pct = covered / len(a) * 100
            w = np.mean(hi - lo)
            print(f"    h={h:2d}: coverage={pct:.1f}%  width={w:.3f}  n={len(sub)}")

    # === 5. Feature importance ===
    print("\n" + "=" * 80)
    print("5. FEATURE IMPORTANCE (Q50)")
    print("=" * 80)
    if not importance.empty:
        for asset in ASSETS:
            ai = importance[importance["asset"] == asset]
            if ai.empty:
                continue
            q50_col = 0.50
            if q50_col in ai.columns:
                top = ai.sort_values(q50_col, ascending=False).head(10)
                print(f"\n  {asset} (top 10 features):")
                for _, row in top.iterrows():
                    print(f"    {row['feature']:25s}: {row[q50_col]:.4f}")

    # === 6. Regime breakdown ===
    print("\n" + "=" * 80)
    print("6. REGIME BREAKDOWN (XGB Q50, h=7)")
    print("=" * 80)
    for asset in ASSETS:
        mask = (envelope["asset"] == asset) & (envelope["horizon"] == 7)
        sub = envelope[mask].copy()
        vol_col = "garman_klass_vol_21"
        if vol_col not in sub.columns:
            sub = sub.merge(
                master[(master["asset"] == asset) & (master["horizon"] == 7)][
                    ["timestamp", vol_col]
                ],
                on="timestamp", how="left", suffixes=("", "_m"),
            )
        v25 = sub[vol_col].quantile(0.25)
        v75 = sub[vol_col].quantile(0.75)
        sub["regime"] = np.where(sub[vol_col] > v75, "HIGH",
                                 np.where(sub[vol_col] < v25, "LOW", "NORMAL"))

        print(f"\n  {asset} h=7:")
        for regime in ["LOW", "NORMAL", "HIGH"]:
            rr = sub[sub["regime"] == regime].dropna(subset=["p_star", "p_pred_50"])
            if len(rr) < 10:
                continue
            a = rr["p_star"].values
            p = rr["p_pred_50"].values
            mae_val = np.mean(np.abs(a - p))
            lo = rr["p_pred_10"].values if "p_pred_10" in rr.columns else None
            hi = rr["p_pred_90"].values if "p_pred_90" in rr.columns else None
            cov_str = ""
            if lo is not None and hi is not None:
                cov = np.sum((a >= lo) & (a <= hi)) / len(a) * 100
                cov_str = f"  80%_cov={cov:.0f}%"
            print(f"    {regime:7s}: actual={a.mean():.3f}  pred={p.mean():.3f}  "
                  f"MAE={mae_val:.4f}{cov_str}  n={len(rr)}")

    # === 7. Volatility forecast ===
    print("\n" + "=" * 80)
    print("7. VOLATILITY FORECAST (h=7): XGB Q50 vs Fixed-p")
    print("=" * 80)
    from src.features.power_measures import compute_M_single

    for asset in ASSETS:
        sub_raw = pd.read_parquet(f"data/processed/{asset.replace('-', '_')}.parquet")
        returns = sub_raw["log_return"].values
        timestamps = sub_raw.index.values

        asset_env = envelope[(envelope["asset"] == asset) & (envelope["horizon"] == 7)].copy()
        asset_env = asset_env.merge(
            master[(master["asset"] == asset) & (master["horizon"] == 7)][
                ["timestamp", "garman_klass_vol_21"]
            ],
            on="timestamp", how="left", suffixes=("", "_feat"),
        )

        q50_e, f2_e, f1_e = [], [], []
        for _, row in asset_env.iterrows():
            t_idx = np.where(timestamps == row["timestamp"])[0]
            if len(t_idx) == 0:
                continue
            t = t_idx[0]
            if t < 252 or t + 7 >= len(returns):
                continue
            window = returns[t - 252: t]
            mu = window.mean()
            realized = np.sqrt(np.sum(returns[t:t + 7] ** 2))

            M_q50 = compute_M_single(window, mu, row["p_pred_50"])
            M_p2 = compute_M_single(window, mu, 2.0)
            M_p1 = compute_M_single(window, mu, 1.0)

            q50_e.append(abs(M_q50 - realized))
            f2_e.append(abs(M_p2 - realized))
            f1_e.append(abs(M_p1 - realized))

        if q50_e:
            q50_arr = np.array(q50_e)
            f2_arr = np.array(f2_e)
            f1_arr = np.array(f1_e)
            print(f"\n  {asset} h=7 (n={len(q50_arr)}):")
            print(f"    XGB Q50:      MAE={q50_arr.mean():.4f}  RMSE={np.sqrt(np.mean(q50_arr**2)):.4f}")
            print(f"    Fixed p=2.0:  MAE={f2_arr.mean():.4f}  RMSE={np.sqrt(np.mean(f2_arr**2)):.4f}")
            print(f"    Fixed p=1.0:  MAE={f1_arr.mean():.4f}  RMSE={np.sqrt(np.mean(f1_arr**2)):.4f}")

    # === 8. Save ===
    print("\n" + "=" * 80)
    print("8. SAVE RESULTS")
    print("=" * 80)
    envelope.to_parquet(RESULTS_DIR / "xgboost_predictions.parquet", index=False)

    metrics_rows = []
    for asset, m in per_asset_metrics.items():
        for tau in TAUS:
            if tau in m:
                metrics_rows.append({"asset": asset, "tau": tau, **m[tau]})
    pd.DataFrame(metrics_rows).to_csv(RESULTS_DIR / "xgboost_metrics.csv", index=False)

    if not importance.empty:
        importance.to_csv(RESULTS_DIR / "xgboost_importance.csv", index=False)

    print("  Saved: xgboost_predictions.parquet, xgboost_metrics.csv, xgboost_importance.csv")
    print("\n" + "=" * 80)
    print("VALIDATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    validate()
