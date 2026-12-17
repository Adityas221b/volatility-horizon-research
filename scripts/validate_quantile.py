from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from src.models.pstar_quantile import (
    full_quantile_pipeline, predict_quantile, pinball_loss,
    quantile_coverage, interval_score, compute_all_quantile_metrics,
    fit_quantile_per_asset, predict_quantile_envelope,
    fit_rolling_quantile, summarize_quantile_coefficients,
)
from src.evaluation.forecast_metrics import compute_all_metrics

RESULTS_DIR = Path("results")
ASSETS = ["BTC-USD", "ETH-USD", "SOL-USD"]
HORIZONS = [1, 3, 7, 14, 30]
TAUS = [0.10, 0.25, 0.50, 0.75, 0.90]


def validate():
    master = pd.read_parquet(RESULTS_DIR / "master_pstar_dataset.parquet")
    master = master[master["window_type"] == "expanding"].copy()

    print("=" * 80)
    print("QUANTILE REGRESSION VALIDATION")
    print("=" * 80)

    # === STEP 1: Fit quantile regressions ===
    pipeline = full_quantile_pipeline(master, taus=TAUS)
    envelope = pipeline["envelope"]
    all_results = pipeline["all_results"]
    per_asset_metrics = pipeline["per_asset_metrics"]

    # === 1. Overall quantile metrics per asset ===
    print("\n" + "=" * 80)
    print("1. OVERALL QUANTILE METRICS")
    print("=" * 80)
    for asset, metrics in per_asset_metrics.items():
        print(f"\n  {asset}:")
        for tau in TAUS:
            if tau in metrics:
                m = metrics[tau]
                print(f"    Q{int(tau*100):02d}: MAE={m['mae']:.4f}  "
                      f"Pinball={m['pinball_loss']:.4f}  "
                      f"Cov={m['coverage']:.3f}  "
                      f"Bias={m['bias']:+.4f}  "
                      f"pred_std={m['pred_std']:.3f}  "
                      f"n={m['n_obs']}")
        if "interval_80" in metrics:
            iv = metrics["interval_80"]
            print(f"    80% Interval: coverage={iv['coverage']:.3f}  "
                  f"width={iv['mean_width']:.3f}  score={iv['score']:.4f}")
        if "interval_50" in metrics:
            iv = metrics["interval_50"]
            print(f"    50% Interval: coverage={iv['coverage']:.3f}  "
                  f"width={iv['mean_width']:.3f}  score={iv['score']:.4f}")

    # === 2. Compare Q50 vs OLS ===
    print("\n" + "=" * 80)
    print("2. Q50 vs OLS EQUATION (MAE for predicting p*)")
    print("=" * 80)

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
        actual = sub["p_star"].values

        # OLS prediction
        from src.models.pstar_quantile import build_design_matrix
        X, feat_names, valid = build_design_matrix(sub)
        X_c = np.column_stack([np.ones(valid.sum()), X])
        ols_coefs = np.array([ols_coeffs[asset]["intercept"]] +
                             [ols_coeffs[asset].get(f, 0) for f in feat_names])
        ols_pred = np.clip(X_c @ ols_coefs, 0.1, 3.0)

        # Q50 prediction
        q50_col = "p_pred_50"
        if q50_col in envelope.columns:
            q50_pred = envelope.loc[envelope["asset"] == asset, q50_col].values
            q50_valid = ~np.isnan(q50_pred) & valid
        else:
            q50_valid = valid
            q50_pred = np.full(valid.sum(), sub["p_star"].mean())

        # Compute metrics
        a = actual[valid]
        ols_p = ols_pred
        q50_p = q50_pred[q50_valid] if q50_valid.sum() > 0 else q50_pred

        min_len = min(len(a), len(ols_p), len(q50_p))
        a, ols_p, q50_p = a[:min_len], ols_p[:min_len], q50_p[:min_len]

        ols_mae = np.mean(np.abs(a - ols_p))
        q50_mae = np.mean(np.abs(a - q50_p))
        ols_std = np.std(ols_p)
        q50_std = np.std(q50_p)
        actual_std = np.std(a)

        print(f"\n  {asset}:")
        print(f"    Actual p*:  std={actual_std:.3f}  range=[{a.min():.3f},{a.max():.3f}]")
        print(f"    OLS:        MAE={ols_mae:.4f}  std={ols_std:.3f}  "
              f"range=[{ols_p.min():.3f},{ols_p.max():.3f}]")
        print(f"    Q50:        MAE={q50_mae:.4f}  std={q50_std:.3f}  "
              f"range=[{q50_p.min():.3f},{q50_p.max():.3f}]")

    # === 3. Per-horizon Q50 metrics ===
    print("\n" + "=" * 80)
    print("3. PER-HORIZON Q50 METRICS")
    print("=" * 80)
    for asset in ASSETS:
        print(f"\n  {asset}:")
        for h in HORIZONS:
            mask = (envelope["asset"] == asset) & (envelope["horizon"] == h)
            sub = envelope[mask].dropna(subset=["p_star", "p_pred_50"])
            if len(sub) < 10:
                continue
            actual = sub["p_star"].values
            predicted = sub["p_pred_50"].values
            mae_val = np.mean(np.abs(actual - predicted))
            coverage = quantile_coverage(actual, predicted)
            bias_val = np.mean(predicted - actual)
            pred_std = np.std(predicted)
            print(f"    h={h:2d}: MAE={mae_val:.4f}  Bias={bias_val:+.4f}  "
                  f"pred_std={pred_std:.3f}  n={len(sub)}")

    # === 4. Coverage by horizon ===
    print("\n" + "=" * 80)
    print("4. COVERAGE BY HORIZON (80% interval)")
    print("=" * 80)
    for asset in ASSETS:
        print(f"\n  {asset}:")
        for h in HORIZONS:
            mask = (envelope["asset"] == asset) & (envelope["horizon"] == h)
            sub = envelope[mask].dropna(subset=["p_star", "p_pred_10", "p_pred_90"])
            if len(sub) < 10:
                continue
            actual = sub["p_star"].values
            lower = sub["p_pred_10"].values
            upper = sub["p_pred_90"].values
            covered = np.sum((actual >= lower) & (actual <= upper))
            pct = covered / len(actual) * 100
            mean_width = np.mean(upper - lower)
            print(f"    h={h:2d}: coverage={pct:.1f}%  (target=80%)  "
                  f"mean_width={mean_width:.3f}  n={len(sub)}")

    # === 5. Regime breakdown (h=7) ===
    print("\n" + "=" * 80)
    print("5. REGIME BREAKDOWN (Q50, h=7)")
    print("=" * 80)
    for asset in ASSETS:
        mask = (envelope["asset"] == asset) & (envelope["horizon"] == 7)
        sub = envelope[mask].copy()
        if "garman_klass_vol_21" not in sub.columns:
            sub = sub.merge(
                master[(master["asset"] == asset) & (master["horizon"] == 7)][
                    ["timestamp", "garman_klass_vol_21"]
                ],
                on="timestamp", how="left", suffixes=("", "_merge"),
            )

        v25 = sub["garman_klass_vol_21"].quantile(0.25)
        v75 = sub["garman_klass_vol_21"].quantile(0.75)
        sub["vol_regime"] = np.where(
            sub["garman_klass_vol_21"] > v75, "HIGH",
            np.where(sub["garman_klass_vol_21"] < v25, "LOW", "NORMAL"),
        )

        print(f"\n  {asset} h=7:")
        for regime in ["LOW", "NORMAL", "HIGH"]:
            rr = sub[sub["vol_regime"] == regime].dropna(subset=["p_star", "p_pred_50"])
            if len(rr) < 10:
                continue
            actual = rr["p_star"].values
            predicted = rr["p_pred_50"].values
            mae_val = np.mean(np.abs(actual - predicted))
            lower = rr["p_pred_10"].values if "p_pred_10" in rr.columns else None
            upper = rr["p_pred_90"].values if "p_pred_90" in rr.columns else None
            cov_str = ""
            if lower is not None and upper is not None:
                covered = np.sum((actual >= lower) & (actual <= upper))
                cov_str = f"  80%_cov={covered/len(actual)*100:.0f}%"
            print(f"    {regime:7s}: actual={actual.mean():.3f}  "
                  f"pred={predicted.mean():.3f}  MAE={mae_val:.4f}{cov_str}  n={len(rr)}")

    # === 6. Coefficient comparison across quantiles ===
    print("\n" + "=" * 80)
    print("6. COEFFICIENT COMPARISON ACROSS QUANTILES")
    print("=" * 80)
    coeff_summary = pipeline["coeff_summary"]
    if not coeff_summary.empty:
        for asset in ASSETS:
            asset_coeff = coeff_summary[coeff_summary["asset"] == asset]
            if asset_coeff.empty:
                continue
            print(f"\n  {asset}:")
            for _, row in asset_coeff.iterrows():
                feature = row["feature"]
                vals = [f"Q{int(t*100):02d}={row[t]:.4f}" for t in TAUS if t in row.index]
                print(f"    {feature:15s}: {'  '.join(vals)}")

    # === 7. Volatility forecast: Q50 vs fixed-p ===
    print("\n" + "=" * 80)
    print("7. VOLATILITY FORECAST (h=7): Q50 vs Fixed-p")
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

        q50_errors = []
        fixed2_errors = []
        fixed1_errors = []
        adaptive_envelope_errors = []

        for _, row in asset_env.iterrows():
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

            p_q50 = row["p_pred_50"]
            M_q50 = compute_M_single(window, mu, p_q50)
            M_p2 = compute_M_single(window, mu, 2.0)
            M_p1 = compute_M_single(window, mu, 1.0)

            q50_errors.append(abs(M_q50 - realized))
            fixed2_errors.append(abs(M_p2 - realized))
            fixed1_errors.append(abs(M_p1 - realized))

            # Smart: if Q90 > 2.0, use p=2.0
            p_q90 = row.get("p_pred_90", p_q50)
            if p_q90 > 2.0:
                p_smart = 2.0
            elif p_q90 > 1.5:
                p_smart = p_q90
            else:
                p_smart = p_q50
            M_smart = compute_M_single(window, mu, p_smart)
            adaptive_envelope_errors.append(abs(M_smart - realized))

        if q50_errors:
            q50_e = np.array(q50_errors)
            f2_e = np.array(fixed2_errors)
            f1_e = np.array(fixed1_errors)
            smart_e = np.array(adaptive_envelope_errors)
            print(f"\n  {asset} h=7 (n={len(q50_e)}):")
            print(f"    Q50 (median):     MAE={q50_e.mean():.4f}  RMSE={np.sqrt(np.mean(q50_e**2)):.4f}")
            print(f"    Smart (Q90->p):   MAE={smart_e.mean():.4f}  RMSE={np.sqrt(np.mean(smart_e**2)):.4f}")
            print(f"    Fixed p=2.0:      MAE={f2_e.mean():.4f}  RMSE={np.sqrt(np.mean(f2_e**2)):.4f}")
            print(f"    Fixed p=1.0:      MAE={f1_e.mean():.4f}  RMSE={np.sqrt(np.mean(f1_e**2)):.4f}")

    # === 8. Save results ===
    print("\n" + "=" * 80)
    print("8. SAVE RESULTS")
    print("=" * 80)
    envelope.to_parquet(RESULTS_DIR / "quantile_predictions.parquet", index=False)

    metrics_rows = []
    for asset, metrics in per_asset_metrics.items():
        for tau in TAUS:
            if tau in metrics:
                row = {"asset": asset, "tau": tau, **metrics[tau]}
                metrics_rows.append(row)
    pd.DataFrame(metrics_rows).to_csv(RESULTS_DIR / "quantile_metrics.csv", index=False)

    if not coeff_summary.empty:
        coeff_summary.to_csv(RESULTS_DIR / "quantile_coefficients.csv", index=False)

    print("  Saved: quantile_predictions.parquet, quantile_metrics.csv, quantile_coefficients.csv")
    print("\n" + "=" * 80)
    print("VALIDATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    validate()
