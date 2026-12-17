from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Patch
from matplotlib.gridspec import GridSpec

RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures"
ASSETS = ["BTC-USD", "ETH-USD", "SOL-USD"]
HORIZONS = [1, 3, 7, 14, 30]
ASSET_COLORS = {"BTC-USD": "#F7931A", "ETH-USD": "#627EEA", "SOL-USD": "#9945FF"}
OLS_COLORS = {"BTC-USD": "#D4760A", "ETH-USD": "#4A5FC1", "SOL-USD": "#7735CC"}


def load_data():
    master = pd.read_parquet(RESULTS_DIR / "master_pstar_dataset.parquet")
    master = master[master["window_type"] == "expanding"].copy()
    envelope = pd.read_parquet(RESULTS_DIR / "quantile_predictions.parquet")
    return master, envelope


def figure1_fan_charts(master, envelope):
    fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=False)
    fig.suptitle("Figure 1: Quantile Fan Charts — Actual vs Predicted p*", fontsize=14, y=0.98)

    for i, asset in enumerate(ASSETS):
        ax = axes[i]
        sub = envelope[(envelope["asset"] == asset) & (envelope["horizon"] == 7)].copy()
        sub["ts"] = pd.to_datetime(sub["timestamp"])
        sub = sub.sort_values("ts").reset_index(drop=True)

        actual = sub["p_star"].values
        ts = sub["ts"].values

        ax.fill_between(ts, sub["p_pred_10"], sub["p_pred_90"],
                        alpha=0.15, color=ASSET_COLORS[asset], label="80% interval")
        ax.fill_between(ts, sub["p_pred_25"], sub["p_pred_75"],
                        alpha=0.3, color=ASSET_COLORS[asset], label="50% interval")
        ax.plot(ts, sub["p_pred_50"], color=ASSET_COLORS[asset], linewidth=1.5,
                linestyle="--", label="Q50 (predicted)")
        ax.plot(ts, actual, color="black", linewidth=0.6, alpha=0.5, label="Actual p*")

        ax.set_ylabel("p*")
        ax.set_title(f"{asset} h=7", fontsize=11, loc="left")
        ax.set_ylim(0, 3.0)
        ax.axhline(y=2.0, color="red", linewidth=0.8, linestyle=":", alpha=0.5, label="p=2.0")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=12))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
        if i == 0:
            ax.legend(loc="upper right", fontsize=8, ncol=3)
        ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "quantile_fan_charts.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: quantile_fan_charts.png")


def figure2_calibration(master, envelope):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Figure 2: Quantile Calibration — Predicted vs Actual Coverage", fontsize=13)

    target_taus = np.arange(0.05, 1.0, 0.05)

    for i, asset in enumerate(ASSETS):
        ax = axes[i]
        sub = envelope[envelope["asset"] == asset].dropna(subset=["p_star"])

        actual_coverages = []
        pred_quantiles = []
        for tau in target_taus:
            col = f"p_pred_{int(tau * 100):02d}"
            if col in sub.columns:
                pred = sub[col].values
                actual = sub["p_star"].values
                valid = ~np.isnan(pred)
                actual_coverages.append(np.mean(actual[valid] <= pred[valid]))
                pred_quantiles.append(tau)

        ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Perfect")
        ax.plot(pred_quantiles, actual_coverages, "o-", color=ASSET_COLORS[asset],
                linewidth=2, markersize=4, label=f"{asset}")

        # 95% confidence band
        n = len(sub)
        expected = np.array(pred_quantiles)
        se = np.sqrt(expected * (1 - expected) / n)
        ax.fill_between(pred_quantiles,
                        np.array(actual_coverages) - 1.96 * se,
                        np.array(actual_coverages) + 1.96 * se,
                        alpha=0.15, color=ASSET_COLORS[asset])

        ax.set_xlabel("Target quantile")
        ax.set_ylabel("Observed coverage")
        ax.set_title(asset, fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "quantile_calibration.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: quantile_calibration.png")


def figure3_q50_vs_ols(master, envelope):
    ols_coeffs = {
        "BTC-USD": {"intercept": 0.5128, "1/h": 0.1208, "log_vol": -0.0107,
                     "kurtosis": 0.0020, "drawdown": -0.7136, "h*log_vol": 0.0022},
        "ETH-USD": {"intercept": 0.1534, "1/h": -0.2600, "log_vol": 0.0046,
                     "kurtosis": 0.0133, "drawdown": -1.0631, "h*log_vol": 0.0032},
        "SOL-USD": {"intercept": 0.1662, "1/h": 0.0661, "log_vol": -0.1591,
                     "kurtosis": -0.0215, "drawdown": -0.0299, "h*log_vol": 0.0003},
    }

    fig, axes = plt.subplots(3, 3, figsize=(16, 14))
    fig.suptitle("Figure 3: Q50 vs OLS vs Actual p* (Scatter)", fontsize=13)

    # Need to build OLS predictions from raw features
    for i, asset in enumerate(ASSETS):
        for j, h in enumerate([1, 7, 30]):
            ax = axes[j, i]
            mask = (master["asset"] == asset) & (master["horizon"] == h)
            sub = master[mask].dropna(subset=["p_star", "current_drawdown", "garman_klass_vol_21", "kurtosis_21"])

            actual = sub["p_star"].values

            # OLS prediction using correct column names
            log_vol = np.log(sub["garman_klass_vol_21"].values + 1e-10)
            X = np.column_stack([
                np.ones(len(sub)),
                1.0 / sub["horizon"].values,
                log_vol,
                sub["kurtosis_21"].values,
                sub["current_drawdown"].values,
                sub["horizon"].values * log_vol,
            ])
            ols_coefs = np.array([ols_coeffs[asset]["intercept"],
                                  ols_coeffs[asset]["1/h"],
                                  ols_coeffs[asset]["log_vol"],
                                  ols_coeffs[asset]["kurtosis"],
                                  ols_coeffs[asset]["drawdown"],
                                  ols_coeffs[asset]["h*log_vol"]])
            ols_pred = np.clip(X @ ols_coefs, 0.1, 3.0)

            # Q50 prediction
            env_mask = (envelope["asset"] == asset) & (envelope["horizon"] == h)
            env_sub = envelope[env_mask]
            merged = sub.merge(env_sub[["timestamp", "p_pred_50"]], on="timestamp", how="left")
            q50_pred = merged["p_pred_50"].values

            valid = ~np.isnan(q50_pred)
            min_len = min(valid.sum(), len(actual), len(ols_pred))

            ax.scatter(actual[valid][:min_len], ols_pred[valid][:min_len],
                       alpha=0.2, s=5, color=OLS_COLORS[asset], label="OLS")
            ax.scatter(actual[valid][:min_len], q50_pred[valid][:min_len],
                       alpha=0.2, s=5, color=ASSET_COLORS[asset], label="Q50")
            ax.plot([0, 3], [0, 3], "k--", linewidth=0.8, alpha=0.5)
            ax.set_xlabel("Actual p*")
            ax.set_ylabel("Predicted p*")
            ax.set_title(f"{asset} h={h}", fontsize=10)
            ax.set_xlim(0, 3)
            ax.set_ylim(0, 3)
            ax.set_aspect("equal")
            ax.grid(True, alpha=0.3)
            if i == 0 and j == 0:
                ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "quantile_vs_ols_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: quantile_vs_ols_scatter.png")


def figure4_coefficient_comparison():
    coeff_file = RESULTS_DIR / "quantile_coefficients.csv"
    if not coeff_file.exists():
        print("  Skipping figure4: quantile_coefficients.csv not found")
        return

    coeffs = pd.read_csv(coeff_file)
    features = ["intercept", "1/h", "log_vol", "kurtosis", "drawdown", "h*log_vol"]
    taus = [0.10, 0.25, 0.50, 0.75, 0.90]

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Figure 4: Quantile Coefficients Across Quantiles (τ)", fontsize=13)

    for idx, feature in enumerate(features):
        ax = axes[idx // 3, idx % 3]
        for asset in ASSETS:
            asset_c = coeffs[coeffs["asset"] == asset]
            if asset_c.empty:
                continue
            vals = [asset_c.iloc[0].get(str(t), asset_c.iloc[0].get(t, np.nan)) for t in taus]
            ax.plot(taus, vals, "o-", color=ASSET_COLORS[asset], linewidth=2,
                    markersize=5, label=asset)

        ax.axhline(y=0, color="gray", linewidth=0.8, linestyle="--", alpha=0.5)
        ax.set_xlabel("Quantile τ")
        ax.set_ylabel("Coefficient value")
        ax.set_title(feature, fontsize=11)
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "quantile_coefficients.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: quantile_coefficients.png")


def figure5_mae_comparison():
    metrics_file = RESULTS_DIR / "quantile_metrics.csv"
    if not metrics_file.exists():
        print("  Skipping figure5: quantile_metrics.csv not found")
        return

    metrics = pd.read_csv(metrics_file)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Figure 5: Quantile MAE vs Pinball Loss by Asset", fontsize=13)

    taus = [0.10, 0.25, 0.50, 0.75, 0.90]

    for ax, metric_name, title in [(axes[0], "mae", "MAE (Absolute Error)"),
                                    (axes[1], "pinball_loss", "Pinball Loss")]:
        for asset in ASSETS:
            asset_m = metrics[metrics["asset"] == asset]
            vals = []
            for t in taus:
                row = asset_m[asset_m["tau"] == t]
                vals.append(row[metric_name].values[0] if len(row) > 0 else np.nan)
            ax.plot(taus, vals, "o-", color=ASSET_COLORS[asset], linewidth=2,
                    markersize=6, label=asset)

        ax.set_xlabel("Quantile τ")
        ax.set_ylabel(metric_name.replace("_", " ").title())
        ax.set_title(title, fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    fig.savefig(FIG_DIR / "quantile_mae_pinball.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: quantile_mae_pinball.png")


def figure6_coverage_by_horizon():
    master, envelope = load_data()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Figure 6: 80% Interval Coverage by Horizon", fontsize=13)

    for i, asset in enumerate(ASSETS):
        ax = axes[i]
        coverages = []
        widths = []
        for h in HORIZONS:
            mask = (envelope["asset"] == asset) & (envelope["horizon"] == h)
            sub = envelope[mask].dropna(subset=["p_star", "p_pred_10", "p_pred_90"])
            if len(sub) < 10:
                coverages.append(np.nan)
                widths.append(np.nan)
                continue
            actual = sub["p_star"].values
            lower = sub["p_pred_10"].values
            upper = sub["p_pred_90"].values
            coverages.append(np.mean((actual >= lower) & (actual <= upper)) * 100)
            widths.append(np.mean(upper - lower))

        ax2 = ax.twinx()
        bars = ax.bar(HORIZONS, coverages, width=1.5, color=ASSET_COLORS[asset],
                      alpha=0.6, label="Coverage %")
        ax.axhline(y=80, color="red", linewidth=1.5, linestyle="--", alpha=0.7, label="Target 80%")
        ax2.plot(HORIZONS, widths, "s-", color="black", linewidth=2, markersize=6,
                 label="Mean width")

        ax.set_xlabel("Horizon")
        ax.set_ylabel("Coverage %")
        ax2.set_ylabel("Mean interval width")
        ax.set_title(asset, fontsize=11)
        ax.set_ylim(50, 100)
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(loc="upper left", fontsize=8)
            ax2.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "quantile_coverage_by_horizon.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: quantile_coverage_by_horizon.png")


def figure7_volatility_forecast_comparison(master, envelope):
    from src.features.power_measures import compute_M_single

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Figure 7: Volatility Forecast MAE — Q50 vs Fixed-p (h=7)", fontsize=13)

    for i, asset in enumerate(ASSETS):
        ax = axes[i]
        sub_raw = pd.read_parquet(f"data/processed/{asset.replace('-', '_')}.parquet")
        returns = sub_raw["log_return"].values

        asset_env = envelope[(envelope["asset"] == asset) & (envelope["horizon"] == 7)].copy()

        q50_errors, fixed2_errors, fixed1_errors = [], [], []
        for _, row in asset_env.iterrows():
            ts = row["timestamp"]
            t_idx = np.where(sub_raw.index.values == ts)[0]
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

        if q50_errors:
            q50_e = np.array(q50_errors)
            f2_e = np.array(fixed2_errors)
            f1_e = np.array(fixed1_errors)

            methods = ["Q50", "Fixed p=2", "Fixed p=1"]
            maes = [q50_e.mean(), f20_e.mean() if False else f2_e.mean(), f1_e.mean()]
            rmses = [np.sqrt(np.mean(q50_e**2)), np.sqrt(np.mean(f2_e**2)),
                     np.sqrt(np.mean(f1_e**2))]

            x = np.arange(len(methods))
            w = 0.35
            bars1 = ax.bar(x - w/2, maes, w, color=[ASSET_COLORS[asset], "gray", "lightgray"],
                           label="MAE", alpha=0.8)
            bars2 = ax.bar(x + w/2, rmses, w, color=[ASSET_COLORS[asset], "gray", "lightgray"],
                           alpha=0.5, edgecolor="black", linewidth=0.5, label="RMSE")

            for bar, val in zip(bars1, maes):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                        f"{val:.4f}", ha="center", va="bottom", fontsize=8)
            for bar, val in zip(bars2, rmses):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                        f"{val:.4f}", ha="center", va="bottom", fontsize=8)

            ax.set_xticks(x)
            ax.set_xticklabels(methods)
            ax.set_ylabel("Error")
            ax.set_title(asset, fontsize=11)
            ax.grid(True, alpha=0.3)
            if i == 0:
                ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "quantile_vol_forecast_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: quantile_vol_forecast_comparison.png")


def figure8_interval_width_distribution(master, envelope):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Figure 8: Prediction Interval Width Distribution by Horizon", fontsize=13)

    for i, asset in enumerate(ASSETS):
        ax = axes[i]
        for h in HORIZONS:
            mask = (envelope["asset"] == asset) & (envelope["horizon"] == h)
            sub = envelope[mask].dropna(subset=["p_pred_10", "p_pred_90"])
            if len(sub) < 10:
                continue
            width = (sub["p_pred_90"] - sub["p_pred_10"]).values
            ax.hist(width, bins=40, alpha=0.4, label=f"h={h}", density=True)

        ax.set_xlabel("Interval width (Q90 - Q10)")
        ax.set_ylabel("Density")
        ax.set_title(asset, fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "quantile_interval_widths.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: quantile_interval_widths.png")


def figure9_summary_dashboard(master, envelope):
    fig = plt.figure(figsize=(18, 14))
    gs = GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.35)
    fig.suptitle("Figure 9: Quantile Regression Summary Dashboard", fontsize=15, y=0.98)

    # Panel A: Q50 fan chart BTC
    ax_a = fig.add_subplot(gs[0, :2])
    sub = envelope[(envelope["asset"] == "BTC-USD") & (envelope["horizon"] == 7)].copy()
    sub["ts"] = pd.to_datetime(sub["timestamp"])
    sub = sub.sort_values("ts")
    ax_a.fill_between(sub["ts"], sub["p_pred_10"], sub["p_pred_90"],
                      alpha=0.15, color="#F7931A")
    ax_a.fill_between(sub["ts"], sub["p_pred_25"], sub["p_pred_75"],
                      alpha=0.3, color="#F7931A")
    ax_a.plot(sub["ts"], sub["p_pred_50"], "--", color="#F7931A", linewidth=1.5)
    ax_a.plot(sub["ts"], sub["p_star"], color="black", linewidth=0.6, alpha=0.5)
    ax_a.set_title("A. BTC-USD h=7 Fan Chart", fontsize=11, loc="left")
    ax_a.set_ylim(0, 3)
    ax_a.axhline(y=2.0, color="red", linewidth=0.8, linestyle=":", alpha=0.5)
    ax_a.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_a.xaxis.set_major_locator(mdates.MonthLocator(interval=12))
    ax_a.grid(True, alpha=0.3)

    # Panel B: Coverage vs target
    ax_b = fig.add_subplot(gs[0, 2])
    target_taus = np.arange(0.05, 1.0, 0.05)
    for asset in ASSETS:
        sub = envelope[envelope["asset"] == asset].dropna(subset=["p_star"])
        actual_cov = []
        for tau in target_taus:
            col = f"p_pred_{int(tau * 100):02d}"
            if col in sub.columns:
                pred = sub[col].values
                actual = sub["p_star"].values
                valid = ~np.isnan(pred)
                actual_cov.append(np.mean(actual[valid] <= pred[valid]))
        ax_b.plot(target_taus[:len(actual_cov)], actual_cov, "o-",
                  color=ASSET_COLORS[asset], markersize=3, label=asset)
    ax_b.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax_b.set_title("B. Calibration (All Assets)", fontsize=11, loc="left")
    ax_b.set_xlabel("Target quantile")
    ax_b.set_ylabel("Observed coverage")
    ax_b.legend(fontsize=8)
    ax_b.grid(True, alpha=0.3)

    # Panel C: MAE by quantile
    ax_c = fig.add_subplot(gs[1, 0])
    metrics = pd.read_csv(RESULTS_DIR / "quantile_metrics.csv")
    for asset in ASSETS:
        am = metrics[metrics["asset"] == asset]
        taus_m = am["tau"].values
        mae_vals = am["mae"].values
        ax_c.plot(taus_m, mae_vals, "o-", color=ASSET_COLORS[asset], linewidth=2, label=asset)
    ax_c.set_title("C. MAE by Quantile", fontsize=11, loc="left")
    ax_c.set_xlabel("Quantile τ")
    ax_c.set_ylabel("MAE")
    ax_c.legend(fontsize=8)
    ax_c.grid(True, alpha=0.3)

    # Panel D: Drawdown coefficient across quantiles
    ax_d = fig.add_subplot(gs[1, 1])
    coeffs = pd.read_csv(RESULTS_DIR / "quantile_coefficients.csv")
    for asset in ASSETS:
        ac = coeffs[coeffs["asset"] == asset]
        if not ac.empty:
            taus_c = [0.10, 0.25, 0.50, 0.75, 0.90]
            vals = [ac.iloc[0].get(str(t), ac.iloc[0].get(t, np.nan)) for t in taus_c]
            ax_d.plot(taus_c, vals, "o-", color=ASSET_COLORS[asset], linewidth=2, label=asset)
    ax_d.axhline(y=0, color="gray", linewidth=0.8, linestyle="--")
    ax_d.set_title("D. Drawdown Coefficient", fontsize=11, loc="left")
    ax_d.set_xlabel("Quantile τ")
    ax_d.set_ylabel("Coefficient value")
    ax_d.legend(fontsize=8)
    ax_d.grid(True, alpha=0.3)

    # Panel E: Coverage by horizon
    ax_e = fig.add_subplot(gs[1, 2])
    for asset in ASSETS:
        coverages = []
        for h in HORIZONS:
            mask = (envelope["asset"] == asset) & (envelope["horizon"] == h)
            sub = envelope[mask].dropna(subset=["p_star", "p_pred_10", "p_pred_90"])
            if len(sub) < 10:
                coverages.append(np.nan)
                continue
            actual = sub["p_star"].values
            lower = sub["p_pred_10"].values
            upper = sub["p_pred_90"].values
            coverages.append(np.mean((actual >= lower) & (actual <= upper)) * 100)
        ax_e.plot(HORIZONS, coverages, "o-", color=ASSET_COLORS[asset], linewidth=2, label=asset)
    ax_e.axhline(y=80, color="red", linewidth=1.5, linestyle="--")
    ax_e.set_title("E. 80% Coverage by Horizon", fontsize=11, loc="left")
    ax_e.set_xlabel("Horizon")
    ax_e.set_ylabel("Coverage %")
    ax_e.legend(fontsize=8)
    ax_e.grid(True, alpha=0.3)

    # Panel F: Volatility forecast comparison
    ax_f = fig.add_subplot(gs[2, 0])
    from src.features.power_measures import compute_M_single
    for asset in ASSETS:
        sub_raw = pd.read_parquet(f"data/processed/{asset.replace('-', '_')}.parquet")
        returns = sub_raw["log_return"].values
        asset_env = envelope[(envelope["asset"] == asset) & (envelope["horizon"] == 7)]
        q50_e, f2_e = [], []
        for _, row in asset_env.iterrows():
            t_idx = np.where(sub_raw.index.values == row["timestamp"])[0]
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
            q50_e.append(abs(M_q50 - realized))
            f2_e.append(abs(M_p2 - realized))
        if q50_e:
            ax_f.bar([asset.replace("-USD", "")], [np.mean(q50_e)],
                     color=ASSET_COLORS[asset], alpha=0.7, label="Q50")
            ax_f.bar([asset.replace("-USD", "")], [np.mean(f2_e)],
                     color="gray", alpha=0.5, edgecolor="black", linewidth=0.5, label="p=2")
    ax_f.set_title("F. Vol Forecast MAE (h=7)", fontsize=11, loc="left")
    ax_f.set_ylabel("MAE")
    ax_f.grid(True, alpha=0.3)

    # Panel G: Interval width over time (BTC)
    ax_g = fig.add_subplot(gs[2, 1:])
    sub = envelope[(envelope["asset"] == "BTC-USD") & (envelope["horizon"] == 7)].copy()
    sub["ts"] = pd.to_datetime(sub["timestamp"])
    sub = sub.sort_values("ts")
    width_80 = sub["p_pred_90"] - sub["p_pred_10"]
    width_50 = sub["p_pred_75"] - sub["p_pred_25"]
    ax_g.fill_between(sub["ts"], 0, width_80, alpha=0.3, color="#F7931A", label="80% width")
    ax_g.fill_between(sub["ts"], 0, width_50, alpha=0.5, color="#F7931A", label="50% width")
    ax_g.set_title("G. BTC-USD Interval Width Over Time (h=7)", fontsize=11, loc="left")
    ax_g.set_xlabel("Date")
    ax_g.set_ylabel("Width (Q90 - Q10)")
    ax_g.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_g.xaxis.set_major_locator(mdates.MonthLocator(interval=12))
    ax_g.legend(fontsize=8)
    ax_g.grid(True, alpha=0.3)

    fig.savefig(FIG_DIR / "quantile_summary_dashboard.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: quantile_summary_dashboard.png")


def main():
    print("=" * 60)
    print("QUANTILE REGRESSION FIGURES")
    print("=" * 60)

    master, envelope = load_data()

    figure1_fan_charts(master, envelope)
    figure2_calibration(master, envelope)
    figure3_q50_vs_ols(master, envelope)
    figure4_coefficient_comparison()
    figure5_mae_comparison()
    figure6_coverage_by_horizon()
    figure7_volatility_forecast_comparison(master, envelope)
    figure8_interval_width_distribution(master, envelope)
    figure9_summary_dashboard(master, envelope)

    print("\n" + "=" * 60)
    print("ALL QUANTILE FIGURES COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
