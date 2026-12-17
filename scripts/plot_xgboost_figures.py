from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec

RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures"
ASSETS = ["BTC-USD", "ETH-USD", "SOL-USD"]
HORIZONS = [1, 3, 7, 14, 30]
ASSET_COLORS = {"BTC-USD": "#F7931A", "ETH-USD": "#627EEA", "SOL-USD": "#9945FF"}


def load_data():
    master = pd.read_parquet(RESULTS_DIR / "master_pstar_dataset.parquet")
    master = master[master["window_type"] == "expanding"].copy()
    envelope = pd.read_parquet(RESULTS_DIR / "xgboost_predictions.parquet")
    linear_env = pd.read_parquet(RESULTS_DIR / "quantile_predictions.parquet")
    return master, envelope, linear_env


def figure1_fan_charts(master, envelope):
    fig, axes = plt.subplots(3, 1, figsize=(16, 12))
    fig.suptitle("Figure 1: XGBoost Fan Charts — Actual vs Predicted p* (h=7)", fontsize=14, y=0.98)

    for i, asset in enumerate(ASSETS):
        ax = axes[i]
        sub = envelope[(envelope["asset"] == asset) & (envelope["horizon"] == 7)].copy()
        sub["ts"] = pd.to_datetime(sub["timestamp"])
        sub = sub.sort_values("ts").reset_index(drop=True)

        ts = sub["ts"].values
        ax.fill_between(ts, sub["p_pred_10"], sub["p_pred_90"],
                        alpha=0.15, color=ASSET_COLORS[asset], label="80% interval")
        ax.fill_between(ts, sub["p_pred_25"], sub["p_pred_75"],
                        alpha=0.3, color=ASSET_COLORS[asset], label="50% interval")
        ax.plot(ts, sub["p_pred_50"], "--", color=ASSET_COLORS[asset], linewidth=1.5, label="Q50")
        ax.plot(ts, sub["p_star"], color="black", linewidth=0.6, alpha=0.5, label="Actual p*")
        ax.axhline(y=2.0, color="red", linewidth=0.8, linestyle=":", alpha=0.5, label="p=2.0")

        ax.set_ylabel("p*")
        ax.set_title(f"{asset} h=7", fontsize=11, loc="left")
        ax.set_ylim(0, 3.0)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=12))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
        if i == 0:
            ax.legend(loc="upper right", fontsize=8, ncol=3)
        ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "xgboost_fan_charts.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: xgboost_fan_charts.png")


def figure2_calibration(master, envelope):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Figure 2: XGBoost Quantile Calibration", fontsize=13)

    target_taus = np.arange(0.05, 1.0, 0.05)

    for i, asset in enumerate(ASSETS):
        ax = axes[i]
        sub = envelope[envelope["asset"] == asset].dropna(subset=["p_star"])

        actual_cov = []
        for tau in target_taus:
            col = f"p_pred_{int(tau * 100):02d}"
            if col in sub.columns:
                pred = sub[col].values
                actual = sub["p_star"].values
                valid = ~np.isnan(pred)
                actual_cov.append(np.mean(actual[valid] <= pred[valid]))

        ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Perfect")
        ax.plot(target_taus[:len(actual_cov)], actual_cov, "o-",
                color=ASSET_COLORS[asset], linewidth=2, markersize=4, label=asset)
        ax.set_xlabel("Target quantile")
        ax.set_ylabel("Observed coverage")
        ax.set_title(asset, fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "xgboost_calibration.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: xgboost_calibration.png")


def figure3_xgb_vs_linear(master, envelope, linear_env):
    fig, axes = plt.subplots(3, 3, figsize=(16, 14))
    fig.suptitle("Figure 3: XGB Q50 vs Linear Q50 vs Actual p* (Scatter)", fontsize=13)

    for i, asset in enumerate(ASSETS):
        for j, h in enumerate([1, 7, 30]):
            ax = axes[j, i]
            xgb_sub = envelope[(envelope["asset"] == asset) & (envelope["horizon"] == h)]
            lin_sub = linear_env[(linear_env["asset"] == asset) & (linear_env["horizon"] == h)]
            merged = xgb_sub[["timestamp", "p_star", "p_pred_50"]].merge(
                lin_sub[["timestamp", "p_pred_50"]],
                on="timestamp", how="inner", suffixes=("_xgb", "_lin"),
            ).dropna()

            if len(merged) < 10:
                ax.text(0.5, 0.5, "insufficient data", ha="center", va="center", transform=ax.transAxes)
                continue

            actual = merged["p_star"].values
            xgb_pred = merged["p_pred_50_xgb"].values
            lin_pred = merged["p_pred_50_lin"].values

            ax.scatter(actual, lin_pred, alpha=0.2, s=5, color="gray", label="Linear Q50")
            ax.scatter(actual, xgb_pred, alpha=0.2, s=5, color=ASSET_COLORS[asset], label="XGB Q50")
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
    fig.savefig(FIG_DIR / "xgboost_vs_linear_scatter.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: xgboost_vs_linear_scatter.png")


def figure4_feature_importance():
    imp_file = RESULTS_DIR / "xgboost_importance.csv"
    if not imp_file.exists():
        print("  Skipping figure4: xgboost_importance.csv not found")
        return

    importance = pd.read_csv(imp_file)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    fig.suptitle("Figure 4: XGBoost Feature Importance (Q50)", fontsize=13)

    for i, asset in enumerate(ASSETS):
        ax = axes[i]
        ai = importance[importance["asset"] == asset]
        if ai.empty or "0.5" not in ai.columns:
            continue
        top = ai.sort_values("0.5", ascending=True).tail(10)
        ax.barh(top["feature"], top["0.5"], color=ASSET_COLORS[asset], alpha=0.8)
        ax.set_xlabel("Importance")
        ax.set_title(asset, fontsize=11)
        ax.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "xgboost_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: xgboost_feature_importance.png")


def figure5_mae_comparison(master, envelope, linear_env):
    metrics = pd.read_csv(RESULTS_DIR / "xgboost_metrics.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Figure 5: XGB Q50 vs Linear Q50 vs OLS — MAE by Horizon", fontsize=13)

    ols_coeffs = {
        "BTC-USD": {"intercept": 0.5128, "1/h": 0.1208, "log_vol": -0.0107,
                     "kurtosis": 0.0020, "drawdown": -0.7136, "h*log_vol": 0.0022},
        "ETH-USD": {"intercept": 0.1534, "1/h": -0.2600, "log_vol": 0.0046,
                     "kurtosis": 0.0133, "drawdown": -1.0631, "h*log_vol": 0.0032},
        "SOL-USD": {"intercept": 0.1662, "1/h": 0.0661, "log_vol": -0.1591,
                     "kurtosis": -0.0215, "drawdown": -0.0299, "h*log_vol": 0.0003},
    }
    from src.models.pstar_quantile import build_design_matrix

    for i, asset in enumerate(ASSETS):
        ax = axes[i]
        sub = master[master["asset"] == asset].copy()

        ols_maes = []
        lin_maes = []
        xgb_maes = []

        for h in HORIZONS:
            # OLS
            mask = sub["horizon"] == h
            hs = sub[mask].copy()
            X, feat_names, valid = build_design_matrix(hs)
            X_c = np.column_stack([np.ones(valid.sum()), X])
            ols_coefs = np.array([ols_coeffs[asset]["intercept"]] +
                                 [ols_coeffs[asset].get(f, 0) for f in feat_names])
            ols_pred = np.clip(X_c @ ols_coefs, 0.1, 3.0)
            ols_maes.append(np.mean(np.abs(hs["p_star"].values[valid] - ols_pred)))

            # Linear Q50
            lin = linear_env[(linear_env["asset"] == asset) & (linear_env["horizon"] == h)]
            lin_m = lin.dropna(subset=["p_star", "p_pred_50"])
            lin_maes.append(np.mean(np.abs(lin_m["p_star"] - lin_m["p_pred_50"])) if len(lin_m) > 0 else np.nan)

            # XGB Q50
            xgb = envelope[(envelope["asset"] == asset) & (envelope["horizon"] == h)]
            xgb_m = xgb.dropna(subset=["p_star", "p_pred_50"])
            xgb_maes.append(np.mean(np.abs(xgb_m["p_star"] - xgb_m["p_pred_50"])) if len(xgb_m) > 0 else np.nan)

        x = np.arange(len(HORIZONS))
        w = 0.25
        ax.bar(x - w, ols_maes, w, color="gray", alpha=0.7, label="OLS")
        ax.bar(x, lin_maes, w, color=ASSET_COLORS[asset], alpha=0.5, label="Linear Q50")
        ax.bar(x + w, xgb_maes, w, color=ASSET_COLORS[asset], alpha=0.9, label="XGB Q50")

        ax.set_xticks(x)
        ax.set_xticklabels([f"h={h}" for h in HORIZONS])
        ax.set_ylabel("MAE")
        ax.set_title(asset, fontsize=11)
        ax.grid(True, alpha=0.3, axis="y")
        if i == 0:
            ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "xgboost_mae_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: xgboost_mae_comparison.png")


def figure6_coverage_by_horizon(master, envelope):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Figure 6: XGB 80% Interval Coverage by Horizon", fontsize=13)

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
            a = sub["p_star"].values
            lo = sub["p_pred_10"].values
            hi = sub["p_pred_90"].values
            coverages.append(np.mean((a >= lo) & (a <= hi)) * 100)
            widths.append(np.mean(hi - lo))

        ax2 = ax.twinx()
        ax.bar(HORIZONS, coverages, width=1.5, color=ASSET_COLORS[asset], alpha=0.6)
        ax.axhline(y=80, color="red", linewidth=1.5, linestyle="--", alpha=0.7, label="Target 80%")
        ax2.plot(HORIZONS, widths, "s-", color="black", linewidth=2, markersize=6, label="Width")

        ax.set_xlabel("Horizon")
        ax.set_ylabel("Coverage %")
        ax2.set_ylabel("Mean width")
        ax.set_title(asset, fontsize=11)
        ax.set_ylim(0, 100)
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend(loc="upper left", fontsize=8)
            ax2.legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "xgboost_coverage_by_horizon.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: xgboost_coverage_by_horizon.png")


def figure7_dashboard(master, envelope, linear_env):
    fig = plt.figure(figsize=(18, 14))
    gs = GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.35)
    fig.suptitle("Figure 7: XGBoost Quantile Summary Dashboard", fontsize=15, y=0.98)

    # Panel A: Fan chart BTC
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
    ax_a.set_title("A. BTC XGB Fan Chart (h=7)", fontsize=11, loc="left")
    ax_a.set_ylim(0, 3)
    ax_a.axhline(y=2.0, color="red", linewidth=0.8, linestyle=":", alpha=0.5)
    ax_a.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_a.xaxis.set_major_locator(mdates.MonthLocator(interval=12))
    ax_a.grid(True, alpha=0.3)

    # Panel B: Calibration
    ax_b = fig.add_subplot(gs[0, 2])
    target_taus = np.arange(0.05, 1.0, 0.05)
    for asset in ASSETS:
        sub_e = envelope[envelope["asset"] == asset].dropna(subset=["p_star"])
        covs = []
        for tau in target_taus:
            col = f"p_pred_{int(tau * 100):02d}"
            if col in sub_e.columns:
                pred = sub_e[col].values
                actual = sub_e["p_star"].values
                valid = ~np.isnan(pred)
                covs.append(np.mean(actual[valid] <= pred[valid]))
        ax_b.plot(target_taus[:len(covs)], covs, "o-", color=ASSET_COLORS[asset],
                  markersize=3, label=asset)
    ax_b.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax_b.set_title("B. Calibration", fontsize=11, loc="left")
    ax_b.set_xlabel("Target quantile")
    ax_b.set_ylabel("Observed coverage")
    ax_b.legend(fontsize=8)
    ax_b.grid(True, alpha=0.3)

    # Panel C: Feature importance (BTC)
    ax_c = fig.add_subplot(gs[1, 0])
    imp = pd.read_csv(RESULTS_DIR / "xgboost_importance.csv")
    btc_imp = imp[imp["asset"] == "BTC-USD"]
    if not btc_imp.empty and "0.5" in btc_imp.columns:
        top = btc_imp.sort_values("0.5", ascending=True).tail(8)
        ax_c.barh(top["feature"], top["0.5"], color="#F7931A", alpha=0.8)
    ax_c.set_title("C. BTC Feature Importance (Q50)", fontsize=11, loc="left")
    ax_c.grid(True, alpha=0.3, axis="x")

    # Panel D: MAE comparison across methods
    ax_d = fig.add_subplot(gs[1, 1])
    from src.models.pstar_quantile import build_design_matrix
    ols_coeffs = {
        "BTC-USD": {"intercept": 0.5128, "1/h": 0.1208, "log_vol": -0.0107,
                     "kurtosis": 0.0020, "drawdown": -0.7136, "h*log_vol": 0.0022},
        "ETH-USD": {"intercept": 0.1534, "1/h": -0.2600, "log_vol": 0.0046,
                     "kurtosis": 0.0133, "drawdown": -1.0631, "h*log_vol": 0.0032},
        "SOL-USD": {"intercept": 0.1662, "1/h": 0.0661, "log_vol": -0.1591,
                     "kurtosis": -0.0215, "drawdown": -0.0299, "h*log_vol": 0.0003},
    }
    for asset in ASSETS:
        sub = master[(master["asset"] == asset) & (master["horizon"] == 7)].copy()
        X, feat_names, valid = build_design_matrix(sub)
        X_c = np.column_stack([np.ones(valid.sum()), X])
        ols_coefs = np.array([ols_coeffs[asset]["intercept"]] +
                             [ols_coeffs[asset].get(f, 0) for f in feat_names])
        ols_pred = np.clip(X_c @ ols_coefs, 0.1, 3.0)
        ols_mae = np.mean(np.abs(sub["p_star"].values[valid] - ols_pred))

        lin = linear_env[(linear_env["asset"] == asset) & (linear_env["horizon"] == 7)].dropna(subset=["p_pred_50"])
        lin_mae = np.mean(np.abs(lin["p_star"] - lin["p_pred_50"])) if len(lin) > 0 else np.nan

        xgb = envelope[(envelope["asset"] == asset) & (envelope["horizon"] == 7)].dropna(subset=["p_pred_50"])
        xgb_mae = np.mean(np.abs(xgb["p_star"] - xgb["p_pred_50"])) if len(xgb) > 0 else np.nan

        short = asset.replace("-USD", "")
        bars = ax_d.bar([f"{short}\nOLS", f"{short}\nLinQ50", f"{short}\nXGBQ50"],
                 [ols_mae, lin_mae, xgb_mae],
                 color=["gray", ASSET_COLORS[asset], ASSET_COLORS[asset]], alpha=0.7)
    ax_d.set_title("D. MAE Comparison (h=7)", fontsize=11, loc="left")
    ax_d.set_ylabel("MAE")
    ax_d.grid(True, alpha=0.3, axis="y")

    # Panel E: XGB Q50 pred_std vs actual std
    ax_e = fig.add_subplot(gs[1, 2])
    metrics = pd.read_csv(RESULTS_DIR / "xgboost_metrics.csv")
    for asset in ASSETS:
        am = metrics[metrics["asset"] == asset]
        pred_stds = [am[am["tau"] == t]["pred_std"].values[0] if len(am[am["tau"] == t]) > 0 else np.nan
                     for t in [0.10, 0.25, 0.50, 0.75, 0.90]]
        ax_e.plot([0.10, 0.25, 0.50, 0.75, 0.90], pred_stds, "o-",
                  color=ASSET_COLORS[asset], linewidth=2, label=asset)
    ax_e.axhline(y=0.46, color="gray", linewidth=1, linestyle="--", alpha=0.5, label="Actual std (BTC)")
    ax_e.set_title("E. Prediction Std by Quantile", fontsize=11, loc="left")
    ax_e.set_xlabel("Quantile τ")
    ax_e.set_ylabel("Std of predictions")
    ax_e.legend(fontsize=8)
    ax_e.grid(True, alpha=0.3)

    # Panel F: Vol forecast comparison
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
            q50_e.append(abs(compute_M_single(window, mu, row["p_pred_50"]) - realized))
            f2_e.append(abs(compute_M_single(window, mu, 2.0) - realized))
        if q50_e:
            short = asset.replace("-USD", "")
            ax_f.bar([f"{short}\nXGB", f"{short}\np=2"],
                     [np.mean(q50_e), np.mean(f2_e)],
                     color=[ASSET_COLORS[asset], "gray"], alpha=0.7)
    ax_f.set_title("F. Vol Forecast MAE (h=7)", fontsize=11, loc="left")
    ax_f.set_ylabel("MAE")
    ax_f.grid(True, alpha=0.3, axis="y")

    # Panel G: Interval width over time
    ax_g = fig.add_subplot(gs[2, 1:])
    sub = envelope[(envelope["asset"] == "BTC-USD") & (envelope["horizon"] == 7)].copy()
    sub["ts"] = pd.to_datetime(sub["timestamp"])
    sub = sub.sort_values("ts")
    w80 = sub["p_pred_90"] - sub["p_pred_10"]
    w50 = sub["p_pred_75"] - sub["p_pred_25"]
    ax_g.fill_between(sub["ts"], 0, w80, alpha=0.3, color="#F7931A", label="80% width")
    ax_g.fill_between(sub["ts"], 0, w50, alpha=0.5, color="#F7931A", label="50% width")
    ax_g.set_title("G. BTC XGB Interval Width Over Time (h=7)", fontsize=11, loc="left")
    ax_g.set_ylabel("Width")
    ax_g.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_g.xaxis.set_major_locator(mdates.MonthLocator(interval=12))
    ax_g.legend(fontsize=8)
    ax_g.grid(True, alpha=0.3)

    fig.savefig(FIG_DIR / "xgboost_summary_dashboard.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: xgboost_summary_dashboard.png")


def main():
    print("=" * 60)
    print("XGBOOST QUANTILE FIGURES")
    print("=" * 60)

    master, envelope, linear_env = load_data()

    figure1_fan_charts(master, envelope)
    figure2_calibration(master, envelope)
    figure3_xgb_vs_linear(master, envelope, linear_env)
    figure4_feature_importance()
    figure5_mae_comparison(master, envelope, linear_env)
    figure6_coverage_by_horizon(master, envelope)
    figure7_dashboard(master, envelope, linear_env)

    print("\n" + "=" * 60)
    print("ALL XGBOOST FIGURES COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
