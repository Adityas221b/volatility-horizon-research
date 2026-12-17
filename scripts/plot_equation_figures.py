from __future__ import annotations

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RESULTS_DIR = Path("results")
FIGURES_DIR = RESULTS_DIR / "figures"
ASSETS = ["BTC-USD", "ETH-USD", "SOL-USD"]
HORIZONS = [1, 3, 7, 14, 30]
COLORS = {"BTC-USD": "#F7931A", "ETH-USD": "#627EEA", "SOL-USD": "#00FFA3"}


def ensure_dirs():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def plot_equation_fit(master: pd.DataFrame, eq_combined: pd.DataFrame):
    fig, axes = plt.subplots(3, 5, figsize=(25, 12), sharex=False, sharey=False)
    fig.suptitle("Parametric Equation: Predicted p* vs Actual p*", fontsize=16, fontweight="bold", y=1.02)

    for row, asset in enumerate(ASSETS):
        for col, h in enumerate(HORIZONS):
            ax = axes[row, col]
            mask = (master["asset"] == asset) & (master["horizon"] == h)
            actual = master.loc[mask, "p_star"].values
            predicted = eq_combined.loc[mask, "p_star_predicted"].values

            valid = ~np.isnan(predicted)
            if valid.sum() == 0:
                ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
                continue

            ax.scatter(actual[valid], predicted[valid], alpha=0.3, s=8, c=COLORS.get(asset, "blue"))

            lim_min = min(actual[valid].min(), predicted[valid].min()) - 0.1
            lim_max = max(actual[valid].max(), predicted[valid].max()) + 0.1
            ax.plot([lim_min, lim_max], [lim_min, lim_max], "k--", alpha=0.5, linewidth=1)

            r2 = 1 - np.sum((actual[valid] - predicted[valid]) ** 2) / np.sum((actual[valid] - actual[valid].mean()) ** 2)
            mae = np.mean(np.abs(actual[valid] - predicted[valid]))
            ax.set_title(f"h={h}  R²={r2:.3f}  MAE={mae:.3f}", fontsize=9)

            if col == 0:
                ax.set_ylabel(f"{asset}\np*", fontsize=10)
            if row == 2:
                ax.set_xlabel("Actual p*", fontsize=9)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "equation_fit_all.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved equation_fit_all.png")


def plot_equation_residuals(master: pd.DataFrame, eq_combined: pd.DataFrame):
    fig, axes = plt.subplots(3, 4, figsize=(20, 12))
    fig.suptitle("Equation Residuals vs Market State (h=7)", fontsize=16, fontweight="bold")

    residual_vars = [
        ("garman_klass_vol_21", "Volatility (GK-21)", "log"),
        ("kurtosis_21", "Kurtosis (21)", "linear"),
        ("current_drawdown", "Drawdown", "linear"),
        ("rolling_std_60", "Volatility (60d)", "log"),
    ]

    for row, asset in enumerate(ASSETS):
        mask = (master["asset"] == asset) & (master["horizon"] == 7)
        actual = master.loc[mask, "p_star"].values
        predicted = eq_combined.loc[mask, "p_star_predicted"].values
        residual = actual - predicted

        for col, (var_col, var_name, scale) in enumerate(residual_vars):
            ax = axes[row, col]
            if var_col in master.columns:
                x = master.loc[mask, var_col].values
                valid = ~np.isnan(x) & ~np.isnan(residual)
                if valid.sum() > 0:
                    ax.scatter(x[valid], residual[valid], alpha=0.3, s=8, c=COLORS.get(asset, "blue"))
                    ax.axhline(0, color="k", linestyle="--", alpha=0.5)
                    if scale == "log":
                        ax.set_xscale("symlog", linthresh=0.01)

            if row == 0:
                ax.set_title(var_name, fontsize=11)
            if col == 0:
                ax.set_ylabel(f"{asset}\nResidual", fontsize=9)
            if row == 2:
                ax.set_xlabel(var_name, fontsize=9)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "equation_residuals.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved equation_residuals.png")


def plot_horizon_decay(master: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Horizon Decay: p* = a * h^b", fontsize=14, fontweight="bold", y=1.02)

    for idx, asset in enumerate(ASSETS):
        ax = axes[idx]
        sub = master[master["asset"] == asset]
        means = sub.groupby("horizon")["p_star"].agg(["mean", "std"]).reset_index()

        hs = means["horizon"].values.astype(float)
        ps = means["mean"].values
        errs = means["std"].values

        ax.errorbar(hs, ps, yerr=errs, fmt="o-", color=COLORS.get(asset, "blue"),
                     capsize=5, markersize=8, linewidth=2, label="Mean p*")

        valid = (ps > 0) & (hs > 0)
        log_h = np.log(hs[valid])
        log_p = np.log(ps[valid])
        b, a = np.polyfit(log_h, log_p, 1)
        h_fit = np.linspace(hs.min(), hs.max(), 100)
        p_fit = np.exp(a) * h_fit ** b

        ax.plot(h_fit, p_fit, "r--", alpha=0.7, linewidth=2,
                label=f"Fit: {np.exp(a):.3f}·h^({b:.3f})")

        r2 = 1 - np.sum((log_p - (a + b * log_h)) ** 2) / np.sum((log_p - log_p.mean()) ** 2)
        ax.set_xlabel("Forecast Horizon (days)")
        ax.set_ylabel("Mean p*")
        ax.set_title(f"{asset} (R²={r2:.4f})")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "horizon_decay_fit.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved horizon_decay_fit.png")


def plot_coefficient_stability(coefs_df: pd.DataFrame):
    if coefs_df.empty:
        return

    if "timestamp" not in coefs_df.columns:
        features = [c for c in coefs_df.columns if c not in ("asset", "feature", "mean", "std")]
        if not features:
            fig, ax = plt.subplots(figsize=(12, 6))
            assets = coefs_df["asset"].unique() if "asset" in coefs_df.columns else ["all"]
            feature_col = "feature" if "feature" in coefs_df.columns else None
            if feature_col:
                pivot = coefs_df.pivot_table(index="feature", columns="asset", values="mean")
                pivot.plot(kind="barh", ax=ax, width=0.8)
                ax.set_title("Coefficient Means by Asset")
                ax.set_xlabel("Coefficient Value")
                ax.grid(True, alpha=0.3, axis="x")
                plt.tight_layout()
                plt.savefig(FIGURES_DIR / "coefficient_stability.png", dpi=150, bbox_inches="tight")
                plt.close()
                print("  Saved coefficient_stability.png")
        return

    features = [c for c in coefs_df.columns if c != "timestamp"]
    n_feats = len(features)
    if n_feats == 0:
        return

    fig, axes = plt.subplots(n_feats, 1, figsize=(14, 3 * n_feats), sharex=True)
    fig.suptitle("Coefficient Stability Over Time (Rolling OLS)", fontsize=14, fontweight="bold")

    if n_feats == 1:
        axes = [axes]

    for i, feat in enumerate(features):
        ax = axes[i]
        ax.plot(coefs_df["timestamp"], coefs_df[feat], linewidth=1.5, color="steelblue")
        ax.axhline(0, color="k", linestyle="--", alpha=0.5)
        ax.set_ylabel(feat, fontsize=10)
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Date")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "coefficient_stability.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved coefficient_stability.png")


def plot_forecast_comparison(metrics_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle("Volatility Forecast MAE: Equation vs Baselines", fontsize=14, fontweight="bold", y=1.02)

    for idx, asset in enumerate(ASSETS):
        ax = axes[idx]
        asset_df = metrics_df[metrics_df["asset"] == asset]
        if asset_df.empty:
            continue

        pivot = asset_df.groupby(["method", "horizon"])["mae"].mean().unstack(0)

        key_methods = [c for c in pivot.columns if "equation" in c or "hybrid" in c]
        baseline_methods = [c for c in pivot.columns if c not in key_methods]
        baseline_methods = baseline_methods[:5]

        selected = key_methods + baseline_methods
        pivot[selected].plot(kind="bar", ax=ax, colormap="tab10", alpha=0.85, width=0.8)

        ax.set_title(asset, fontsize=12, fontweight="bold")
        ax.set_xlabel("Horizon")
        ax.set_ylabel("MAE")
        ax.legend(fontsize=7, loc="upper right")
        ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "forecast_mae_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved forecast_mae_comparison.png")


def plot_vol_forecast_scatter(all_forecasts: dict[str, pd.DataFrame]):
    fig, axes = plt.subplots(3, 5, figsize=(25, 12))
    fig.suptitle("Volatility Forecast vs Realized (Equation Model)", fontsize=16, fontweight="bold", y=1.02)

    eq_methods = [m for m in all_forecasts if "equation" in m]
    if not eq_methods:
        eq_methods = [m for m in all_forecasts if "hybrid" in m]

    for row, asset in enumerate(ASSETS):
        eq_key = [m for m in eq_methods if m.startswith(asset)]
        if not eq_key:
            continue
        df = all_forecasts[eq_key[0]]

        for col, h in enumerate(HORIZONS):
            ax = axes[row, col]
            subset = df[df["horizon"] == h].dropna(subset=["forecast", "realized"])
            if len(subset) < 10:
                ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
                continue

            ax.scatter(subset["realized"], subset["forecast"], alpha=0.3, s=8, c=COLORS.get(asset, "blue"))
            lim = max(subset["realized"].max(), subset["forecast"].max()) * 1.1
            ax.plot([0, lim], [0, lim], "k--", alpha=0.5)
            corr = np.corrcoef(subset["realized"], subset["forecast"])[0, 1]
            mae = np.mean(np.abs(subset["forecast"] - subset["realized"]))
            ax.set_title(f"h={h}  corr={corr:.3f}  MAE={mae:.4f}", fontsize=9)

            if col == 0:
                ax.set_ylabel(f"{asset}\nForecast", fontsize=10)
            if row == 2:
                ax.set_xlabel("Realized", fontsize=9)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "vol_forecast_vs_realized.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved vol_forecast_vs_realized.png")


def plot_envelope(all_forecasts: dict[str, pd.DataFrame]):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Forecast Envelope: Adaptive p* vs Fixed-p Range", fontsize=14, fontweight="bold", y=1.02)

    for idx, asset in enumerate(ASSETS):
        ax = axes[idx]
        env_key = f"{asset}_envelope"
        if env_key not in all_forecasts:
            continue
        df = all_forecasts[env_key]
        subset = df[df["horizon"] == 7].copy()
        if subset.empty:
            continue
        subset = subset.sort_values("timestamp")

        x = range(len(subset))
        ax.fill_between(x, subset["envelope_min"], subset["envelope_max"],
                         alpha=0.3, color="steelblue", label="Fixed-p range")
        ax.plot(x, subset["forecast"], color="red", linewidth=1.5, label="Adaptive p*", alpha=0.8)
        ax.plot(x, subset["realized"], color="black", linewidth=1, alpha=0.5, label="Realized")
        ax.set_xlabel("Time step")
        ax.set_ylabel("Volatility")
        ax.set_title(f"{asset} (h=7)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "forecast_envelope.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved forecast_envelope.png")


def plot_pstar_predicted_over_time(master: pd.DataFrame, eq_combined: pd.DataFrame):
    fig, axes = plt.subplots(3, 1, figsize=(16, 12), sharex=True)
    fig.suptitle("p* Over Time: Actual vs Equation-Predicted vs Hybrid-Predicted", fontsize=14, fontweight="bold")

    for row, asset in enumerate(ASSETS):
        ax = axes[row]
        mask = (master["asset"] == asset) & (master["horizon"] == 7)

        if mask.sum() == 0:
            continue

        ts = master.loc[mask, "timestamp"].values
        actual = master.loc[mask, "p_star"].values
        predicted = eq_combined.loc[mask, "p_star_predicted"].values

        ax.plot(ts, actual, linewidth=1.5, color="black", alpha=0.8, label="Actual p*")
        ax.plot(ts, predicted, linewidth=1, color="red", alpha=0.6, label="Equation p*", linestyle="--")
        ax.axhline(0.5, color="green", linestyle=":", alpha=0.3, label="p=0.5")
        ax.axhline(1.0, color="blue", linestyle=":", alpha=0.3, label="p=1.0")
        ax.axhline(2.0, color="orange", linestyle=":", alpha=0.3, label="p=2.0")
        ax.set_ylabel("p*")
        ax.set_title(f"{asset} (h=7)")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Date")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "pstar_predicted_vs_actual.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved pstar_predicted_vs_actual.png")


def plot_heatmap_equation(master: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle("Mean p* — Horizon x Volatility Regime (Equation Fitted)", fontsize=14, fontweight="bold", y=1.02)

    for idx, asset in enumerate(ASSETS):
        ax = axes[idx]
        sub = master[master["asset"] == asset].copy()
        v25 = sub["garman_klass_vol_21"].quantile(0.25)
        v75 = sub["garman_klass_vol_21"].quantile(0.75)
        sub["vol_regime"] = np.where(sub["garman_klass_vol_21"] > v75, "HIGH",
                            np.where(sub["garman_klass_vol_21"] < v25, "LOW", "NORMAL"))

        pivot = sub.groupby(["horizon", "vol_regime"])["p_star"].mean().unstack()
        regime_order = ["LOW", "NORMAL", "HIGH"]
        pivot = pivot[[r for r in regime_order if r in pivot.columns]]

        im = ax.imshow(pivot.values, cmap="RdYlGn_r", aspect="auto", vmin=0.3, vmax=1.2)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns, fontsize=10)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index, fontsize=10)
        ax.set_title(asset, fontsize=12, fontweight="bold")
        ax.set_xlabel("Volatility Regime")
        ax.set_ylabel("Horizon" if idx == 0 else "")

        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.values[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=9,
                            color="white" if val > 0.85 else "black")

    fig.colorbar(im, ax=axes, shrink=0.6, label="Mean p*")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "equation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Saved equation_heatmap.png")


def main():
    ensure_dirs()

    print("=" * 70)
    print("Generating Equation Analysis Figures")
    print("=" * 70)

    master_path = RESULTS_DIR / "master_pstar_dataset.parquet"
    eq_pred_path = RESULTS_DIR / "equation_predictions.parquet"
    metrics_path = RESULTS_DIR / "equation_forecast_results.csv"
    hybrid_path = RESULTS_DIR / "hybrid_coefficients_summary.csv"

    if not master_path.exists():
        print("ERROR: master_pstar_dataset.parquet not found")
        sys.exit(1)
    master = pd.read_parquet(master_path)

    eq_combined = pd.read_parquet(eq_pred_path) if eq_pred_path.exists() else master.copy()
    metrics_df = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()

    all_forecasts = {}
    for f in RESULTS_DIR.glob("forecast_*.csv"):
        name = f.stem.replace("forecast_", "")
        all_forecasts[name] = pd.read_csv(f)

    print("  Generating plots...")
    plot_equation_fit(master, eq_combined)
    plot_equation_residuals(master, eq_combined)
    plot_horizon_decay(master)
    plot_pstar_predicted_over_time(master, eq_combined)
    plot_heatmap_equation(master)

    if not metrics_df.empty:
        plot_forecast_comparison(metrics_df)

    if all_forecasts:
        plot_vol_forecast_scatter(all_forecasts)
        plot_envelope(all_forecasts)

    coefs_path = RESULTS_DIR / "hybrid_coefficients_summary.csv"
    if coefs_path.exists():
        coefs_df = pd.read_csv(coefs_path)
        plot_coefficient_stability(coefs_df)

    print("\n  All figures saved to", FIGURES_DIR)


if __name__ == "__main__":
    main()
