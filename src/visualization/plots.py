from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path
from typing import Optional

sns.set_theme(style="whitegrid", font_scale=1.1)


def save_fig(fig: plt.Figure, name: str, figures_dir: str = "results/figures"):
    import time
    path = Path(figures_dir)
    path.mkdir(parents=True, exist_ok=True)
    target = path / f"{name}.png"
    last_err = None
    for attempt in range(5):
        try:
            fig.savefig(str(target), dpi=150, bbox_inches="tight")
            last_err = None
            break
        except OSError as e:
            last_err = e
            time.sleep(0.5 * (attempt + 1))
    plt.close(fig)
    if last_err is not None:
        raise last_err


def plot_loss_vs_p(loss_data: pd.DataFrame, asset: str, horizon: int,
                    figures_dir: str = "results/figures"):
    subset = loss_data[(loss_data["asset"] == asset) & (loss_data["horizon"] == horizon)]
    if subset.empty:
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    for loss_type in subset["loss_type"].unique():
        data = subset[subset["loss_type"] == loss_type]
        ax.plot(data["p_value"], data["loss"], marker="o", markersize=3, label=loss_type)

    ax.set_xlabel("Power p")
    ax.set_ylabel("Forecasting Loss")
    ax.set_title(f"Loss vs Power p — {asset} (horizon={horizon})")
    ax.legend()
    ax.grid(True, alpha=0.3)

    save_fig(fig, f"loss_vs_p_{asset.replace('-','_')}_h{horizon}", figures_dir)


def plot_pstar_over_time(df: pd.DataFrame, asset: str, horizon: int,
                          figures_dir: str = "results/figures"):
    subset = df[(df["asset"] == asset) & (df["horizon"] == horizon)]
    if subset.empty:
        return

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(pd.to_datetime(subset["timestamp"]), subset["p_star"], linewidth=0.8, alpha=0.8)
    ax.axhline(y=0.5, color="r", linestyle="--", alpha=0.5, label="p=0.5")
    ax.axhline(y=1.0, color="g", linestyle="--", alpha=0.5, label="p=1.0")
    ax.axhline(y=2.0, color="b", linestyle="--", alpha=0.5, label="p=2.0")
    ax.set_xlabel("Date")
    ax.set_ylabel("Optimal Power p*")
    ax.set_title(f"p* Over Time — {asset} (horizon={horizon})")
    ax.legend()
    ax.grid(True, alpha=0.3)

    save_fig(fig, f"pstar_over_time_{asset.replace('-','_')}_h{horizon}", figures_dir)


def plot_volatility_vs_pstar(df: pd.DataFrame, asset: str, horizon: int,
                               vol_col: str = "rolling_std_21",
                               figures_dir: str = "results/figures"):
    subset = df[(df["asset"] == asset) & (df["horizon"] == horizon)].dropna(subset=[vol_col, "p_star"])
    if subset.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    sc = ax.scatter(subset[vol_col], subset["p_star"], c=range(len(subset)),
                     cmap="viridis", alpha=0.5, s=10)
    plt.colorbar(sc, label="Time")
    ax.set_xlabel(f"Volatility ({vol_col})")
    ax.set_ylabel("Optimal Power p*")
    ax.set_title(f"Volatility vs p* — {asset} (horizon={horizon})")
    ax.grid(True, alpha=0.3)

    save_fig(fig, f"vol_vs_pstar_{asset.replace('-','_')}_h{horizon}", figures_dir)


def plot_kurtosis_vs_pstar(df: pd.DataFrame, asset: str, horizon: int,
                             kurt_col: str = "kurtosis_21",
                             figures_dir: str = "results/figures"):
    subset = df[(df["asset"] == asset) & (df["horizon"] == horizon)].dropna(subset=[kurt_col, "p_star"])
    if subset.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    sc = ax.scatter(subset[kurt_col], subset["p_star"], c=range(len(subset)),
                     cmap="viridis", alpha=0.5, s=10)
    plt.colorbar(sc, label="Time")
    ax.set_xlabel(f"Kurtosis ({kurt_col})")
    ax.set_ylabel("Optimal Power p*")
    ax.set_title(f"Kurtosis vs p* — {asset} (horizon={horizon})")
    ax.grid(True, alpha=0.3)

    save_fig(fig, f"kurt_vs_pstar_{asset.replace('-','_')}_h{horizon}", figures_dir)


def plot_pstar_distribution(df: pd.DataFrame, asset: str, horizon: int,
                             figures_dir: str = "results/figures"):
    subset = df[(df["asset"] == asset) & (df["horizon"] == horizon)]["p_star"].dropna()
    if subset.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].hist(subset, bins=50, edgecolor="black", alpha=0.7, density=True)
    axes[0].axvline(x=0.5, color="r", linestyle="--", label="p=0.5")
    axes[0].axvline(x=subset.mean(), color="k", linestyle="-", label=f"mean={subset.mean():.3f}")
    axes[0].axvline(x=subset.median(), color="g", linestyle="--", label=f"median={subset.median():.3f}")
    axes[0].set_xlabel("p*")
    axes[0].set_ylabel("Density")
    axes[0].set_title(f"p* Distribution — {asset} (h={horizon})")
    axes[0].legend()

    subset.plot.box(ax=axes[1])
    axes[1].set_ylabel("p*")
    axes[1].set_title(f"p* Box Plot — {asset} (h={horizon})")

    plt.tight_layout()
    save_fig(fig, f"pstar_dist_{asset.replace('-','_')}_h{horizon}", figures_dir)


def plot_pstar_by_regime(df: pd.DataFrame, asset: str, horizon: int,
                          regime_col: str = "regime_3",
                          figures_dir: str = "results/figures"):
    subset = df[(df["asset"] == asset) & (df["horizon"] == horizon)].dropna(subset=[regime_col, "p_star"])
    if subset.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    order = sorted(subset[regime_col].unique())
    sns.boxplot(data=subset, x=regime_col, y="p_star", order=order, ax=axes[0])
    axes[0].set_title(f"p* by Regime — {asset} (h={horizon})")

    stats = subset.groupby(regime_col)["p_star"].agg(["mean", "median", "std", "count"])
    stats.plot(kind="bar", ax=axes[1], y="mean", yerr="std", capsize=3)
    axes[1].set_title(f"Mean p* by Regime — {asset} (h={horizon})")
    axes[1].set_ylabel("Mean p*")

    plt.tight_layout()
    save_fig(fig, f"pstar_by_regime_{asset.replace('-','_')}_h{horizon}", figures_dir)


def plot_pstar_by_horizon(df: pd.DataFrame, asset: str,
                           figures_dir: str = "results/figures"):
    subset = df[(df["asset"] == asset)].dropna(subset=["p_star", "horizon"])
    if subset.empty:
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    order = sorted(subset["horizon"].unique())
    sns.boxplot(data=subset, x="horizon", y="p_star", order=order, ax=ax)
    ax.set_xlabel("Forecast Horizon (days)")
    ax.set_ylabel("Optimal Power p*")
    ax.set_title(f"p* by Forecast Horizon — {asset}")
    ax.grid(True, alpha=0.3)

    save_fig(fig, f"pstar_by_horizon_{asset.replace('-','_')}", figures_dir)


def plot_horizon_regime_heatmap(df: pd.DataFrame, asset: str,
                                  regime_col: str = "regime_3",
                                  figures_dir: str = "results/figures"):
    subset = df[(df["asset"] == asset)].dropna(subset=["p_star", "horizon", regime_col])
    if subset.empty:
        return

    pivot = subset.groupby(["horizon", regime_col])["p_star"].mean().unstack()

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="RdYlGn_r", ax=ax, cbar_kws={"label": "Mean p*"})
    ax.set_title(f"Mean p* — Horizon x Regime — {asset}")
    ax.set_xlabel("Volatility Regime")
    ax.set_ylabel("Forecast Horizon")

    save_fig(fig, f"horizon_regime_heatmap_{asset.replace('-','_')}", figures_dir)


def plot_forecast_error_comparison(metrics_df: pd.DataFrame, asset: str,
                                    figures_dir: str = "results/figures"):
    subset = metrics_df[metrics_df["asset"] == asset]
    if subset.empty:
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, metric in enumerate(["mae", "rmse", "qlike"]):
        pivot = subset.pivot_table(values=metric, index="horizon", columns="method")
        pivot.plot(kind="bar", ax=axes[i], rot=0)
        axes[i].set_title(f"{metric.upper()} — {asset}")
        axes[i].set_xlabel("Horizon")
        axes[i].set_ylabel(metric.upper())

    plt.tight_layout()
    save_fig(fig, f"forecast_errors_{asset.replace('-','_')}", figures_dir)


def plot_cumulative_performance(strategy_equity: dict[str, pd.Series], asset: str,
                                  figures_dir: str = "results/figures"):
    fig, ax = plt.subplots(figsize=(14, 7))
    for name, equity in strategy_equity.items():
        ax.plot(equity.index, equity.values, label=name, linewidth=1.2)

    ax.set_xlabel("Date")
    ax.set_ylabel("Cumulative Return")
    ax.set_title(f"Cumulative Performance — {asset}")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_yscale("log")

    save_fig(fig, f"cumulative_perf_{asset.replace('-','_')}", figures_dir)


def plot_drawdown_comparison(strategy_equity: dict[str, pd.Series], asset: str,
                               figures_dir: str = "results/figures"):
    fig, ax = plt.subplots(figsize=(14, 5))
    for name, equity in strategy_equity.items():
        dd = (equity - equity.cummax()) / equity.cummax()
        ax.fill_between(dd.index, dd.values, alpha=0.3, label=name)

    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    ax.set_title(f"Drawdown Comparison — {asset}")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    save_fig(fig, f"drawdown_comparison_{asset.replace('-','_')}", figures_dir)


def plot_rolling_relationship(df: pd.DataFrame, asset: str, horizon: int,
                               vol_col: str = "rolling_std_21",
                               window: int = 60,
                               figures_dir: str = "results/figures"):
    subset = df[(df["asset"] == asset) & (df["horizon"] == horizon)].copy()
    subset = subset.dropna(subset=[vol_col, "p_star"])
    if len(subset) < window:
        return

    rolling_corr = subset[vol_col].rolling(window=window).corr(subset["p_star"])

    fig, ax1 = plt.subplots(figsize=(14, 5))
    ax2 = ax1.twinx()

    ax1.plot(subset["timestamp"], subset["p_star"], alpha=0.5, label="p*", color="blue")
    ax2.plot(subset["timestamp"], rolling_corr, color="red", label=f"Rolling Corr ({window}d)")

    ax1.set_xlabel("Date")
    ax1.set_ylabel("p*", color="blue")
    ax2.set_ylabel("Rolling Correlation", color="red")
    ax1.set_title(f"Rolling Relationship p* vs Volatility — {asset} (h={horizon})")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2)

    save_fig(fig, f"rolling_rel_{asset.replace('-','_')}_h{horizon}", figures_dir)


def plot_predicted_vs_observed(df: pd.DataFrame, asset: str, horizon: int,
                                 pred_col: str = "p_star_predicted",
                                 obs_col: str = "p_star",
                                 figures_dir: str = "results/figures"):
    subset = df[(df["asset"] == asset) & (df["horizon"] == horizon)].dropna(subset=[pred_col, obs_col])
    if subset.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(subset[obs_col], subset[pred_col], alpha=0.3, s=10)
    lims = [min(subset[obs_col].min(), subset[pred_col].min()),
            max(subset[obs_col].max(), subset[pred_col].max())]
    ax.plot(lims, lims, "r--", alpha=0.5, label="Perfect prediction")
    ax.set_xlabel("Observed p*")
    ax.set_ylabel("Predicted p*")
    ax.set_title(f"Predicted vs Observed p* — {asset} (h={horizon})")
    ax.legend()
    ax.grid(True, alpha=0.3)

    save_fig(fig, f"pred_vs_obs_{asset.replace('-','_')}_h{horizon}", figures_dir)
