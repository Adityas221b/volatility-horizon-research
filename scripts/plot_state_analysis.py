from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
from src.models.state_analysis import load_returns, compute_pstar_series, get_power_grid

RESULTS_DIR = Path("results")
FIG_DIR = RESULTS_DIR / "figures" / "state_analysis"
ASSETS = ["BTC-USD", "ETH-USD", "SOL-USD"]
ASSET_COLORS = {"BTC-USD": "#F7931A", "ETH-USD": "#627EEA", "SOL-USD": "#9945FF"}


def figure1_acf_comparison():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Figure 1: ACF Comparison — Real vs Null Models", fontsize=13)

    null_file = RESULTS_DIR / "null_distributions.pkl"
    if not null_file.exists():
        print("  Skipping: null_distributions.pkl not found")
        return

    with open(null_file, "rb") as f:
        null_data = pickle.load(f)

    lags = np.arange(0, 51)
    for i, asset in enumerate(ASSETS):
        ax = axes[i]
        if asset not in null_data:
            continue

        # Real ACF
        real_acf = null_data[asset]["iid"]["real_acf"]
        ax.plot(lags, real_acf, "k-", linewidth=2, label="Real")

        # Null distributions
        for null_name, color, ls in [("iid", "blue", "--"), ("block_50", "green", ":"), ("garch", "red", "-.")]:
            if null_name not in null_data[asset]:
                continue
            null_acfs = null_data[asset][null_name]["null_acfs"]
            mean_acf = null_acfs.mean(axis=0)
            q05 = np.percentile(null_acfs, 5, axis=0)
            q95 = np.percentile(null_acfs, 95, axis=0)
            ax.plot(lags, mean_acf, ls, color=color, linewidth=1.5, label=f"Null: {null_name}")
            ax.fill_between(lags, q05, q95, alpha=0.1, color=color)

        ax.set_xlabel("Lag")
        ax.set_ylabel("ACF")
        ax.set_title(asset, fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "acf_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: acf_comparison.png")


def figure2_excess_persistence():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Figure 2: Excess Persistence (EP = rho_1_real - rho_1_null)", fontsize=13)

    null_file = RESULTS_DIR / "null_distributions.pkl"
    if not null_file.exists():
        return

    with open(null_file, "rb") as f:
        null_data = pickle.load(f)

    for i, asset in enumerate(ASSETS):
        ax = axes[i]
        if asset not in null_data:
            continue

        nulls = ["iid", "block_50", "garch"]
        ep_vals = []
        p_vals = []
        for n in nulls:
            if n in null_data[asset]:
                res = null_data[asset][n]
                ep_vals.append(res["excess_persistence"])
                p_vals.append(res["p_value"])

        colors = ["blue", "green", "red"][:len(nulls)]
        bars = ax.bar(nulls, ep_vals, color=colors, alpha=0.7)
        for bar, pv in zip(bars, p_vals):
            star = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else "ns"))
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{pv:.3f}\n{star}", ha="center", va="bottom", fontsize=8)

        ax.axhline(y=0, color="black", linewidth=0.8)
        ax.set_ylabel("Excess Persistence")
        ax.set_title(asset, fontsize=11)
        ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "excess_persistence.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: excess_persistence.png")


def figure3_dgp_comparison():
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Figure 3: DGP Comparison — Real vs Synthetic p* ACF", fontsize=13)

    dgp_file = RESULTS_DIR / "dgp_comparison.pkl"
    if not dgp_file.exists():
        print("  Skipping: dgp_comparison.pkl not found")
        return

    with open(dgp_file, "rb") as f:
        dgp_data = pickle.load(f)

    lags = np.arange(0, 51)
    for i, asset in enumerate(ASSETS):
        ax = axes[i]
        if asset not in dgp_data:
            continue

        data = dgp_data[asset]
        ax.plot(lags, data["real_acf"], "k-", linewidth=2, label="REAL")

        colors = ["blue", "green", "orange", "red"]
        for (name, acf_matrix), color in zip(data["dgps"].items(), colors):
            mean_acf = acf_matrix.mean(axis=0)
            q05 = np.percentile(acf_matrix, 5, axis=0)
            q95 = np.percentile(acf_matrix, 95, axis=0)
            ax.plot(lags, mean_acf, "--", color=color, linewidth=1.5, label=name)
            ax.fill_between(lags, q05, q95, alpha=0.1, color=color)

        ax.set_xlabel("Lag")
        ax.set_ylabel("ACF")
        ax.set_title(asset, fontsize=11)
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "dgp_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: dgp_comparison.png")


def figure4_lead_lag():
    fig = plt.figure(figsize=(16, 12))
    gs = GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.35)
    fig.suptitle("Figure 4: Lead-Lag Cross-Correlations (dp* vs Market Variables)", fontsize=13, y=0.98)

    ll_file = RESULTS_DIR / "lead_lag_results.pkl"
    if not ll_file.exists():
        print("  Skipping: lead_lag_results.pkl not found")
        return

    with open(ll_file, "rb") as f:
        ll_data = pickle.load(f)

    vars_to_plot = ["garman_klass_vol_21", "current_drawdown", "vol_of_vol_21"]
    for i, asset in enumerate(ASSETS):
        if asset not in ll_data:
            continue
        for j, var_name in enumerate(vars_to_plot):
            ax = fig.add_subplot(gs[j, i])
            if var_name not in ll_data[asset]:
                continue
            data = ll_data[asset][var_name]
            lags = data["lags"]
            corrs = data["corrs"]
            ci_l = data["ci_lower"]
            ci_u = data["ci_upper"]

            ax.plot(lags, corrs, color=ASSET_COLORS[asset], linewidth=2)
            ax.fill_between(lags, ci_l, ci_u, alpha=0.2, color=ASSET_COLORS[asset])
            ax.axhline(y=0, color="gray", linewidth=0.8)
            ax.axvline(x=0, color="gray", linewidth=0.8, linestyle=":")

            # Mark peak
            peak_idx = np.argmax(np.abs(corrs))
            ax.plot(lags[peak_idx], corrs[peak_idx], "rv", markersize=8)

            short_var = var_name.replace("garman_klass_vol_21", "Volatility")\
                                .replace("current_drawdown", "Drawdown")\
                                .replace("vol_of_vol_21", "Vol-of-Vol")
            ax.set_title(f"{asset} — {short_var}", fontsize=10)
            ax.set_xlabel("Lag (days)")
            ax.set_ylabel("Corr")
            ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "lead_lag.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: lead_lag.png")


def figure5_hmm_states():
    hmm_file = RESULTS_DIR / "hmm_results.pkl"
    if not hmm_file.exists():
        print("  Skipping: hmm_results.pkl not found")
        return

    with open(hmm_file, "rb") as f:
        hmm_data = pickle.load(f)

    fig, axes = plt.subplots(3, 1, figsize=(16, 12))
    fig.suptitle("Figure 5: HMM State Sequence Over Time", fontsize=13, y=0.98)

    power_grid = get_power_grid()
    for i, asset in enumerate(ASSETS):
        ax = axes[i]
        if asset not in hmm_data or "hmm" not in hmm_data[asset]:
            continue

        returns, timestamps = load_returns(asset)
        pstar = compute_pstar_series(returns, power_grid, horizon=7, verbose=False)
        valid = ~np.isnan(pstar)

        states = hmm_data[asset]["hmm"]["states"]
        pstar_valid = pstar[valid]
        ts_valid = timestamps[valid]

        cmap = plt.cm.Set1
        unique_states = sorted(set(states))
        for s in unique_states:
            mask = states == s
            ax.scatter(ts_valid[mask], pstar_valid[mask], c=[cmap(s / max(len(unique_states), 1))],
                       s=3, alpha=0.6, label=f"State {int(s)}")

        ax.set_ylabel("p*")
        ax.set_title(f"{asset} (k={hmm_data[asset]['hmm']['best_k']})", fontsize=11, loc="left")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=12))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha="right")
        if i == 0:
            ax.legend(fontsize=8, ncol=len(unique_states))
        ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "hmm_states.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: hmm_states.png")


def figure6_state_durations():
    dur_file = RESULTS_DIR / "state_duration_results.pkl"
    if not dur_file.exists():
        print("  Skipping: state_duration_results.pkl not found")
        return

    with open(dur_file, "rb") as f:
        dur_data = pickle.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Figure 6: Expected State Durations (Method Comparison)", fontsize=13)

    for i, asset in enumerate(ASSETS):
        ax = axes[i]
        if asset not in dur_data:
            continue

        methods = []
        durations = []
        for method in ["quantile_terciles", "kmeans_3", "gmm"]:
            if method in dur_data[asset]:
                dur = dur_data[asset][method]["dur"]
                methods.append(method)
                durations.append(dur.mean())

        if methods:
            bars = ax.bar(methods, durations, color=ASSET_COLORS[asset], alpha=0.7)
            for bar, d in zip(bars, durations):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                        f"{d:.1f}", ha="center", va="bottom", fontsize=9)

        ax.set_ylabel("Expected Duration (days)")
        ax.set_title(asset, fontsize=11)
        ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "state_durations.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: state_durations.png")


def figure7_transition_matrices():
    dur_file = RESULTS_DIR / "state_duration_results.pkl"
    if not dur_file.exists():
        return

    with open(dur_file, "rb") as f:
        dur_data = pickle.load(f)

    fig, axes = plt.subplots(3, 3, figsize=(15, 14))
    fig.suptitle("Figure 7: Transition Probability Matrices", fontsize=13, y=0.98)

    methods = ["quantile_terciles", "kmeans_3", "gmm"]
    method_labels = ["Terciles", "k-means (k=3)", "GMM"]

    for i, asset in enumerate(ASSETS):
        for j, method in enumerate(methods):
            ax = axes[i, j]
            if asset not in dur_data or method not in dur_data[asset]:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center", transform=ax.transAxes)
                continue

            trans = dur_data[asset][method]["trans"]
            im = ax.imshow(trans, cmap="YlOrRd", vmin=0, vmax=1)
            for ii in range(trans.shape[0]):
                for jj in range(trans.shape[1]):
                    ax.text(jj, ii, f"{trans[ii, jj]:.2f}", ha="center", va="center",
                            fontsize=10, color="black" if trans[ii, jj] < 0.7 else "white")

            ax.set_xlabel("To state")
            ax.set_ylabel("From state")
            ax.set_title(f"{asset} — {method_labels[j]}", fontsize=10)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "transition_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: transition_matrices.png")


def figure8_summary_dashboard():
    fig = plt.figure(figsize=(18, 12))
    gs = GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.35)
    fig.suptitle("Figure 8: State Analysis Summary Dashboard", fontsize=15, y=0.98)

    # Panel A: ACF comparison BTC
    ax_a = fig.add_subplot(gs[0, :2])
    null_file = RESULTS_DIR / "null_distributions.pkl"
    if null_file.exists():
        with open(null_file, "rb") as f:
            null_data = pickle.load(f)
        if "BTC-USD" in null_data:
            lags = np.arange(0, 51)
            real = null_data["BTC-USD"]["iid"]["real_acf"]
            ax_a.plot(lags, real, "k-", linewidth=2, label="Real BTC")
            for name, color, ls in [("iid", "blue", "--"), ("garch", "red", "-.")]:
                if name in null_data["BTC-USD"]:
                    m = null_data["BTC-USD"][name]["null_acfs"].mean(axis=0)
                    ax_a.plot(lags, m, ls, color=color, linewidth=1.5, label=f"Null: {name}")
    ax_a.set_title("A. ACF Comparison (BTC)", fontsize=11, loc="left")
    ax_a.set_xlabel("Lag")
    ax_a.set_ylabel("ACF")
    ax_a.legend(fontsize=8)
    ax_a.grid(True, alpha=0.3)

    # Panel B: Excess persistence
    ax_b = fig.add_subplot(gs[0, 2])
    if null_file.exists():
        with open(null_file, "rb") as f:
            null_data = pickle.load(f)
        for i, asset in enumerate(ASSETS):
            if asset in null_data and "garch" in null_data[asset]:
                ep = null_data[asset]["garch"]["excess_persistence"]
                ax_b.bar([asset.replace("-USD", "")], [ep], color=list(ASSET_COLORS.values())[i], alpha=0.7)
    ax_b.axhline(y=0, color="black", linewidth=0.8)
    ax_b.set_title("B. Excess Persistence (GARCH null)", fontsize=11, loc="left")
    ax_b.set_ylabel("EP")
    ax_b.grid(True, alpha=0.3, axis="y")

    # Panel C: DGP comparison
    ax_c = fig.add_subplot(gs[1, :2])
    dgp_file = RESULTS_DIR / "dgp_comparison.pkl"
    if dgp_file.exists():
        with open(dgp_file, "rb") as f:
            dgp_data = pickle.load(f)
        if "BTC-USD" in dgp_data:
            lags = np.arange(0, 51)
            ax_c.plot(lags, dgp_data["BTC-USD"]["real_acf"], "k-", linewidth=2, label="REAL")
            colors = ["blue", "green", "orange", "red"]
            for (name, matrix), color in zip(dgp_data["BTC-USD"]["dgps"].items(), colors):
                ax_c.plot(lags, matrix.mean(axis=0), "--", color=color, linewidth=1.5, label=name)
    ax_c.set_title("C. DGP Comparison (BTC)", fontsize=11, loc="left")
    ax_c.set_xlabel("Lag")
    ax_c.set_ylabel("ACF")
    ax_c.legend(fontsize=7)
    ax_c.grid(True, alpha=0.3)

    # Panel D: HMM states BTC
    ax_d = fig.add_subplot(gs[1, 2])
    hmm_file = RESULTS_DIR / "hmm_results.pkl"
    if hmm_file.exists():
        with open(hmm_file, "rb") as f:
            hmm_data = pickle.load(f)
        if "BTC-USD" in hmm_data and "hmm" in hmm_data["BTC-USD"]:
            chars = hmm_data["BTC-USD"]["hmm"]["state_chars"]
            x = np.arange(len(chars))
            ax_d.bar(x, chars["p_star_mean"], color="steelblue", alpha=0.7)
            ax_d.set_xticks(x)
            ax_d.set_xticklabels([f"S{int(s)}" for s in chars["state"]])
    ax_d.set_title("D. HMM State Means (BTC)", fontsize=11, loc="left")
    ax_d.set_ylabel("Mean p*")
    ax_d.grid(True, alpha=0.3, axis="y")

    # Panel E: Information content
    ax_e = fig.add_subplot(gs[2, 0])
    ic_file = RESULTS_DIR / "information_content_results.pkl"
    if ic_file.exists():
        with open(ic_file, "rb") as f:
            ic_data = pickle.load(f)
        for asset in ASSETS:
            if asset in ic_data:
                short = asset.replace("-USD", "")
                imp = ic_data[asset]["improvement_pstar"]
                ax_e.bar([short], [imp], color=ASSET_COLORS[asset], alpha=0.7)
    ax_e.axhline(y=0, color="black", linewidth=0.8)
    ax_e.set_title("E. p* Info Content (MAE%)", fontsize=11, loc="left")
    ax_e.set_ylabel("Improvement %")
    ax_e.grid(True, alpha=0.3, axis="y")

    # Panel F: State durations
    ax_f = fig.add_subplot(gs[2, 1])
    dur_file = RESULTS_DIR / "state_duration_results.pkl"
    if dur_file.exists():
        with open(dur_file, "rb") as f:
            dur_data = pickle.load(f)
        if "BTC-USD" in dur_data and "gmm" in dur_data["BTC-USD"]:
            dur = dur_data["BTC-USD"]["gmm"]["durations"]
            x = np.arange(len(dur))
            ax_f.bar(x, dur, color="#F7931A", alpha=0.7)
            ax_f.set_xticks(x)
            ax_f.set_xticklabels([f"S{int(i)}" for i in range(len(dur))])
    ax_f.set_title("F. Expected Duration (GMM, BTC)", fontsize=11, loc="left")
    ax_f.set_ylabel("Duration (days)")
    ax_f.grid(True, alpha=0.3, axis="y")

    # Panel G: Overlap comparison
    ax_g = fig.add_subplot(gs[2, 2])
    overlap_file = RESULTS_DIR / "mechanical_overlap_results.csv"
    if overlap_file.exists():
        overlap = pd.read_csv(overlap_file)
        btc = overlap[overlap["asset"] == "BTC-USD"]
        methods = btc["method"].values
        rho1 = btc["acf_1"].values
        ax_g.barh(methods, rho1, color="#F7931A", alpha=0.7)
    ax_g.set_title("G. Overlap Comparison (BTC)", fontsize=11, loc="left")
    ax_g.set_xlabel("rho_1")
    ax_g.grid(True, alpha=0.3, axis="x")

    fig.savefig(FIG_DIR / "summary_dashboard.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: summary_dashboard.png")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("STATE ANALYSIS FIGURES")
    print("=" * 60)

    figure1_acf_comparison()
    figure2_excess_persistence()
    figure3_dgp_comparison()
    figure4_lead_lag()
    figure5_hmm_states()
    figure6_state_durations()
    figure7_transition_matrices()
    figure8_summary_dashboard()

    print("\n" + "=" * 60)
    print("ALL FIGURES COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
