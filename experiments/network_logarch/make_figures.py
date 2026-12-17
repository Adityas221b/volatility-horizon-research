"""Figures for the network log-ARCH + multi-asset horizon experiments (figures N1-N7)."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIG = HERE / "figures"; FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
which = sys.argv[1] if len(sys.argv) > 1 else "all"

# N1: horizon exponent b with 90% block-bootstrap interval, all assets
if which in ("all", "multi"):
    m = pd.read_csv(RES / "pstar_multi_asset.csv").sort_values("b")
    trad = m.asset.isin(["S&P 500 (SPY)", "Gold (GLD)", "EUR/USD"])
    fig, ax = plt.subplots(figsize=(4.8, 5.6))
    y = np.arange(len(m))
    col = np.where(trad, "#0072B2", np.where(m.b_hi < 0, "#D55E00", np.where(m.b_lo > 0, "#009E73", "#999999")))
    ax.errorbar(m.b, y, xerr=[m.b - m.b_lo, m.b_hi - m.b], fmt="none", ecolor=col, elinewidth=1.2)
    ax.scatter(m.b, y, c=col, s=14, zorder=3)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels(m.asset, fontsize=7.5)
    ax.set_xlabel("Horizon exponent $b$ in mean $p^*(h)=a\\,h^{b}$ (90% CI)")
    fig.tight_layout(); fig.savefig(FIG / "N1_horizon_exponents.pdf"); plt.close(fig)

if which in ("all", "net"):
    s = json.load(open(RES / "summary.json"))
    acc = pd.read_csv(RES / "forecast_accuracy.csv")
    coins = s["coins"]

    # N2: network graph (correlation 3-NN) drawn with an MDS layout of correlation distances
    w = np.load(RES / "weights.npz")
    W = w["B3"]
    from sklearn.manifold import MDS
    px = pd.read_parquet(HERE / "crypto_close.parquet").drop(columns=["ICP-USD"]).loc["2020-10-15":].dropna()
    r = np.log(px).diff().dropna().to_numpy()[:s["M"]]
    D = np.sqrt(np.maximum(2 * (1 - np.corrcoef(r.T)), 0))
    pos = MDS(n_components=2, dissimilarity="precomputed", random_state=1, normalized_stress="auto").fit_transform(D)
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    for i in range(len(coins)):
        for j in np.nonzero(W[i])[0]:
            ax.annotate("", xy=pos[i], xytext=pos[j], arrowprops=dict(arrowstyle="->", color="#999999", lw=0.6, alpha=0.7))
    ax.scatter(pos[:, 0], pos[:, 1], s=60, color="#E69F00", zorder=3)
    for i, c in enumerate(coins):
        ax.text(pos[i, 0], pos[i, 1] + 0.03, c, ha="center", fontsize=7)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "N2_network.pdf"); plt.close(fig)

    # N3: out-of-sample accuracy relative to univariate log-ARCH
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    lab = [m.replace("Univariate ", "Univariate\n").replace(" (inv. dist.)", "\n(inv. dist.)")
           .replace("Correlation ", "Corr.\n").replace("Regime network ", "Regime\nnetwork ") for m in acc.model]
    x = np.arange(len(acc)); wd = 0.26
    for i, (c, colr) in enumerate([("RMSFE_rel", "#999999"), ("MAFE_rel", "#E69F00"), ("QLIKE_rel", "#0072B2")]):
        ax.bar(x + (i - 1) * wd, acc[c], wd, color=colr, label=c.split("_")[0])
    ax.axhline(1, color="k", lw=0.6)
    lo = min(acc[["RMSFE_rel", "MAFE_rel", "QLIKE_rel"]].min()) - 0.03
    ax.set_ylim(lo, 1.02)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=6.5)
    ax.set_ylabel("Loss relative to univariate")
    ax.legend(frameon=False, fontsize=7, ncol=3)
    fig.tight_layout(); fig.savefig(FIG / "N3_accuracy.pdf"); plt.close(fig)

    # N4: per-coin MAFE gain of the best network
    g = pd.read_csv(RES / "per_coin_gain.csv").sort_values("mafe_gain")
    fig, ax = plt.subplots(figsize=(5.4, 2.7))
    ax.bar(g.coin, 100 * g.mafe_gain, color=np.where(g.mafe_gain > 0, "#E69F00", "#999999"))
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("MAFE reduction vs univariate (%)")
    ax.tick_params(axis="x", labelrotation=90, labelsize=7)
    fig.tight_layout(); fig.savefig(FIG / "N4_per_coin.pdf"); plt.close(fig)

    # N5: calm vs turbulent spillover parameter (full sample)
    rg = s["regime_full"]
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    vals = [rg["rho_calm"], rg["rho_turbulent"]]; ses = [rg["se_calm"], rg["se_turbulent"]]
    ax.bar([0, 1], vals, yerr=1.96 * np.array(ses), color=["#0072B2", "#D55E00"], capsize=4, width=0.55)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Calm days", "Turbulent days\n(high vol-of-vol)"])
    ax.set_ylabel("Instantaneous spillover $\\hat\\rho$")
    ax.set_title(f"difference {rg['diff']:+.3f}, z = {rg['z']:.1f}", fontsize=8.5)
    fig.tight_layout(); fig.savefig(FIG / "N5_regime_rho.pdf"); plt.close(fig)

    # N6: time path of rho with market vol-of-vol
    p = pd.read_csv(RES / "rho_path.csv", parse_dates=["date"])
    weak = p.se > 0.3                               # weak-instrument windows (early-2022), masked
    p.loc[weak, ["rho", "se"]] = np.nan
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ax.fill_between(p.date, p.rho - 1.96 * p.se, p.rho + 1.96 * p.se, color="#E69F00", alpha=0.25, lw=0)
    ax.plot(p.date, p.rho, color="#E69F00", lw=1.3, label="$\\hat\\rho$ (250-day window)")
    ax.set_ylabel("Spillover $\\hat\\rho$")
    ax2 = ax.twinx()
    ax2.plot(p.date, p.vov, color="#0072B2", lw=1, label="market vol-of-vol")
    ax2.set_ylabel("Vol-of-vol (window mean)", color="#0072B2")
    ax2.spines["top"].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7, loc="lower right", ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "N6_rho_path.pdf"); plt.close(fig)

    # N7: network gain on calm vs turbulent forecast days
    br = s["by_regime"]
    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ax.bar([0, 1], [100 * br["gain_calm"], 100 * br["gain_turbulent"]], color=["#0072B2", "#D55E00"], width=0.55)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks([0, 1]); ax.set_xticklabels([f"Calm days\n(n={br['n_calm']})", f"Turbulent days\n(n={br['n_turb']})"])
    ax.set_ylabel("MAFE reduction vs univariate (%)")
    fig.tight_layout(); fig.savefig(FIG / "N7_gain_by_regime.pdf"); plt.close(fig)
print("figures done:", which)
