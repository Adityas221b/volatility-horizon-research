"""Additional figures for the extended findings summary (figures 5-11)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
COL = {"BTC-USD": "#E69F00", "ETH-USD": "#0072B2", "SOL-USD": "#009E73"}
HCOL = {1: "#440154", 3: "#3b528b", 7: "#21918c", 14: "#5ec962", 30: "#c8b100"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
GRID = np.array([0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85,
                 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35, 1.40, 1.45, 1.50, 1.55, 1.60, 1.65,
                 1.70, 1.75, 1.80, 1.85, 1.90, 1.95, 2.00, 2.10, 2.20, 2.30, 2.40, 2.50, 2.60, 2.70, 2.80, 2.90, 3.00])
H = [1, 3, 7, 14, 30]

m = pd.read_parquet(ROOT / "results/master_pstar_dataset.parquet")
m = m[m.window_type == "expanding"].copy()
m["timestamp"] = pd.to_datetime(m.timestamp)
btc = m[m.asset == "BTC-USD"]

# 5. How p* is chosen: full-sample z-scored MAE as a function of p, per horizon (BTC)
px = pd.read_parquet(ROOT / "data/processed/BTC_USD.parquet")
r = px["log_return"].to_numpy()
n, W = len(r), 252
M = np.full((n, len(GRID)), np.nan)
for t in range(W, n):
    w = r[t - W:t]
    dev = np.maximum(np.abs(w - w.mean()), 1e-300)
    M[t] = (dev[:, None] ** GRID[None, :]).mean(0) ** (1 / GRID)
fig, ax = plt.subplots(figsize=(4.8, 3.2))
for h in H:
    rv = np.full(n, np.nan)
    for t in range(n - h):
        rv[t] = np.sqrt(np.sum(r[t:t + h] ** 2))
    ok = ~np.isnan(rv) & ~np.isnan(M).any(1)
    Mz = (M[ok] - M[ok].mean(0)) / M[ok].std(0)
    rz = (rv[ok] - rv[ok].mean()) / rv[ok].std()
    loss = np.abs(Mz - rz[:, None]).mean(0)
    rel = loss / loss.min()
    ax.plot(GRID, rel, color=HCOL[h], lw=1.3, label=f"h={h}")
    ax.plot(GRID[loss.argmin()], 1, "o", color=HCOL[h], ms=4)
ax.set_xlabel("Power p"); ax.set_ylabel("z-scored MAE / minimum")
ax.set_ylim(0.99, 1.12)
ax.legend(frameon=False, fontsize=7.5, ncol=2)
fig.tight_layout(); fig.savefig(OUT / "fig5_loss_curves.pdf"); plt.close(fig)

# 6. Distribution of p* by horizon for each asset
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.6), sharey=True)
for ax, (a, g) in zip(axes, m.groupby("asset")):
    ax.boxplot([g.loc[g.horizon == h, "p_star"] for h in H], showfliers=False, widths=0.55,
               medianprops=dict(color=COL[a], lw=1.5))
    ax.set_xticks(range(1, 6)); ax.set_xticklabels([str(h) for h in H])
    ax.set_title(a[:3], fontsize=9); ax.set_xlabel("h (days)")
axes[0].set_ylabel("$p^*$")
fig.tight_layout(); fig.savefig(OUT / "fig6_pstar_distribution.pdf"); plt.close(fig)

# 7. Mean p* by horizon x volatility regime (heatmaps)
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw=dict(wspace=0.35))
for k, (ax, (a, g)) in enumerate(zip(axes, m.groupby("asset"))):
    t = g.dropna(subset=["regime_3"]).pivot_table(index="horizon", columns="regime_3", values="p_star", aggfunc="mean")
    t = t[["LOW", "NORMAL", "HIGH"]]
    im = ax.imshow(t.values, cmap="viridis", vmin=0.3, vmax=1.3, aspect="auto")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            ax.text(j, i, f"{t.values[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if t.values[i, j] < 0.85 else "black")
    ax.set_xticks(range(3)); ax.set_xticklabels(["Low", "Normal", "High"], fontsize=7.5)
    ax.set_yticks(range(5)); ax.set_yticklabels([f"h={h}" for h in H] if k == 0 else [], fontsize=7.5)
    ax.set_title(a[:3], fontsize=9)
fig.colorbar(im, ax=axes, shrink=0.8, label="mean $p^*$")
fig.savefig(OUT / "fig7_regime_heatmap.pdf", bbox_inches="tight"); plt.close(fig)

# 8. p* vs current drawdown (BTC, h = 7)
g = btc[btc.horizon == 7].dropna(subset=["current_drawdown"])
rho, pv = stats.spearmanr(g.current_drawdown, g.p_star)
fig, ax = plt.subplots(figsize=(4.4, 3.0))
hb = ax.scatter(g.current_drawdown, g.p_star, c=g.timestamp.dt.year, cmap="viridis", s=4, alpha=0.6)
ax.set_xlabel("Current drawdown from running peak"); ax.set_ylabel("$p^*$ (BTC, h=7)")
ax.set_title(f"Spearman $\\rho$ = {rho:.2f}", fontsize=8.5)
fig.colorbar(hb, ax=ax, label="year")
fig.tight_layout(); fig.savefig(OUT / "fig8_drawdown.pdf"); plt.close(fig)

# 9. Robustness of the BTC horizon profile to the estimation window
fig, ax = plt.subplots(figsize=(4.6, 3.1))
sty = {"expanding": ("-", "#E69F00"), "rolling_252": (":", "#555555"), "rolling_504": ("--", "#0072B2"),
       "rolling_756": ("-.", "#009E73")}
for wt, (ls, c) in sty.items():
    f = ROOT / f"results/BTC_USD_{wt}_wf.parquet"
    g = pd.read_parquet(f)
    s = g.groupby("horizon").p_star.mean()
    hh, y = s.index.to_numpy(float), s.to_numpy()
    b, la = np.polyfit(np.log(hh), np.log(y), 1)
    ax.plot(hh, y, ls, marker="o", ms=3.5, color=c, label=f"{wt.replace('_', ' ')}: $b={b:.3f}$")
ax.set_xscale("log"); ax.set_xticks(H); ax.set_xticklabels([str(h) for h in H])
ax.set_xlabel("Forecast horizon h (days)"); ax.set_ylabel("Mean $p^*$ (BTC)")
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(OUT / "fig9_window_robustness.pdf"); plt.close(fig)

# 10. Cross-asset co-movement of p* (h = 7), the motivation for a network model
piv = m[m.horizon == 7].pivot_table(index="timestamp", columns="asset", values="p_star").dropna()
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(6.8, 2.7), gridspec_kw=dict(width_ratios=[2.3, 1]))
for a in piv.columns:
    ax.plot(piv.index, piv[a], color=COL[a], lw=0.9, label=a[:3])
ax.set_ylabel("$p^*$ (h=7)"); ax.legend(frameon=False, fontsize=7.5)
ch = piv.diff(30).dropna()
cm = ch.corr(method="spearman").values
im = ax2.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
for i in range(3):
    for j in range(3):
        ax2.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7.5)
lab = [c[:3] for c in piv.columns]
ax2.set_xticks(range(3)); ax2.set_xticklabels(lab); ax2.set_yticks(range(3)); ax2.set_yticklabels(lab)
ax2.set_title("Corr. of 30-day changes", fontsize=8)
fig.tight_layout(); fig.savefig(OUT / "fig10_cross_asset.pdf"); plt.close(fig)
print("common sample", piv.index.min().date(), piv.index.max().date(), "corr of 30d changes:\n", ch.corr(method="spearman").round(2))

# 11. Persistence: expanding vs rolling vs non-overlapping windows (BTC)
o = pd.read_csv(ROOT / "results/mechanical_overlap_results.csv")
o = o[o.asset == "BTC-USD"].set_index("method")
lags = ["acf_1", "acf_5", "acf_10", "acf_20", "acf_50"]
fig, ax = plt.subplots(figsize=(4.6, 3.0))
for meth, c in [("expanding", "#E69F00"), ("rolling_252", "#555555"), ("nonoverlap_200", "#0072B2"),
                ("nonoverlap_100", "#009E73")]:
    ax.plot([1, 5, 10, 20, 50], o.loc[meth, lags].to_numpy(float), "o-", ms=3.5, color=c, label=meth.replace("_", " "))
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel("Lag (days)"); ax.set_ylabel("Autocorrelation of $p^*$")
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(OUT / "fig11_persistence.pdf"); plt.close(fig)
print("spearman drawdown", round(rho, 3))
