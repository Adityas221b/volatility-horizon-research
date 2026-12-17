"""Figures for the short findings summary sent to Dr Philipp Otto (network log-ARCH).

All numbers come from results/master_pstar_dataset.parquet (expanding-window walk-forward p*),
results/research_analysis/failure_vs_normal_feature_tests.csv and the per-horizon forecast MAE
table in results/RESEARCH_REPORT.md.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
COL = {"BTC-USD": "#E69F00", "ETH-USD": "#0072B2", "SOL-USD": "#009E73"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})

m = pd.read_parquet(ROOT / "results/master_pstar_dataset.parquet")
m = m[m.window_type == "expanding"].copy()
m["timestamp"] = pd.to_datetime(m.timestamp)

# 1. Mean p* by horizon (log-log) with power-law fits
fig, ax = plt.subplots(figsize=(4.6, 3.2))
for a, g in m.groupby("asset"):
    s = g.groupby("horizon").p_star.mean()
    h, y = s.index.to_numpy(float), s.to_numpy()
    b, la = np.polyfit(np.log(h), np.log(y), 1)
    pred = np.exp(la) * h ** b
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    ax.plot(h, y, "o", color=COL[a])
    hh = np.linspace(1, 30, 100)
    ax.plot(hh, np.exp(la) * hh ** b, "-", color=COL[a], lw=1.2,
            label=f"{a[:3]}: $p^*={np.exp(la):.3f}\\,h^{{{b:.3f}}}$, $R^2={r2:.2f}$")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks([1, 3, 7, 14, 30]); ax.set_xticklabels(["1", "3", "7", "14", "30"])
ax.set_yticks([0.4, 0.6, 0.8, 1.0]); ax.set_yticklabels(["0.4", "0.6", "0.8", "1.0"])
ax.set_xlabel("Forecast horizon h (days)"); ax.set_ylabel("Mean optimal power $p^*$")
ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(OUT / "fig1_horizon_law.pdf"); plt.close(fig)

# 2. BTC p*(t) for h = 1, 7, 30 with the horizon-law prediction
btc = m[m.asset == "BTC-USD"]
fig, axes = plt.subplots(3, 1, figsize=(6.4, 4.4), sharex=True)
for ax, h in zip(axes, [1, 7, 30]):
    g = btc[btc.horizon == h].sort_values("timestamp")
    ax.plot(g.timestamp, g.p_star, color=COL["BTC-USD"], lw=0.8)
    pred = 0.960 * h ** -0.136
    ax.axhline(pred, color="k", ls="--", lw=0.8)
    bad = (g.p_star - pred).abs() > 0.75
    ax.fill_between(g.timestamp, 0, 3.1, where=bad, color="grey", alpha=0.25, lw=0)
    ax.set_ylim(0, 3.1); ax.set_ylabel(f"$p^*$, h={h}")
axes[0].set_title("BTC: walk-forward $p^*$ (line), horizon law (dashed), |deviation| > 0.75 (shaded)", fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT / "fig2_btc_pstar_time.pdf"); plt.close(fig)

# 3. Vol-of-vol in deviation episodes vs normal periods (BTC, all horizons)
btc = btc.copy()
btc["dev"] = (btc.p_star - 0.960 * btc.horizon.astype(float) ** -0.136).abs() > 0.75
t = pd.read_csv(ROOT / "results/research_analysis/failure_vs_normal_feature_tests.csv").set_index("feature")
d, pval = t.loc["vol_of_vol_21", "cohens_d"], t.loc["vol_of_vol_21", "welch_p"]
fig, ax = plt.subplots(figsize=(4.0, 3.0))
data = [btc.loc[~btc.dev, "vol_of_vol_21"].dropna(), btc.loc[btc.dev, "vol_of_vol_21"].dropna()]
ax.boxplot(data, showfliers=False, widths=0.5)
ax.set_xticks([1, 2]); ax.set_xticklabels(["Normal", "Deviation\nepisodes"])
ax.set_ylabel("21-day volatility-of-volatility")
ax.set_title(f"Cohen's d = {d:.2f}, Welch p = {pval:.0e}", fontsize=8.5)
fig.tight_layout(); fig.savefig(OUT / "fig3_volofvol.pdf"); plt.close(fig)

# 4. Out-of-sample volatility-forecast MAE by horizon (BTC), from RESEARCH_REPORT.md
h = [1, 3, 7, 14, 30]
mae = {"Adaptive $p^*$ (equation)": [0.0164, 0.0312, 0.0598, 0.0959, 0.1543],
       "Fixed $p=1$": [0.0176, 0.0281, 0.0548, 0.0908, 0.1492],
       "Fixed $p=2$ (variance)": [0.0226, 0.0249, 0.0457, 0.0800, 0.1382]}
fig, ax = plt.subplots(figsize=(4.6, 3.0))
x = np.arange(len(h)); w = 0.26
for i, (k, v) in enumerate(mae.items()):
    rel = np.array(v) / np.array(mae["Fixed $p=2$ (variance)"])
    ax.bar(x + (i - 1) * w, rel, w, label=k, color=["#E69F00", "#999999", "#0072B2"][i])
ax.axhline(1, color="k", lw=0.6)
ax.set_xticks(x); ax.set_xticklabels([f"h={v}" for v in h])
ax.set_ylabel("MAE relative to fixed $p=2$")
ax.set_ylim(0, 1.6)
ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center")
fig.tight_layout(); fig.savefig(OUT / "fig4_forecast_mae.pdf"); plt.close(fig)
print("figures written to", OUT)
