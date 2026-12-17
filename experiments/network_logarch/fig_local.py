"""Figure N8: common-factor vs local spillovers and the local (residual-correlation) network."""
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.manifold import MDS

warnings.filterwarnings("ignore")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
res = json.load(open("results/factor_local.json"))
L = np.load("results/W_local.npy")
px = pd.read_parquet("crypto_close.parquet").drop(columns=["ICP-USD"]).loc["2020-10-15":].dropna()
r = np.log(px).diff().dropna().to_numpy()
coins = [c.replace("-USD", "").replace("7083", "") for c in px.columns]
z = (r - r.mean(0)) / r.std(0)
u, s, vt = np.linalg.svd(z, full_matrices=False)
resid = z - np.outer(u[:, 0] * s[0], vt[0])
c = np.corrcoef(resid.T)
D = np.sqrt(np.maximum(2 * (1 - c), 0))
pos = MDS(n_components=2, dissimilarity="precomputed", random_state=3, normalized_stress="auto").fit_transform(D)

fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.9), gridspec_kw=dict(width_ratios=[1, 2.2]))
f = res["full"]
a1.bar([0, 1], [f["rho1"], f["rho2"]], yerr=[1.96 * f["se1"], 1.96 * f["se2"]],
       color=["#0072B2", "#D55E00"], capsize=4, width=0.55)
a1.set_xticks([0, 1]); a1.set_xticklabels(["Common\nmarket factor", "Local\nspillovers"])
a1.set_ylabel(r"Instantaneous spillover $\hat\rho$")
a1.set_title("Two-network log-ARCH (95% CI)", fontsize=9)

groups = {"Payments": ["XRP", "XLM"], "DeFi": ["AAVE", "UNI"], "Proof-of-work": ["BCH", "LTC", "ETC"], "Interoperability": ["ATOM", "DOT"]}
gcol = {"Payments": "#009E73", "DeFi": "#CC79A7", "Proof-of-work": "#E69F00", "Interoperability": "#56B4E9"}
col = ["#999999"] * len(coins)
for g, mem in groups.items():
    for x in mem:
        col[coins.index(x)] = gcol[g]
for i in range(len(coins)):
    for j in np.nonzero(L[i])[0]:
        a2.plot(*zip(pos[i], pos[j]), color="#bbbbbb", lw=0.4 + 2.5 * max(c[i, j], 0), zorder=1)
a2.scatter(pos[:, 0], pos[:, 1], s=70, c=col, zorder=3, edgecolor="white")
for i, cn in enumerate(coins):
    a2.text(pos[i, 0], pos[i, 1] + 0.035, cn, ha="center", fontsize=7.5)
for g, cc in gcol.items():
    a2.scatter([], [], c=cc, s=40, label=g)
a2.legend(frameon=False, fontsize=7.5, loc="lower left")
a2.set_xticks([]); a2.set_yticks([])
for sp in a2.spines.values():
    sp.set_visible(False)
a2.set_title("Local network after removing the market factor (3-NN; line width = residual correlation)", fontsize=8.5)
fig.tight_layout()
fig.savefig("figures/N8_local_spillovers.pdf")
fig.savefig(r"C:/Users/ADITYA SINGH/Downloads/Otto_attachments/Fig6_local_spillovers.png", dpi=200)
print("ok")
