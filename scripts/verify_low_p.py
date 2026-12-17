import sys
sys.path[:0] = ["scripts", "."]
import numpy as np
import pandas as pd
import pstar_v2 as v
from calibrate_law import losses, H

rng = np.random.default_rng(9)
data = {a: v.load(a) for a in v.ASSETS}
G = v.GRID
PS = [0.25, 0.5, 1.0, 2.0]
J = [int(np.abs(np.log(G) - np.log(p)).argmin()) for p in PS]
print("grid p used:", [round(float(G[j]), 3) for j in J])
BTC, ETH, SOL = data["BTC_USD"], data["ETH_USD"], data["SOL_USD"]


def common(use, start, end):
    out = None
    for d in use:
        x = d["idx"][d["valid"].to_numpy()]
        x = x[(x >= pd.Timestamp(start)) & (x < pd.Timestamp(end))]
        out = x if out is None else out.intersection(x)
    return out


def run(name, use, start, end, n_boot=500, block=30):
    dates = common(use, start, end)
    pos = [d["idx"].get_indexer(dates) for d in use]

    def L(sel):
        return np.mean([losses(d["S"][p[sel]][:, J], d["T"][:, p[sel]]) for d, p in zip(use, pos)], axis=0)

    # % difference in loss vs p=2, averaged over h = 1..30 (negative = lower loss than p=2)
    def rel(sel):
        x = L(sel)
        return 100 * (x[:, :3] / x[:, [3]] - 1)

    base = rel(np.arange(len(dates)))
    starts = np.arange(len(dates) - block + 1)
    boot = np.empty((n_boot, 3))
    for b in range(n_boot):
        s = rng.choice(starts, int(np.ceil(len(dates) / block)))
        sel = np.concatenate([np.arange(k, k + block) for k in s])[: len(dates)]
        boot[b] = rel(sel).mean(axis=0)
    txt = [f"p={p}: {base[:, i].mean():+.1f}% [{np.quantile(boot[:, i], .025):+.1f}, {np.quantile(boot[:, i], .975):+.1f}]"
           for i, p in enumerate(PS[:3])]
    print(f"{name:26s} n={len(dates):4d} | " + " | ".join(txt), flush=True)


print("\nLoss relative to p=2, mean over h=1..30, 95% block-bootstrap CI")
for args in [("pooled 2021-2026", [BTC, ETH, SOL], "2021-01-01", "2027-01-01"),
             ("pooled 2021-2023", [BTC, ETH, SOL], "2021-01-01", "2024-01-01"),
             ("pooled 2024-2026", [BTC, ETH, SOL], "2024-01-01", "2027-01-01"),
             ("BTC 2021-2026", [BTC], "2021-01-01", "2027-01-01"),
             ("ETH 2021-2026", [ETH], "2021-01-01", "2027-01-01"),
             ("SOL 2021-2026", [SOL], "2021-01-01", "2027-01-01"),
             ("BTC 2015-2026", [BTC], "2015-01-01", "2027-01-01"),
             ("BTC 2015-2020", [BTC], "2015-01-01", "2021-01-01")]:
    run(*args)

print("\nRegret vs each year's best p, 2021-2026 only, pooled 3 assets")
cands = {"published": 0.95 * H ** -0.13, **{f"p={c}": np.full(len(H), c) for c in [0.25, 0.5, 0.75, 1.0, 2.0]}}
res = {k: [] for k in cands}
for Y in range(2021, 2027):
    use = [BTC, ETH, SOL]
    dates = common(use, f"{Y}-01-01", f"{Y + 1}-01-01")
    L = np.mean([losses(d["S"][d["idx"].get_indexer(dates)], d["T"][:, d["idx"].get_indexer(dates)]) for d in use], axis=0)
    for k, p in cands.items():
        j = np.abs(np.log(G)[None, :] - np.log(p)[:, None]).argmin(axis=1)
        res[k].append((L[np.arange(len(H)), j] / L.min(axis=1) - 1).mean() * 100)
print({k: round(float(np.mean(x)), 2) for k, x in res.items()})
