"""Adaptive power vs fixed p = 2 at every horizon h = 1..30, plus pooled tests.

Uses the corrected (unit-calibrated, no look-ahead) forecasts from
`redo_forecast_eval.py`.

Per horizon: Diebold-Mariano on absolute errors (Newey-West, lag h).
Pooled: for each date t, average the loss differential |e_adapt| - |e_p2|
across horizons (and assets), after dividing each horizon's differential by
that horizon's mean |e_p2| so long horizons do not dominate. The averaged
series is tested with a Diebold-Mariano / Newey-West test, lag 30 (the
longest overlap between targets).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from redo_forecast_eval import (EVAL_START, GRID, OUT, ROOT, calibrate_scale, dm_test,  # noqa: E402
                                power_surface, realised)

ASSETS = ["BTC_USD", "ETH_USD", "SOL_USD"]
HS = list(range(1, 31))
I_P2 = int(np.argmin(np.abs(GRID - 2.0)))
I_P1 = int(np.argmin(np.abs(GRID - 1.0)))


def nw_mean_test(d: np.ndarray, lag: int) -> tuple[float, float, float]:
    d = d[np.isfinite(d)]
    T, m = len(d), d.mean()
    dc = d - m
    var = dc @ dc / T
    for L in range(1, lag + 1):
        var += 2 * (1 - L / (lag + 1)) * (dc[L:] @ dc[:-L]) / T
    stat = m / np.sqrt(var / T)
    return float(m), float(stat), float(2 * (1 - norm.cdf(abs(stat))))


def adaptive(fA: np.ndarray, y: np.ndarray, h: int) -> np.ndarray:
    err = np.abs(fA - y[:, None])
    cerr = np.cumsum(np.where(np.isfinite(err), err, 0.0), axis=0)
    cn = np.cumsum(np.isfinite(err), axis=0)
    out = np.full(len(y), np.nan)
    for t in range(EVAL_START, len(y)):
        k = t - h
        if k >= 0 and np.all(cn[k] >= 100):
            out[t] = fA[t, int(np.argmin(cerr[k] / cn[k]))]
    return out


def main() -> None:
    rows = []
    rel = {}  # (asset, comparison) -> DataFrame indexed by date, one column per h
    for a in ASSETS:
        df = pd.read_parquet(ROOT / "data" / "processed" / f"{a}.parquet")
        r = df["log_return"].to_numpy(dtype=float)
        dates = df.index
        M = power_surface(r)
        cols_ad, cols_p1 = {}, {}
        for h in HS:
            y = realised(r, h)
            fA = calibrate_scale(M, y, h)
            f_ad, f_p2, f_p1 = adaptive(fA, y, h), fA[:, I_P2], fA[:, I_P1]
            m = np.isfinite(y) & np.isfinite(f_ad) & np.isfinite(f_p2) & np.isfinite(f_p1)
            e_ad, e_p2, e_p1 = f_ad - y, f_p2 - y, f_p1 - y
            s, p = dm_test(e_ad[m], e_p2[m], h)
            s1, p1 = dm_test(e_p1[m], e_p2[m], h)
            mae_ad, mae_p2, mae_p1 = (float(np.mean(np.abs(e[m]))) for e in (e_ad, e_p2, e_p1))
            rows.append({"asset": a, "horizon": h, "n": int(m.sum()),
                         "mae_adaptive": mae_ad, "mae_p2": mae_p2, "mae_p1": mae_p1,
                         "adaptive_vs_p2_pct": 100 * (mae_ad / mae_p2 - 1),
                         "dm_adaptive_vs_p2": s, "p_adaptive_vs_p2": p,
                         "dm_p1_vs_p2": s1, "p_p1_vs_p2": p1})
            scale = np.mean(np.abs(e_p2[m]))
            d_ad = np.where(m, (np.abs(e_ad) - np.abs(e_p2)) / scale, np.nan)
            d_p1 = np.where(m, (np.abs(e_p1) - np.abs(e_p2)) / scale, np.nan)
            cols_ad[h], cols_p1[h] = pd.Series(d_ad, index=dates), pd.Series(d_p1, index=dates)
        rel[(a, "adaptive")] = pd.DataFrame(cols_ad)
        rel[(a, "p1")] = pd.DataFrame(cols_p1)
        print(a, "done", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "adaptive_vs_p2_h1_30.csv", index=False)

    pooled = []
    for comp in ["adaptive", "p1"]:
        for a in ASSETS:
            D = rel[(a, comp)].dropna()           # dates where all 30 horizons are scored
            m, s, p = nw_mean_test(D.mean(axis=1).to_numpy(), lag=30)
            pooled.append({"comparison": comp, "scope": a, "dates": len(D),
                           "mean_rel_diff_pct": 100 * m, "stat": s, "p_value": p})
        # all assets: average over horizons, then over the assets present on each date
        per_asset = [rel[(a, comp)].dropna().mean(axis=1).rename(a) for a in ASSETS]
        allD = pd.concat(per_asset, axis=1)
        series = allD.mean(axis=1, skipna=True).dropna()
        m, s, p = nw_mean_test(series.to_numpy(), lag=30)
        pooled.append({"comparison": comp, "scope": "all three", "dates": len(series),
                       "mean_rel_diff_pct": 100 * m, "stat": s, "p_value": p})
        # same, only on dates where all three assets are scored (equal weights)
        common = allD.dropna()
        m, s, p = nw_mean_test(common.mean(axis=1).to_numpy(), lag=30)
        pooled.append({"comparison": comp, "scope": "all three, common dates", "dates": len(common),
                       "mean_rel_diff_pct": 100 * m, "stat": s, "p_value": p})
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(OUT / "pooled_tests_h1_30.csv", index=False)

    # summary printout
    for a, g in res.groupby("asset"):
        better = (g.mae_adaptive < g.mae_p2).sum()
        sig_b = ((g.p_adaptive_vs_p2 < 0.05) & (g.dm_adaptive_vs_p2 < 0)).sum()
        sig_w = ((g.p_adaptive_vs_p2 < 0.05) & (g.dm_adaptive_vs_p2 > 0)).sum()
        worse_h = g.loc[g.mae_adaptive >= g.mae_p2, "horizon"].tolist()
        print(f"{a}: adaptive lower MAE at {better}/30 horizons; significantly better {sig_b}, "
              f"significantly worse {sig_w}; p=2 lower at h={worse_h}")
    print(res[["asset", "horizon", "adaptive_vs_p2_pct", "p_adaptive_vs_p2"]]
          .pivot(index="horizon", columns="asset").round(3).to_string())
    print(pooled.round(4).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for a, g in res.groupby("asset"):
        line, = ax.plot(g.horizon, g.adaptive_vs_p2_pct, marker="o", ms=3, label=a.replace("_", "-"))
        sig = g[g.p_adaptive_vs_p2 < 0.05]
        ax.scatter(sig.horizon, sig.adaptive_vs_p2_pct, s=60, facecolors="none",
                   edgecolors=line.get_color())
    ax.axhline(0, color="grey", ls=":")
    ax.set_xlabel("horizon h (days)")
    ax.set_ylabel("MAE change vs p = 2 (%)\nbelow 0: adaptive is better")
    ax.set_title("Adaptive power vs p = 2 at every horizon (circles: DM p < 0.05)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "figures" / "adaptive_vs_p2_by_horizon.png", dpi=130)
    print("saved")


if __name__ == "__main__":
    main()
