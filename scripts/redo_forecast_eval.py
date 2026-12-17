"""Corrected volatility-forecast comparison (Dec 2026).

What was wrong in the original evaluation (`src/models/adaptive_forecast.py`):
  * The forecast for every horizon h was the raw 1-day measure M_t(p), but the
    target was h-day realised volatility sqrt(sum of h squared returns). The
    forecast never grows with h, so at h >= 3 every method under-predicts by
    50-90% and MAE simply rewards the largest forecast. M_t(p) rises with p
    (power-mean inequality), so p = 2 "won" because it is the biggest number.
  * p* was chosen by z-scoring (scale-free), then plugged in without any scale,
    so a good p* still produced a forecast in the wrong units.
  * The p* training targets for the last h-1 days overlapped the forecast
    window (look-ahead in `find_pstar_from_surface`).

This script re-scores every method on the same dates, with each forecast put
into the target's units using only past data:

  A  scale:      f_t = beta_t * M_t(p),  log beta_t = mean(log RV_i - log M_i)
  B  log-linear: log f_t = a_t + b_t log M_t(p)

where the means / regressions use only pairs i with i + h <= t (target fully
observed at time t). p*-adaptive picks, at each t, the p whose calibrated
forecasts have had the lowest out-of-sample MAE so far. Standard baselines
(EWMA, HAR) are calibrated the same way.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "redo"
FIG = OUT / "figures"
ASSETS = ["BTC_USD", "ETH_USD", "SOL_USD"]
HORIZONS = [1, 3, 7, 14, 30]
GRID = np.array([0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65,
                 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20, 1.25,
                 1.30, 1.35, 1.40, 1.45, 1.50, 1.55, 1.60, 1.65, 1.70, 1.75, 1.80, 1.85,
                 1.90, 1.95, 2.00, 2.10, 2.20, 2.30, 2.40, 2.50, 2.60, 2.70, 2.80, 2.90, 3.00])
LOOKBACK = 252          # same window as the original study
EVAL_START = 756        # 252 to build M, then >= 504 days of calibration history
EPS = 1e-8


# ----------------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------------
def power_surface(r: np.ndarray, lookback: int = LOOKBACK) -> np.ndarray:
    n = len(r)
    M = np.full((n, len(GRID)), np.nan)
    for t in range(lookback, n):
        w = r[t - lookback:t]
        d = np.maximum(np.abs(w - w.mean()), 1e-300)
        M[t] = (d[:, None] ** GRID[None, :]).mean(axis=0) ** (1.0 / GRID)
    return M


def realised(r: np.ndarray, h: int) -> np.ndarray:
    n = len(r)
    rv = np.full(n, np.nan)
    c = np.concatenate([[0.0], np.cumsum(r ** 2)])
    idx = np.arange(n - h + 1)
    rv[idx] = np.sqrt(c[idx + h] - c[idx])
    return rv


def calibrate_scale(x: np.ndarray, y: np.ndarray, h: int) -> np.ndarray:
    """Forecast exp(log x + mean_{i<=t-h}(log y - log x)). x, y: (n,) or (n,k)."""
    lx, ly = np.log(np.maximum(x, EPS)), np.log(np.maximum(y, EPS))
    d = ly - lx if ly.ndim == lx.ndim else ly[:, None] - lx
    ok = np.isfinite(d)
    cs = np.cumsum(np.where(ok, d, 0.0), axis=0)
    cn = np.cumsum(ok, axis=0)
    n = len(x)
    out = np.full(x.shape, np.nan)
    for t in range(h, n):
        k = t - h  # last pair whose target is fully known at t
        if np.all(cn[k] > 50):
            out[t] = np.exp(lx[t] + cs[k] / cn[k])
    return out


def calibrate_ols(X: np.ndarray, y: np.ndarray, h: int) -> np.ndarray:
    """Expanding log-log OLS: log y = [1, log X] b, fitted on pairs i <= t-h."""
    n = len(y)
    Z = np.column_stack([np.ones(n), np.log(np.maximum(X, EPS))])
    ly = np.log(np.maximum(y, EPS))
    ok = np.isfinite(ly) & np.all(np.isfinite(Z), axis=1)
    Zc, yc = np.where(ok[:, None], Z, 0.0), np.where(ok, ly, 0.0)
    XtX = np.cumsum(Zc[:, :, None] * Zc[:, None, :], axis=0)
    Xty = np.cumsum(Zc * yc[:, None], axis=0)
    cnt = np.cumsum(ok)
    out = np.full(n, np.nan)
    for t in range(h, n):
        k = t - h
        if cnt[k] > 100 and np.all(np.isfinite(Z[t])):
            b = np.linalg.solve(XtX[k] + 1e-9 * np.eye(Z.shape[1]), Xty[k])
            out[t] = np.exp(Z[t] @ b)
    return out


def ewma_vol(r: np.ndarray, lam: float = 0.94) -> np.ndarray:
    v = np.full(len(r), np.nan)
    s = np.var(r[:30])
    for t in range(30, len(r)):
        v[t] = np.sqrt(s)                      # uses returns up to t-1 only
        s = lam * s + (1 - lam) * r[t] ** 2
    return v


def har_features(r: np.ndarray) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(r ** 2)])
    n = len(r)
    F = np.full((n, 3), np.nan)
    for j, L in enumerate([1, 5, 22]):
        t = np.arange(L, n)
        F[t, j] = np.sqrt((c[t] - c[t - L]) / L)   # returns t-L .. t-1
    return F


def dm_test(e1: np.ndarray, e2: np.ndarray, h: int) -> tuple[float, float]:
    """Diebold-Mariano on |e1| - |e2| with Newey-West variance (lag h)."""
    from scipy.stats import norm
    d = np.abs(e1) - np.abs(e2)
    d = d[np.isfinite(d)]
    T, m = len(d), d.mean()
    dc = d - m
    var = dc @ dc / T
    for L in range(1, h + 1):
        var += 2 * (1 - L / (h + 1)) * (dc[L:] @ dc[:-L]) / T
    stat = m / np.sqrt(var / T)
    return float(stat), float(2 * (1 - norm.cdf(abs(stat))))


def qlike(f: np.ndarray, y: np.ndarray) -> float:
    v, f2 = np.maximum(y, EPS) ** 2, np.maximum(f, EPS) ** 2
    return float(np.mean(v / f2 - np.log(v / f2) - 1))


# ----------------------------------------------------------------------------
def run_asset(name: str) -> tuple[list[dict], dict, list[dict]]:
    df = pd.read_parquet(ROOT / "data" / "processed" / f"{name}.parquet")
    r = df["log_return"].to_numpy(dtype=float)
    n = len(r)
    M = power_surface(r)
    ew = ewma_vol(r)
    har = har_features(r)
    i_p2 = int(np.argmin(np.abs(GRID - 2.0)))
    i_p1 = int(np.argmin(np.abs(GRID - 1.0)))

    # original saved p* (z-score method), if available, to re-score it calibrated
    wf_path = ROOT / "results" / f"{name}_expanding_wf.parquet"
    old_pstar = pd.read_parquet(wf_path) if wf_path.exists() else None

    rows, curves, bias = [], {}, []
    for h in HORIZONS:
        y = realised(r, h)
        fA = calibrate_scale(M, y, h)                       # (n, P) scale-calibrated
        # out-of-sample abs errors for each p, usable for p* selection only once known
        err = np.abs(fA - y[:, None])
        err_known = np.where(np.isfinite(err), err, 0.0)
        cerr = np.cumsum(err_known, axis=0)
        cn = np.cumsum(np.isfinite(err), axis=0)

        f = {}
        f["raw p=2 (original method)"] = M[:, i_p2]
        f["raw p=1 (original method)"] = M[:, i_p1]
        f["fixed p=2"] = fA[:, i_p2]
        f["fixed p=1"] = fA[:, i_p1]
        f["fixed p=0.5"] = fA[:, int(np.argmin(np.abs(GRID - 0.5)))]
        # p*-adaptive: lowest past out-of-sample MAE, using errors whose targets are known
        padapt = np.full(n, np.nan)
        pick = np.full(n, np.nan)
        for t in range(EVAL_START, n):
            k = t - h
            if k < 0 or np.any(cn[k] < 100):
                continue
            j = int(np.argmin(cerr[k] / cn[k]))
            pick[t], padapt[t] = GRID[j], fA[t, j]
        f["p*-adaptive (past MAE)"] = padapt
        if old_pstar is not None:
            o = old_pstar[old_pstar["horizon"] == h].set_index("time_index")["p_star"]
            po = np.full(n, np.nan)
            ti = o.index.to_numpy()
            ok = ti < n
            jj = np.abs(GRID[None, :] - o.to_numpy()[ok, None]).argmin(axis=1)
            po[ti[ok]] = fA[ti[ok], jj]
            f["p* original z-score, calibrated"] = po
        f["fixed p=2, log-linear"] = calibrate_ols(M[:, [i_p2]], y, h)
        f["EWMA 0.94"] = calibrate_scale(ew, y, h)
        f["HAR (1/5/22d)"] = calibrate_ols(har, y, h)
        f["HAR + p=1 measure"] = calibrate_ols(np.column_stack([har, M[:, i_p1]]), y, h)

        # common evaluation sample: every method defined
        mask = np.isfinite(y) & (np.arange(n) >= EVAL_START)
        for v in f.values():
            mask &= np.isfinite(v)
        for meth, v in f.items():
            e = v[mask] - y[mask]
            rows.append({"asset": name, "horizon": h, "method": meth, "n": int(mask.sum()),
                         "mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))),
                         "qlike": qlike(v[mask], y[mask]),
                         "corr": float(np.corrcoef(v[mask], y[mask])[0, 1]),
                         "mean_fc_over_rv": float(v[mask].mean() / y[mask].mean())})
        # MAE as a function of p (calibrated and raw), same sample
        curves[h] = {"p": GRID.tolist(),
                     "mae_calibrated": np.mean(np.abs(fA[mask] - y[mask, None]), axis=0).tolist(),
                     "mae_raw": np.mean(np.abs(M[mask] - y[mask, None]), axis=0).tolist(),
                     "pstar_mean": float(np.nanmean(pick[mask])),
                     "pstar_share_p_below_1": float(np.mean(pick[mask] < 1.0))}
        # DM tests
        for a, b in [("p*-adaptive (past MAE)", "fixed p=2"), ("fixed p=1", "fixed p=2"),
                     ("HAR (1/5/22d)", "fixed p=2"), ("HAR + p=1 measure", "HAR (1/5/22d)")]:
            s, p = dm_test(f[a][mask] - y[mask], f[b][mask] - y[mask], h)
            bias.append({"asset": name, "horizon": h, "a": a, "b": b, "dm_stat": s, "p_value": p,
                         "a_better": bool(s < 0)})
    return rows, curves, bias


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    all_rows, all_curves, all_dm = [], {}, []
    for a in ASSETS:
        print(f"{a} ...", flush=True)
        rows, curves, dm = run_asset(a)
        all_rows += rows
        all_dm += dm
        all_curves[a] = curves
    res = pd.DataFrame(all_rows)
    res.to_csv(OUT / "forecast_metrics_corrected.csv", index=False)
    pd.DataFrame(all_dm).to_csv(OUT / "dm_tests_corrected.csv", index=False)
    (OUT / "mae_by_power.json").write_text(json.dumps(all_curves, indent=1))
    print(res.pivot_table(index="method", columns=["asset", "horizon"], values="mae").round(4).to_string())
    print(pd.DataFrame(all_dm).round(4).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 5, figsize=(18, 6.5), sharex=True)
    c = all_curves["BTC_USD"]
    for j, h in enumerate(HORIZONS):
        g = c[h]
        for row, key, title in [(0, "mae_raw", "original (raw M, wrong units)"),
                                (1, "mae_calibrated", "corrected (calibrated)")]:
            ax = axes[row, j]
            ax.plot(g["p"], g[key], color="black")
            jmin = int(np.argmin(g[key]))
            ax.axvline(g["p"][jmin], color="red", ls="--", lw=1)
            ax.axvline(2.0, color="grey", ls=":", lw=1)
            ax.set_title(f"h={h}: {title}\nbest p={g['p'][jmin]:.2f}", fontsize=9)
            if j == 0:
                ax.set_ylabel("MAE")
            if row == 1:
                ax.set_xlabel("power p")
    fig.suptitle("BTC: forecast MAE against the power p (grey: p=2, red: best p)")
    fig.tight_layout()
    fig.savefig(FIG / "btc_mae_by_power_raw_vs_calibrated.png", dpi=130)

    fig, ax = plt.subplots(figsize=(7, 4))
    b = res[(res.asset == "BTC_USD") & res.method.isin(
        ["raw p=2 (original method)", "raw p=1 (original method)", "fixed p=2", "fixed p=1"])]
    for m, g in b.groupby("method"):
        ax.plot(g.horizon, g.mean_fc_over_rv, marker="o", label=m)
    ax.axhline(1, color="grey", ls=":")
    ax.set_xlabel("horizon h (days)")
    ax.set_ylabel("mean forecast / mean realised vol")
    ax.set_title("BTC: the original forecasts were in the wrong units")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "btc_forecast_bias_by_horizon.png", dpi=130)
    print("saved to", OUT)


if __name__ == "__main__":
    main()
