"""Validity checks for the BTC horizon law p*(h) ~ 0.95*h^(-0.13).

1. Look-ahead: walk-forward p* trained up to t (original) vs only on targets fully observed by t.
2. Target choice: sqrt(sum r^2) (original) vs sum |r| vs Parkinson range volatility.
3. Out of sample: fit the law on dates before 2021, test it on 2021+ without refitting.
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import numpy as np
import pandas as pd
from src.models.state_analysis import get_power_grid
from src.optimization.walk_forward import compute_power_surface, find_pstar_from_surface

RESULTS_DIR = Path("results")
HORIZONS = [1, 3, 7, 14, 30]
LOOKBACK = 252
MIN_TRAIN = 504
DATE_STEP = 5
SPLIT = pd.Timestamp("2021-01-01")


def targets(df: pd.DataFrame, kind: str) -> dict[int, np.ndarray]:
    r = df["log_return"].to_numpy()
    if kind == "sqrt_sum_sq":
        x, f = r ** 2, np.sqrt
    elif kind == "sum_abs":
        x, f = np.abs(r), lambda v: v
    elif kind == "parkinson":
        x, f = np.log(df["high"] / df["low"]).to_numpy() ** 2 / (4 * np.log(2)), np.sqrt
    else:
        raise ValueError(kind)
    c = np.concatenate([[0.0], np.cumsum(x)])
    n = len(r)
    out = {}
    for h in HORIZONS:
        t = np.full(n, np.nan)
        t[: n - h] = f(c[h:n] - c[: n - h])  # target at s uses days s..s+h-1
        out[h] = t
    return out


def walk_forward(surface, tgt, grid, dates, leak_free: bool) -> pd.DataFrame:
    rows = []
    for t in dates:
        for h in HORIZONS:
            end = t - h + 1 if leak_free else t
            rows.append({"t": t, "h": h, "p_star": find_pstar_from_surface(surface, tgt[h], 0, end, grid, "mae")})
    return pd.DataFrame(rows)


def fit_law(d: pd.DataFrame) -> dict:
    b, la = np.polyfit(np.log(d.h), np.log(d.p_star), 1)
    means = d.groupby("h").p_star.mean()
    return {"a": float(np.exp(la)), "b": float(b), "mean_p_by_h": {int(k): float(v) for k, v in means.items()}}


def norm_mae(m: np.ndarray, r: np.ndarray) -> float:
    z = lambda v: (v - v.mean()) / v.std()
    return float(np.mean(np.abs(z(m) - z(r))))


def main():
    df = pd.read_parquet("data/processed/BTC_USD.parquet")
    r = df["log_return"].to_numpy()
    n = len(r)
    grid = get_power_grid()
    surface = compute_power_surface(r, grid, lookback=LOOKBACK)
    dates = list(range(MIN_TRAIN, n - max(HORIZONS), DATE_STEP))
    ts = df.index
    out = {"date_step": DATE_STEP, "n_dates": len(dates)}

    # 1 + 2: leak and target variants
    runs = {}
    for kind in ["sqrt_sum_sq", "sum_abs", "parkinson"]:
        tgt = targets(df, kind)
        for leak_free in ([False, True] if kind == "sqrt_sum_sq" else [True]):
            name = f"{kind}{'_leakfree' if leak_free else '_original'}"
            d = walk_forward(surface, tgt, grid, dates, leak_free)
            d["timestamp"] = ts[d.t]
            runs[name] = d
            out[name] = fit_law(d)
            print(name, json.dumps(out[name]), flush=True)

    # 3: out of sample, leak-free, original target
    d = runs["sqrt_sum_sq_leakfree"]
    ins, oos = d[d.timestamp < SPLIT], d[d.timestamp >= SPLIT]
    law_in = fit_law(ins)
    out["oos"] = {"split": str(SPLIT.date()), "law_fit_pre_split": law_in, "law_refit_post_split": fit_law(oos)}
    pred = law_in["a"] * oos.h.astype(float) ** law_in["b"]
    out["oos"]["pstar_mae_law_vs_post"] = float(np.abs(oos.p_star - pred).mean())
    out["oos"]["pstar_mae_const_pre_mean"] = float(np.abs(oos.p_star - ins.p_star.mean()).mean())

    # Forecast test on 2021+ days: law-implied p (fixed pre-2021) vs fixed powers
    tgt = targets(df, "sqrt_sum_sq")
    days = np.where((ts >= SPLIT) & (np.arange(n) >= LOOKBACK))[0]
    fc = []
    for h in HORIZONS:
        idx = days[days < n - h]
        realized = tgt[h][idx]
        cands = {"law": law_in["a"] * h ** law_in["b"], "p0.5": .5, "p1.0": 1., "p2.0": 2.}
        for name, p in cands.items():
            j = int(np.argmin(np.abs(grid - p)))
            m = surface[idx, j]
            fc.append({"h": h, "method": name, "p_used": float(grid[j]),
                       "norm_mae": norm_mae(m, realized), "corr": float(np.corrcoef(m, realized)[0, 1])})
    fc = pd.DataFrame(fc)
    out["oos"]["forecast"] = fc.to_dict(orient="records")
    print(fc.pivot(index="h", columns="method", values="norm_mae").round(4))

    RESULTS_DIR.mkdir(exist_ok=True)
    pd.concat([v.assign(variant=k) for k, v in runs.items()]).to_csv(RESULTS_DIR / "validity_checks_pstar.csv", index=False)
    (RESULTS_DIR / "validity_checks_summary.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "oos"} | {"oos": {k: v for k, v in out["oos"].items() if k != "forecast"}}, indent=1, default=float))


if __name__ == "__main__":
    main()
