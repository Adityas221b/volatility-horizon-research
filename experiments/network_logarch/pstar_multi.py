"""Is the horizon dependence of the optimal power BTC-specific?

Recomputes the walk-forward optimal power p*(t, h) for many assets with the same definition as the main
study (252-day power measure, z-scored MAE against future realised volatility, expanding window, minimum
504 days), but (i) with an h-day purge so that no training target overlaps the forecast date and (ii)
re-estimated every 21 days instead of daily. The horizon exponent b in mean p*(h) = a h^b gets a
moving-block-bootstrap 90% interval (blocks of 6 re-estimation dates = about 6 months).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"; OUT.mkdir(exist_ok=True)
GRID = np.r_[np.arange(0.10, 2.0001, 0.05), np.arange(2.1, 3.0001, 0.1)]
H = [1, 3, 7, 14, 30]
WIN, MIN_TRAIN, STEP = 252, 504, 21
rng = np.random.default_rng(0)

crypto = pd.read_parquet(HERE / "crypto_close.parquet")
extra = yf.download(["SPY", "GLD", "EURUSD=X"], start="2010-01-01", end="2026-10-12", progress=False, auto_adjust=True)["Close"]
btc_long = yf.download("BTC-USD", start="2014-09-01", end="2026-10-12", progress=False, auto_adjust=True)["Close"]
series = {c.replace("-USD", "").replace("7083", ""): crypto[c].dropna() for c in crypto.columns}
series["BTC (2014-)"] = btc_long.squeeze().dropna()
series.update({"S&P 500 (SPY)": extra["SPY"].dropna(), "Gold (GLD)": extra["GLD"].dropna(), "EUR/USD": extra["EURUSD=X"].dropna()})


def power_surface(r):
    T = len(r)
    M = np.full((T, len(GRID)), np.nan)
    for t in range(WIN, T):
        w = r[t - WIN:t]
        dev = np.maximum(np.abs(w - w.mean()), 1e-12)
        M[t] = (dev[:, None] ** GRID[None, :]).mean(0) ** (1 / GRID)
    return M


def pstar_path(r):
    T = len(r)
    M = power_surface(r)
    out = {}
    for h in H:
        rv = np.full(T, np.nan)
        csum = np.r_[0, np.cumsum(r ** 2)]
        rv[:T - h] = np.sqrt(csum[h:T] - csum[:T - h])[:T - h]
        vals = []
        for t in range(MIN_TRAIN, T - h, STEP):
            s = np.arange(WIN, t - h + 1)                  # purge: targets end before t
            Ms, rs = M[s], rv[s]
            Mz = (Ms - Ms.mean(0)) / Ms.std(0)
            rz = (rs - rs.mean()) / rs.std()
            vals.append(GRID[np.abs(Mz - rz[:, None]).mean(0).argmin()])
        out[h] = np.array(vals)
    L = min(len(v) for v in out.values())
    return np.column_stack([out[h][:L] for h in H])        # dates x horizons


def fit_b(means):
    b, la = np.polyfit(np.log(H), np.log(means), 1)
    pred = np.exp(la) * np.array(H, float) ** b
    r2 = 1 - ((means - pred) ** 2).sum() / ((means - means.mean()) ** 2).sum()
    return b, np.exp(la), r2


rows = []
for name, s in series.items():
    r = np.log(s).diff().dropna().to_numpy()
    if len(r) < MIN_TRAIN + 200:
        continue
    P = pstar_path(r)
    means = P.mean(0)
    b, a, r2 = fit_b(means)
    nb, blk = 1000, 6
    bs = []
    for _ in range(nb):
        starts = rng.integers(0, len(P) - blk + 1, int(np.ceil(len(P) / blk)))
        idx = np.concatenate([np.arange(s0, s0 + blk) for s0 in starts])[:len(P)]
        bs.append(fit_b(P[idx].mean(0))[0])
    lo, hi = np.quantile(bs, [0.05, 0.95])
    rows.append(dict(asset=name, n_days=len(r), n_dates=len(P), a=a, b=b, b_lo=lo, b_hi=hi, r2=r2,
                     **{f"mean_h{h}": m for h, m in zip(H, means)}))
    print(f"{name:14s} b={b:+.3f} [{lo:+.3f},{hi:+.3f}] R2={r2:.2f}", flush=True)
res = pd.DataFrame(rows)
res.to_csv(OUT / "pstar_multi_asset.csv", index=False)
print("share with b<0:", (res.b < 0).mean().round(2), " share with 90% CI below 0:", (res.b_hi < 0).mean().round(2))
