"""Crypto network log-ARCH experiment.

1. Full-sample network log-ARCH estimates for several network definitions (Mattera & Otto, 2023).
2. Rolling-window one-step forecasts (window 1000 days, daily re-estimation) vs independent log-ARCH(1),
   evaluated by RMSFE / MAFE on ln y^2 (as in the paper) and QLIKE on the variance scale, with per-coin
   Diebold-Mariano tests.
3. Regime extension: separate spillover parameters on calm vs turbulent days, where turbulence means
   high market volatility-of-volatility (known one day ahead). Wald test of rho_turbulent = rho_calm.
4. Time path of the spillover parameter from 250-day rolling estimates.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats

from netlogarch import log_sq, dist_euclid, dist_corr, w_inverse, w_knn, fit, forecast

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"; OUT.mkdir(exist_ok=True)
M = 1000                        # rolling estimation window (days)
VOV_Q = 0.67                    # turbulent = vol-of-vol above its 67th percentile in the window

px = pd.read_parquet(HERE / "crypto_close.parquet").drop(columns=["ICP-USD"])
px = px.loc["2020-10-15":].dropna()
ret = np.log(px).diff().dropna()
coins = [c.replace("-USD", "").replace("7083", "") for c in ret.columns]
R = ret.to_numpy()
Ys = log_sq(R)
T, n = Ys.shape
dates = ret.index
print(f"{n} coins, {T} days, {dates[0].date()} to {dates[-1].date()}")

# market turbulence: vol-of-vol of an equal-weight crypto index, lagged one day
idx = ret.mean(1)
sig = idx.rolling(21).std()
vov = sig.rolling(21).std().shift(1)
vov_np = vov.to_numpy()

def networks(Ytrain_ret, Ytrain_ls):
    dc = dist_corr(Ytrain_ret)
    return {"A1 Euclidean (inv. dist.)": w_inverse(dist_euclid(Ytrain_ret)),
            "A2 Correlation (inv. dist.)": w_inverse(dc),
            "B3 Correlation 3-NN": w_knn(dc, 3),
            "B5 Correlation 5-NN": w_knn(dc, 5)}

# ------------------------------------------------------------------ 1. full sample
valid = ~np.isnan(vov_np)
Wfull = networks(R, Ys)
full = {}
for name, W in Wfull.items():
    p = fit(Ys, W, cluster_se=True)
    full[name] = dict(rho=float(p["rho"][0]), se=float(p["rho_se"][0]), gamma_mean=float(p["gamma"].mean()))
# regime model on the part of the sample where vol-of-vol is defined
Yv, vv = Ys[valid], vov_np[valid]
reg = vv > np.quantile(vv, VOV_Q)
Wc = Wfull["A2 Correlation (inv. dist.)"]
pr = fit(Yv, Wc, regime=reg, cluster_se=True)
d = pr["rho"][1] - pr["rho"][0]
var_d = pr["rho_cov"][0, 0] + pr["rho_cov"][1, 1] - 2 * pr["rho_cov"][0, 1]
wald_z = d / np.sqrt(var_d)
regime_full = dict(rho_calm=float(pr["rho"][0]), se_calm=float(pr["rho_se"][0]),
                   rho_turbulent=float(pr["rho"][1]), se_turbulent=float(pr["rho_se"][1]),
                   diff=float(d), z=float(wald_z), p_one_sided=float(1 - stats.norm.cdf(wald_z)),
                   share_turbulent=float(reg.mean()))
print("full-sample:", json.dumps(full, indent=1)); print("regime:", regime_full)

# ------------------------------------------------------------------ 2. rolling forecasts
W0 = networks(R[:M], Ys[:M])                       # networks fixed from the first window (as in the paper)
models = ["Univariate log-ARCH"] + list(W0) + ["Regime network (A2)"]
pred = {k: np.full((T - M, n), np.nan) for k in models}
smear = {k: np.full((T - M, n), np.nan) for k in models}
rho_path_fc = []
for s, t in enumerate(range(M, T)):
    Yw = Ys[t - M:t]
    for k in models:
        if k == "Univariate log-ARCH":
            p = fit(Yw, None); f = forecast(p, None, Yw[-1]); W = None
        elif k == "Regime network (A2)":
            vw = vov_np[t - M:t]
            okw = ~np.isnan(vw)
            thr = np.quantile(vw[okw], VOV_Q)
            W = W0["A2 Correlation (inv. dist.)"]
            p = fit(Yw[okw], W, regime=(vw[okw] > thr))
            f = forecast(p, W, Yw[-1], regime_next=bool(vov_np[t] > thr))
        else:
            W = W0[k]; p = fit(Yw, W); f = forecast(p, W, Yw[-1])
        pred[k][s] = f
        # in-sample residuals for the smearing estimate of E ln eps^2 (variance-scale forecasts)
        if W is None:
            fitted = p["phi0"] + p["gamma"] * Yw[:-1]
        else:
            rho = p["rho"][0] if len(p["rho"]) == 1 else p["rho"][0]
            fitted = np.linalg.solve(np.eye(n) - rho * W, (p["phi0"] + p["gamma"] * Yw[:-1]).T).T
        smear[k][s] = np.log(np.mean(np.exp(Yw[1:] - fitted), 0))
    if s % 200 == 0:
        print(f"  step {s}/{T - M}", flush=True)

actual = Ys[M:]
y2 = np.exp(actual)
rows, dm_rows = [], []
for k in models:
    e = pred[k] - actual
    h = np.exp(pred[k] + smear[k])                 # variance forecast
    ql = y2 / h - np.log(y2 / h) - 1
    rows.append(dict(model=k, RMSFE=np.sqrt(np.mean(e ** 2)), MAFE=np.mean(np.abs(e)), QLIKE=np.mean(ql)))
base_e = pred["Univariate log-ARCH"] - actual

def dm(d):
    d = d - 0
    nT = len(d); mean = d.mean()
    g0 = np.var(d); g1 = np.mean((d[1:] - mean) * (d[:-1] - mean))
    se = np.sqrt((g0 + 2 * g1) / nT)
    return mean / se

for k in models[1:]:
    e = pred[k] - actual
    for loss, g in [("abs", np.abs), ("sq", np.square)]:
        z = np.array([dm(g(e[:, j]) - g(base_e[:, j])) for j in range(n)])
        dm_rows.append(dict(model=k, loss=loss, better_sig=int((z < -1.96).sum()), worse_sig=int((z > 1.96).sum()),
                            mean_z=float(z.mean())))
acc = pd.DataFrame(rows)
for c in ["RMSFE", "MAFE", "QLIKE"]:
    acc[c + "_rel"] = acc[c] / acc.loc[0, c]
acc.to_csv(OUT / "forecast_accuracy.csv", index=False)
pd.DataFrame(dm_rows).to_csv(OUT / "dm_tests.csv", index=False)
print(acc.round(4).to_string()); print(pd.DataFrame(dm_rows).to_string())

# per-coin MAFE gain of the best static network
best = acc.iloc[1:5].sort_values("MAFE").model.iloc[0]
gain = 1 - np.abs(pred[best] - actual).mean(0) / np.abs(base_e).mean(0)
pd.DataFrame({"coin": coins, "mafe_gain": gain}).to_csv(OUT / "per_coin_gain.csv", index=False)
# gain over time, calm vs turbulent forecast days
turb_days = vov_np[M:] > np.nanquantile(vov_np[:M], VOV_Q)
le = np.abs(pred[best] - actual).mean(1); lb = np.abs(base_e).mean(1)
by_regime = dict(best=best, gain_calm=float(1 - le[~turb_days].mean() / lb[~turb_days].mean()),
                 gain_turbulent=float(1 - le[turb_days].mean() / lb[turb_days].mean()),
                 n_calm=int((~turb_days).sum()), n_turb=int(turb_days.sum()))
print("gain by regime:", by_regime)
pd.DataFrame({"date": dates[M:], "loss_net": le, "loss_uni": lb, "turbulent": turb_days}).to_csv(OUT / "daily_losses.csv", index=False)

# ------------------------------------------------------------------ 4. rolling spillover path
L, step = 250, 5
path = []
for t in range(L, T + 1, step):
    p = fit(Ys[t - L:t], Wc, cluster_se=True)
    rr = R[t - L:t]; c = np.corrcoef(rr.T); avgc = c[np.triu_indices(n, 1)].mean()
    path.append(dict(date=dates[t - 1], rho=p["rho"][0], se=p["rho_se"][0],
                     vov=np.nanmean(vov_np[t - L:t]), avg_corr=avgc, index_vol=float(np.std(idx.to_numpy()[t - L:t]))))
path = pd.DataFrame(path)
path.to_csv(OUT / "rho_path.csv", index=False)
cor = dict(rho_vs_vov=float(stats.spearmanr(path.rho, path.vov)[0]),
           rho_vs_avgcorr=float(stats.spearmanr(path.rho, path.avg_corr)[0]),
           rho_vs_indexvol=float(stats.spearmanr(path.rho, path.index_vol)[0]))
print("rho path correlations:", cor)
json.dump(dict(n=n, T=T, start=str(dates[0].date()), end=str(dates[-1].date()), M=M, coins=coins,
               full_sample=full, regime_full=regime_full, by_regime=by_regime, rho_path_corr=cor),
          open(OUT / "summary.json", "w"), indent=1)
np.savez(OUT / "weights.npz", **{k.split()[0]: v for k, v in W0.items()}, coins=np.array(coins))
