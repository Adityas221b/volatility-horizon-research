"""Pilot for the 'Navier-Stokes reading' of the network log-ARCH model.

Baseline (Mattera & Otto):  Y_t = phi + rho U Y_t + diag(gamma) Y_{t-1} + u_t      (U uniform network)
Rewritten with the random-walk Laplacian L = I - U:
    dY_t = -kappa L Y_t - Lambda (Y_{t-1} - mu) + eps_t,
    kappa = rho/(1-rho)  (diffusion, implicit in time),  Lambda = I - Gamma/(1-rho)  (linear drag).
Diagonal Gamma carries drag only. Transport (advection) needs a lagged, directed coupling, i.e. off-diagonal Gamma.

Extensions tested (all extra terms are lagged, hence predetermined -> no new endogeneity):
  T1 'advection'  : beta_out * Y_BTC,t-1 for every i != BTC   and   beta_in * mean_{j!=BTC} Y_j,t-1 for BTC
  T2 'nonlinear'  : T1 plus beta_out_stress * Y_BTC,t-1 * s_{t-1}, s = 1 if 21-day trailing market log-vol
                    is above the 67th percentile of the estimation window (known at t-1)
  C  'lag-common' : control, symmetric lagged common factor U Y_{t-1} (no direction), to check that T1 is
                    not just a lagged common factor
Full-sample 2SLS with day-clustered s.e., then rolling one-step forecasts (window M=1000) vs the baseline.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from netlogarch import log_sq

HERE = Path(__file__).resolve().parent
px = pd.read_parquet(HERE / "crypto_close.parquet").drop(columns=["ICP-USD"]).loc["2020-10-15":].dropna()
coins = [c.replace("-USD", "").replace("7083", "") for c in px.columns]
R = np.log(px).diff().dropna().to_numpy()
Y = log_sq(R)
T, n = Y.shape
b = coins.index("BTC")
M = 1000
U = (np.ones((n, n)) - np.eye(n)) / (n - 1)


def extras(Yl, kind, q=None):
    """Lagged extra regressors (list of m x n arrays) built only from Y_{t-1} (rows of Yl)."""
    m = len(Yl)
    out_ = np.zeros((m, n)); out_[:, np.arange(n) != b] = Yl[:, [b]]          # BTC -> others
    in_ = np.zeros((m, n)); in_[:, b] = np.delete(Yl, b, axis=1).mean(1)      # others -> BTC
    if kind == "base":
        return []
    if kind == "lagcommon":
        return [Yl @ U.T]
    if kind == "advection":
        return [out_, in_]
    if kind == "nonlinear":
        s = stress(Yl, q)
        return [out_, in_, out_ * s[:, None]]
    if kind == "nonlinear_sep":     # stress level shift and stress slope separated
        s = stress(Yl, q)
        dev = np.zeros((m, n)); dev[:, np.arange(n) != b] = Yl[:, [b]] - Yl[:, b].mean()
        return [out_, in_, np.repeat(s[:, None], n, 1), dev * s[:, None]]
    raise ValueError(kind)


def market_level(Yl):
    """21-day trailing mean of the cross-sectional mean log-vol, using rows up to and including each row."""
    mk = pd.Series(Yl.mean(1)).rolling(21, min_periods=5).mean().to_numpy()
    return np.nan_to_num(mk, nan=np.nanmean(mk))


def stress(Yl, q):
    return (market_level(Yl) > q).astype(float)


def fit(Yw, kind, cluster=False, q=None):
    yt, yl = Yw[1:], Yw[:-1]; m = len(yt)
    dummies = np.kron(np.ones((m, 1)), np.eye(n))
    lags = np.zeros((m * n, n)); lags[np.arange(m * n), np.tile(np.arange(n), m)] = yl.ravel()
    ex = extras(yl, kind, q)
    exog = np.hstack([dummies, lags] + [x.ravel()[:, None] for x in ex])
    endog = (yt @ U.T).ravel()[:, None]
    inst = np.column_stack([(yl @ U.T).ravel(), (yl @ (U @ U).T).ravel()] + [(x @ U.T).ravel() for x in ex])
    X = np.hstack([exog, endog]); Z = np.hstack([exog, inst])
    PzX = Z @ (np.linalg.pinv(Z.T @ Z) @ (Z.T @ X))
    A = np.linalg.pinv(PzX.T @ X)
    coef = A @ (PzX.T @ yt.ravel())
    k = len(ex)
    res = dict(phi=coef[:n], gamma=coef[n:2 * n], beta=coef[2 * n:2 * n + k], rho=coef[-1])
    if cluster:
        u = yt.ravel() - X @ coef
        g = PzX * u[:, None]
        S = sum(np.outer(g[t * n:(t + 1) * n].sum(0), g[t * n:(t + 1) * n].sum(0)) for t in range(m))
        se = np.sqrt(np.diag(A @ S @ A))
        res["se_beta"] = se[2 * n:2 * n + k]; res["se_rho"] = se[-1]
    return res


def forecast(p, kind, Yw, q=None):
    """One-step forecast of Y_{t+1} from window Yw (last row = Y_t)."""
    ex = extras(Yw, kind, q)               # row t of each extra uses Y_t -> regressor for t+1
    mu = p["phi"] + p["gamma"] * Yw[-1] + sum(bk * x[-1] for bk, x in zip(p["beta"], ex))
    return np.linalg.solve(np.eye(n) - p["rho"] * U, mu)


def dm(e1, e2):
    d = np.abs(e1) - np.abs(e2); mu = d.mean(); g0 = d.var(); g1 = np.mean((d[1:] - mu) * (d[:-1] - mu))
    return mu / np.sqrt((g0 + 2 * g1) / len(d))


kinds = ["base", "lagcommon", "advection", "nonlinear"]
out = {"coins": coins, "T": int(T), "n": int(n), "start": str(px.index[1].date()), "end": str(px.index[-1].date())}

# ---- full sample
q_full = np.quantile(market_level(Y[:-1]), 0.67)
full = {}
for k in kinds:
    p = fit(Y, k, cluster=True, q=q_full)
    full[k] = dict(rho=float(p["rho"]), se_rho=float(p["se_rho"]), gamma_mean=float(p["gamma"].mean()),
                   beta=[float(x) for x in p["beta"]], se_beta=[float(x) for x in p["se_beta"]])
    print(k, json.dumps(full[k]), flush=True)
out["full_sample"] = full

# implied Navier-Stokes-style coefficients for the baseline
rho, gam = full["base"]["rho"], full["base"]["gamma_mean"]
out["implied"] = dict(kappa=rho / (1 - rho), multiplier=1 / (1 - rho), drag=1 - gam / (1 - rho),
                      net_decay=1 - rho - gam)
print("implied", out["implied"], flush=True)

# ---- rolling one-step forecasts
preds = {k: np.empty((T - M, n)) for k in kinds}
for s_, t in enumerate(range(M, T)):
    Yw = Y[t - M:t]
    q = np.quantile(market_level(Yw[:-1]), 0.67)
    for k in kinds:
        preds[k][s_] = forecast(fit(Yw, k, q=q), k, Yw, q=q)
a = Y[M:]
oos = {}
for k in kinds:
    mafe = float(np.abs(preds[k] - a).mean())
    z = np.array([dm(preds[k][:, j] - a[:, j], preds["base"][:, j] - a[:, j]) for j in range(n)])
    oos[k] = dict(MAFE=mafe, vs_base_pct=100 * (mafe / float(np.abs(preds["base"] - a).mean()) - 1),
                  dm_better=int((z < -1.96).sum()), dm_worse=int((z > 1.96).sum()))
    print(k, oos[k], flush=True)
out["oos"] = oos
out["n_forecasts"] = int(T - M)
json.dump(out, open(HERE / "results" / "transport_pilot.json", "w"), indent=1)
