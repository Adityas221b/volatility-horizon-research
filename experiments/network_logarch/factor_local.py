"""Preliminary test for the proposal: common market factor + local spillovers.

    Y*_t = phi0 + rho1 * U Y*_t + rho2 * L Y*_t + Gamma Y*_{t-1} + u_t
U = uniform network (every coin equally linked: the common market factor).
L = sparse k-NN network built on correlations of returns AFTER removing the first principal component
    (the market factor), i.e. local links that remain once the common component is taken out.
Endogenous U Y*_t, L Y*_t are instrumented by U Y*_{t-1}, L Y*_{t-1}, L^2 Y*_{t-1}, U L Y*_{t-1}.
Also: rolling one-step forecasts (window 1000) for uniform-only vs uniform+local.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from netlogarch import log_sq, w_knn

HERE = Path(__file__).resolve().parent
px = pd.read_parquet(HERE / "crypto_close.parquet").drop(columns=["ICP-USD"]).loc["2020-10-15":].dropna()
ret = np.log(px).diff().dropna()
coins = [c.replace("-USD", "").replace("7083", "") for c in ret.columns]
R = ret.to_numpy(); Ys = log_sq(R); T, n = Ys.shape
M = 1000
U = (np.ones((n, n)) - np.eye(n)) / (n - 1)


def local_network(r, k=3):
    z = (r - r.mean(0)) / r.std(0)
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    resid = z - np.outer(u[:, 0] * s[0], vt[0])                 # remove first principal component
    c = np.corrcoef(resid.T)
    d = np.sqrt(np.maximum(2 * (1 - c), 0))
    return w_knn(d, k), c


def fit2(Y, Ws, cluster=False):
    """2SLS with several instantaneous network terms."""
    yt, yl = Y[1:], Y[:-1]; m = len(yt)
    dummies = np.kron(np.ones((m, 1)), np.eye(n))
    lags = np.zeros((m * n, n)); lags[np.arange(m * n), np.tile(np.arange(n), m)] = yl.ravel()
    exog = np.hstack([dummies, lags])
    endog = np.column_stack([(yt @ W.T).ravel() for W in Ws])
    inst_mats = []
    for W in Ws:
        inst_mats += [W, W @ W]
    if len(Ws) == 2:
        inst_mats.append(Ws[0] @ Ws[1])
    inst = np.column_stack([(yl @ A.T).ravel() for A in inst_mats])
    X = np.hstack([exog, endog]); Z = np.hstack([exog, inst])
    PzX = Z @ (np.linalg.pinv(Z.T @ Z) @ (Z.T @ X))
    A = np.linalg.pinv(PzX.T @ X)
    b = A @ (PzX.T @ yt.ravel())
    out = dict(phi0=b[:n], gamma=b[n:2 * n], rho=b[2 * n:])
    if cluster:
        u = yt.ravel() - X @ b
        g = PzX * u[:, None]
        S = sum(np.outer(g[t * n:(t + 1) * n].sum(0), g[t * n:(t + 1) * n].sum(0)) for t in range(m))
        out["se"] = np.sqrt(np.diag(A @ S @ A))[2 * n:]
    return out


def fc(p, Ws, y_last):
    mu = p["phi0"] + p["gamma"] * y_last
    Arho = sum(r * W for r, W in zip(p["rho"], Ws))
    return np.linalg.solve(np.eye(n) - Arho, mu)


L, rc = local_network(R)
full_u = fit2(Ys, [U], cluster=True)
full_ul = fit2(Ys, [U, L], cluster=True)
print("uniform only: rho=%.3f (%.3f)" % (full_u["rho"][0], full_u["se"][0]))
print("uniform+local: rho1=%.3f (%.3f) rho2=%.3f (%.3f)" % (full_ul["rho"][0], full_ul["se"][0], full_ul["rho"][1], full_ul["se"][1]))
# strongest residual links
iu = np.triu_indices(n, 1)
top = sorted(zip(rc[iu], np.array(coins)[iu[0]], np.array(coins)[iu[1]]), reverse=True)[:8]
print("top residual correlations:", [(a, b, round(c, 2)) for c, a, b in top])

L0, _ = local_network(R[:M])
pu, pl, pb = (np.empty((T - M, n)) for _ in range(3))
for s, t in enumerate(range(M, T)):
    Yw = Ys[t - M:t]
    pu[s] = fc(fit2(Yw, [U]), [U], Yw[-1])
    pl[s] = fc(fit2(Yw, [U, L0]), [U, L0], Yw[-1])
    x = np.column_stack([np.ones(M - 1)])
    phi = np.array([np.polyfit(Yw[:-1, j], Yw[1:, j], 1) for j in range(n)])
    pb[s] = phi[:, 1] + phi[:, 0] * Yw[-1]
a = Ys[M:]


def dmz(e1, e2):
    d = np.abs(e1) - np.abs(e2); m_ = d.mean(); g0 = d.var(); g1 = np.mean((d[1:] - m_) * (d[:-1] - m_))
    return m_ / np.sqrt((g0 + 2 * g1) / len(d))


res = {k: dict(MAFE=float(np.abs(v - a).mean()), RMSFE=float(np.sqrt(((v - a) ** 2).mean())))
       for k, v in [("univariate", pb), ("uniform", pu), ("uniform+local", pl)]}
z = np.array([dmz(pl[:, j] - a[:, j], pu[:, j] - a[:, j]) for j in range(n)])
res["dm_local_vs_uniform"] = dict(better=int((z < -1.96).sum()), worse=int((z > 1.96).sum()))
res["full"] = dict(rho_uniform_only=float(full_u["rho"][0]), rho1=float(full_ul["rho"][0]), se1=float(full_ul["se"][0]),
                   rho2=float(full_ul["rho"][1]), se2=float(full_ul["se"][1]),
                   top_residual_pairs=[[a_, b_, float(round(c, 3))] for c, a_, b_ in top])
print(json.dumps(res, indent=1))
json.dump(res, open(HERE / "results" / "factor_local.json", "w"), indent=1)
np.save(HERE / "results" / "W_local.npy", L)
