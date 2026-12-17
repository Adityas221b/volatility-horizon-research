"""Otto's suggestion (13 Oct): pre-whiten log-returns before the network log-ARCH.

Variants of the return series fed into Y* = ln y^2:
  raw   : log-returns as before (baseline, reproduces factor_local.py)
  ar1   : per-coin AR(1) residuals (removes own serial correlation in the mean)
  var1  : VAR(1) residuals (removes own and cross lead-lag in the mean)
  pc1   : AR(1) residuals with the first principal component removed (idiosyncratic returns)
Filters are estimated on the first M days only, so the forecasts use no future information.
For each variant: full-sample rho (uniform) and rho1/rho2 (uniform + local), clustered s.e.,
and rolling one-step forecasts (window M) for independent / uniform / uniform+local.
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

from netlogarch import log_sq
from netlogarch import w_knn

HERE = Path(__file__).resolve().parent
px = pd.read_parquet(HERE / "crypto_close.parquet").drop(columns=["ICP-USD"]).loc["2020-10-15":].dropna()
R = np.log(px).diff().dropna().to_numpy()
T, n = R.shape
M = 1000
U = (np.ones((n, n)) - np.eye(n)) / (n - 1)


# --- copied from factor_local.py (importing it would rerun that experiment)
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


def dmz(e1, e2):
    d = np.abs(e1) - np.abs(e2); m_ = d.mean(); g0 = d.var(); g1 = np.mean((d[1:] - m_) * (d[:-1] - m_))
    return m_ / np.sqrt((g0 + 2 * g1) / len(d))




def ar1(r, fit_to=M):
    out = np.empty((len(r) - 1, r.shape[1]))
    for j in range(r.shape[1]):
        b = np.polyfit(r[:fit_to - 1, j], r[1:fit_to, j], 1)
        out[:, j] = r[1:, j] - np.polyval(b, r[:-1, j])
    return out


def var1(r, fit_to=M):
    x = np.column_stack([np.ones(fit_to - 1), r[:fit_to - 1]])
    B, *_ = np.linalg.lstsq(x, r[1:fit_to], rcond=None)
    return r[1:] - np.column_stack([np.ones(len(r) - 1), r[:-1]]) @ B


def pc1(r, fit_to=M):
    e = ar1(r, fit_to)
    s = e[:fit_to].std(0)
    z = e / s
    _, _, vt = np.linalg.svd(z[:fit_to] - z[:fit_to].mean(0), full_matrices=False)
    v = vt[0]
    return (z - np.outer(z @ v, v)) * s


variants = {"raw": R, "ar1": ar1(R), "var1": var1(R), "pc1": pc1(R)}
out = {}
for name, r in variants.items():
    Ys = log_sq(r); Tn = len(Ys)
    L, _ = local_network(r)
    fu = fit2(Ys, [U], cluster=True); ful = fit2(Ys, [U, L], cluster=True)
    L0, _ = local_network(r[:M])
    pb, pu, pl = (np.empty((Tn - M, n)) for _ in range(3))
    for s, t in enumerate(range(M, Tn)):
        Yw = Ys[t - M:t]
        pu[s] = fc(fit2(Yw, [U]), [U], Yw[-1])
        pl[s] = fc(fit2(Yw, [U, L0]), [U, L0], Yw[-1])
        phi = np.array([np.polyfit(Yw[:-1, j], Yw[1:, j], 1) for j in range(n)])
        pb[s] = phi[:, 1] + phi[:, 0] * Yw[-1]
    a = Ys[M:]
    mafe = {k: float(np.abs(v - a).mean()) for k, v in [("indep", pb), ("uniform", pu), ("uniform+local", pl)]}
    z_u = np.array([dmz(pu[:, j] - a[:, j], pb[:, j] - a[:, j]) for j in range(n)])
    z_l = np.array([dmz(pl[:, j] - a[:, j], pu[:, j] - a[:, j]) for j in range(n)])
    pc1_share = float(np.linalg.eigvalsh(np.corrcoef(r.T))[-1] / n)
    out[name] = dict(pc1_share=pc1_share,
                     rho_uniform=float(fu["rho"][0]), se_uniform=float(fu["se"][0]),
                     rho1=float(ful["rho"][0]), se1=float(ful["se"][0]),
                     rho2=float(ful["rho"][1]), se2=float(ful["se"][1]),
                     MAFE=mafe,
                     uniform_vs_indep_pct=100 * (mafe["uniform"] / mafe["indep"] - 1),
                     local_vs_uniform_pct=100 * (mafe["uniform+local"] / mafe["uniform"] - 1),
                     dm_uniform_vs_indep=dict(better=int((z_u < -1.96).sum()), worse=int((z_u > 1.96).sum())),
                     dm_local_vs_uniform=dict(better=int((z_l < -1.96).sum()), worse=int((z_l > 1.96).sum())))
    print(name, json.dumps(out[name]), flush=True)
json.dump(out, open(HERE / "results" / "prewhiten.json", "w"), indent=1)
