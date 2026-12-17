"""Network log-ARCH(1) of Mattera & Otto (2023) applied to a cross-section of cryptocurrencies,
plus a regime-dependent extension in which the instantaneous spillover parameter differs between
calm and turbulent (high volatility-of-volatility) days.

Model (eq. 2.8 of the paper), with Y*_t = ln y_t^2 (n-vector):
    Y*_t = phi0 + rho * W Y*_t + Gamma Y*_{t-1} + u_t,      Gamma = diag(gamma_1..gamma_n)
Estimated by 2SLS (GMM with higher-order network lags W Y*_{t-1}, W^2 Y*_{t-1} as instruments
for the endogenous W Y*_t), node-specific intercepts and node-specific temporal ARCH effects.
One-step forecast of Y*_{T+1}: (I - rho W)^{-1} (phi0 + Gamma Y*_T)   (eq. 2.10).
"""
from __future__ import annotations

import numpy as np


def log_sq(returns: np.ndarray) -> np.ndarray:
    """ln y^2 with a per-asset floor on |y| (0.5% quantile of non-zero |y|) to avoid ln 0."""
    a = np.abs(returns)
    out = np.empty_like(a)
    for j in range(a.shape[1]):
        col = a[:, j]
        floor = np.quantile(col[col > 0], 0.005)
        out[:, j] = 2 * np.log(np.maximum(col, floor))
    return out


# ---------------------------------------------------------------- network weights
def dist_euclid(y: np.ndarray) -> np.ndarray:
    d = np.sqrt(((y[:, :, None] - y[:, None, :]) ** 2).sum(0))
    return d


def dist_corr(y: np.ndarray) -> np.ndarray:
    c = np.corrcoef(y.T)
    return np.sqrt(np.maximum(2 * (1 - c), 0))


def w_inverse(d: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore"):
        w = np.where(d > 0, 1 / d, 0.0)
    np.fill_diagonal(w, 0)
    return w / w.sum(1, keepdims=True)          # row-standardised


def w_knn(d: np.ndarray, k: int) -> np.ndarray:
    n = d.shape[0]
    w = np.zeros((n, n))
    for i in range(n):
        order = np.argsort(d[i] + np.where(np.arange(n) == i, np.inf, 0))
        w[i, order[:k]] = 1 / k
    return w


# ---------------------------------------------------------------- estimation
def _design(Ys: np.ndarray, W: np.ndarray, regime: np.ndarray | None):
    """Stack t = 1..T-1. Returns y, X (exog + endog last), Z (instruments)."""
    T, n = Ys.shape
    yt, yl = Ys[1:], Ys[:-1]
    Wy, Wyl, W2yl = yt @ W.T, yl @ W.T, yl @ (W @ W).T
    m = T - 1
    dummies = np.kron(np.ones((m, 1)), np.eye(n))                     # node intercepts
    lags = np.zeros((m * n, n))
    lags[np.arange(m * n), np.tile(np.arange(n), m)] = yl.ravel()     # node-specific gamma_i
    exog = np.hstack([dummies, lags])
    if regime is None:
        endog = Wy.reshape(-1, 1)
        inst = np.column_stack([Wyl.ravel(), W2yl.ravel()])
    else:
        r = np.repeat(regime[1:].astype(float), n)                    # regime known at t (lagged info)
        endog = np.column_stack([(1 - r) * Wy.ravel(), r * Wy.ravel()])
        inst = np.column_stack([(1 - r) * Wyl.ravel(), (1 - r) * W2yl.ravel(), r * Wyl.ravel(), r * W2yl.ravel()])
    X = np.hstack([exog, endog])
    Z = np.hstack([exog, inst])
    return yt.ravel(), X, Z, m, n


def fit(Ys: np.ndarray, W: np.ndarray | None, regime: np.ndarray | None = None, cluster_se: bool = False):
    """2SLS fit. W=None gives n independent log-ARCH(1) models (OLS)."""
    T, n = Ys.shape
    if W is None:
        phi0, gam = np.empty(n), np.empty(n)
        for j in range(n):
            x = np.column_stack([np.ones(T - 1), Ys[:-1, j]])
            b, *_ = np.linalg.lstsq(x, Ys[1:, j], rcond=None)
            phi0[j], gam[j] = b
        return dict(phi0=phi0, gamma=gam, rho=np.zeros(1))
    y, X, Z, m, n = _design(Ys, W, regime)
    ZtZ_inv = np.linalg.pinv(Z.T @ Z)
    PzX = Z @ (ZtZ_inv @ (Z.T @ X))
    A = np.linalg.pinv(PzX.T @ X)
    b = A @ (PzX.T @ y)
    out = dict(phi0=b[:n], gamma=b[n:2 * n], rho=b[2 * n:])
    if cluster_se:
        u = y - X @ b
        S = np.zeros((X.shape[1], X.shape[1]))
        g = PzX * u[:, None]
        for t in range(m):                                            # cluster by day
            s = g[t * n:(t + 1) * n].sum(0)
            S += np.outer(s, s)
        V = A @ S @ A
        out["rho_se"] = np.sqrt(np.diag(V)[2 * n:])
        out["rho_cov"] = V[2 * n:, 2 * n:]
    return out


def forecast(par: dict, W: np.ndarray | None, y_last: np.ndarray, regime_next: bool | None = None) -> np.ndarray:
    """One-step forecast of E[Y*_{T+1} | info at T]."""
    mu = par["phi0"] + par["gamma"] * y_last
    if W is None:
        return mu
    rho = par["rho"][0] if len(par["rho"]) == 1 else par["rho"][1 if regime_next else 0]
    return np.linalg.solve(np.eye(len(mu)) - rho * W, mu)
