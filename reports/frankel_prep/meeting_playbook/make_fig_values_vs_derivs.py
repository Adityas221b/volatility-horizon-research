"""Synthetic illustration for the meeting playbook (not real market data).

Narrow, round Gaussians placed at every quote reproduce noisy quotes almost
exactly, yet the surface's second-derivative quantity (Durrleman g) breaks.
Fewer, wider Gaussians fit within the noise and keep g positive.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAU = 0.1  # maturity in years, only used to report errors in vol points


def svi(k, a=0.02, b=0.08, rho=0.1, m=0.0, s=0.12):
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + s ** 2))


def basis(k, centres, width):
    cols = [np.ones_like(k), k, k ** 2]
    cols += [np.exp(-0.5 * ((k - c) / width) ** 2) for c in centres]
    return np.column_stack(cols)


def durrleman(k, w):
    w1 = np.gradient(w, k)
    w2 = np.gradient(w1, k)
    return (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2


rng = np.random.default_rng(7)
kq = np.linspace(-0.8, 0.8, 25)                              # quotes
wq = svi(kq) * (1 + 0.01 * rng.standard_normal(kq.size))     # ~1% quote noise
kk = np.linspace(-0.8, 0.8, 3201)


def fit(centres, width, ridge=1e-10):
    A = basis(kq, centres, width)
    coef = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ wq)
    return basis(kk, centres, width) @ coef, A @ coef


def iv_err(wfit_q):
    return 100 * np.sqrt(np.mean((np.sqrt(wfit_q / TAU) - np.sqrt(wq / TAU)) ** 2))


w_true = svi(kk)
w_narrow, wq_narrow = fit(kq, 0.045)                      # 25 narrow Gaussians
w_wide, wq_wide = fit(np.linspace(-0.6, 0.6, 4), 0.35)    # 4 wide Gaussians
g_true, g_narrow, g_wide = (durrleman(kk, w) for w in (w_true, w_narrow, w_wide))

stats = {
    "narrow": (iv_err(wq_narrow), g_narrow.min(), np.mean(g_narrow < 0)),
    "wide": (iv_err(wq_wide), g_wide.min(), np.mean(g_wide < 0)),
}
for name, (e, gmin, share) in stats.items():
    print(f"{name}: IV error vs quotes {e:.2f} vol pts, min g {gmin:.2f}, share g<0 {share:.3f}")

plt.rcParams.update({"font.size": 8.5, "font.family": "serif"})
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
ax[0].plot(kk, w_true, "k-", lw=1.3, label="true slice")
ax[0].plot(kk, w_narrow, color="#c0392b", lw=1.0, label="25 narrow Gaussians")
ax[0].plot(kk, w_wide, color="#1f5fbf", lw=1.1, ls="--", label="4 wide Gaussians")
ax[0].plot(kq, wq, "o", ms=2.6, color="0.25", label="noisy quotes")
ax[0].set_xlabel("log-moneyness $k$")
ax[0].set_ylabel("total variance $w(k)$")
ax[0].set_title("Values: both fits look fine")
ax[0].legend(frameon=False, fontsize=6.8)
ax[1].axhline(0, color="0.5", lw=0.8)
ax[1].plot(kk, g_true, "k-", lw=1.3, label="true")
ax[1].plot(kk, g_narrow, color="#c0392b", lw=0.9, label="25 narrow")
ax[1].plot(kk, g_wide, color="#1f5fbf", lw=1.1, ls="--", label="4 wide")
ax[1].fill_between(kk, g_narrow, 0, where=g_narrow < 0, color="#c0392b", alpha=0.3,
                   label="$g<0$ (butterfly arbitrage)")
ax[1].set_ylim(-3, 4)
ax[1].set_xlabel("log-moneyness $k$")
ax[1].set_ylabel("Durrleman $g(k)$")
ax[1].set_title("Second derivative: narrow fit breaks")
ax[1].legend(frameon=False, fontsize=6.8, loc="upper right")
fig.tight_layout()
fig.savefig("fig_values_vs_derivs.pdf")
