"""Monte Carlo check of the BTC horizon law p*(h) ~ 0.95*h^(-0.13), h = 1..30.

Simulates return paths from simple DGPs, finds the full-sample p*(h) on each path
with the same pipeline as the real data, and compares against the fitted law and BTC.
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import numpy as np
import pandas as pd
from src.models.state_analysis import load_returns, get_power_grid, fit_garch, generate_garch_surrogate
from src.optimization.walk_forward import compute_power_surface, compute_realized_targets, find_pstar_from_surface

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
HORIZONS = list(range(1, 31))
N_REPS = 30
LOOKBACK = 252
MIN_TRAIN = 504
WF_STEP = 25
SEED = 7


def law(h):
    return 0.95 * np.asarray(h, float) ** (-0.13)


def pstar_curve(returns: np.ndarray, power_grid: np.ndarray) -> np.ndarray:
    # Same estimator as the law: expanding walk-forward p*(h), averaged over dates
    # (dates sampled every WF_STEP days to keep the Monte Carlo affordable).
    surface = compute_power_surface(returns, power_grid, lookback=LOOKBACK)
    targets = compute_realized_targets(returns, HORIZONS)
    n = len(returns)
    dates = range(MIN_TRAIN, n - max(HORIZONS), WF_STEP)
    return np.array([np.mean([find_pstar_from_surface(surface, targets[h], 0, t, power_grid, "mae") for t in dates])
                     for h in HORIZONS])


def fit_law(pstar: np.ndarray) -> tuple[float, float]:
    b, log_a = np.polyfit(np.log(HORIZONS), np.log(pstar), 1)
    return float(np.exp(log_a)), float(b)


def simulate(dgp: str, n: int, real: np.ndarray, garch: dict, rng: np.random.Generator) -> np.ndarray:
    mu, sd = real.mean(), real.std()
    if dgp == "iid_gaussian":
        return rng.normal(mu, sd, n)
    if dgp == "iid_student_t4":
        return mu + sd * rng.standard_t(4, n) / np.sqrt(2.0)
    if dgp == "garch_bootstrap":
        return generate_garch_surrogate(garch, n)
    if dgp == "iid_shuffle":
        return rng.permutation(real)
    raise ValueError(dgp)


def main():
    rng = np.random.default_rng(SEED)
    np.random.seed(SEED)
    power_grid = get_power_grid()
    returns, _ = load_returns("BTC-USD")
    n = len(returns)
    print(f"BTC observations: {n}")

    real = pstar_curve(returns, power_grid)
    a, b = fit_law(real)
    print(f"Real BTC full-sample fit: p*(h) = {a:.3f}*h^({b:.3f})")

    garch = fit_garch(returns)
    dgps = ["iid_gaussian", "iid_student_t4", "iid_shuffle", "garch_bootstrap"]
    rows, fits = [], []
    for dgp in dgps:
        curves = np.zeros((N_REPS, len(HORIZONS)))
        for r in range(N_REPS):
            curves[r] = pstar_curve(simulate(dgp, n, returns, garch, rng), power_grid)
            fa, fb = fit_law(curves[r])
            fits.append({"dgp": dgp, "rep": r, "a": fa, "b": fb})
        print(f"  {dgp}: mean b = {np.mean([f['b'] for f in fits if f['dgp'] == dgp]):.3f}")
        for j, h in enumerate(HORIZONS):
            c = curves[:, j]
            rows.append({"dgp": dgp, "h": h, "mean": c.mean(), "p05": np.quantile(c, .05),
                         "p95": np.quantile(c, .95), "law": law(h), "btc": real[j]})

    curve_df = pd.DataFrame(rows)
    fit_df = pd.DataFrame(fits)
    RESULTS_DIR.mkdir(exist_ok=True)
    curve_df.to_csv(RESULTS_DIR / "mc_horizon_law_curves.csv", index=False)
    fit_df.to_csv(RESULTS_DIR / "mc_horizon_law_fits.csv", index=False)

    summary = {"btc_fit": {"a": a, "b": b}, "n_reps": N_REPS, "horizons": [1, 30], "dgps": {}}
    for dgp, g in fit_df.groupby("dgp"):
        c = curve_df[curve_df.dgp == dgp]
        summary["dgps"][dgp] = {
            "a_mean": g.a.mean(), "b_mean": g.b.mean(), "b_p05": g.b.quantile(.05), "b_p95": g.b.quantile(.95),
            "share_b_le_btc": float((g.b <= b).mean()),
            "mae_vs_law": float(np.abs(c["mean"] - c["law"]).mean()),
            "btc_inside_band_pct": float(((c.btc >= c.p05) & (c.btc <= c.p95)).mean() * 100),
        }
    (RESULTS_DIR / "mc_horizon_law_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps(summary, indent=2, default=float))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIGURES_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for dgp in dgps:
        c = curve_df[curve_df.dgp == dgp]
        ax.plot(c.h, c["mean"], label=f"{dgp} (mean of {N_REPS})")
        ax.fill_between(c.h, c.p05, c.p95, alpha=.15)
    ax.plot(HORIZONS, real, "k-o", ms=3, label="BTC actual")
    ax.plot(HORIZONS, law(HORIZONS), "r--", lw=2, label="0.95·h^(-0.13)")
    ax.set_xlabel("horizon h (days)"); ax.set_ylabel("p*(h)")
    ax.set_title("Horizon law vs Monte Carlo DGPs (5–95% bands)")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(FIGURES_DIR / "mc_horizon_law.png", dpi=160)


if __name__ == "__main__":
    main()
