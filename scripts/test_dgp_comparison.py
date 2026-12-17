from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pickle
import numpy as np
import pandas as pd
from src.models.state_analysis import (
    load_returns, compute_pstar_series, compute_acf, get_power_grid,
    fit_garch, generate_garch_surrogate, generate_regime_garch_surrogate,
)

RESULTS_DIR = Path("results")
ASSETS = ["BTC-USD", "ETH-USD", "SOL-USD"]
HORIZON = 7
MAX_LAG = 50
N_REPS = 10


def main():
    print("=" * 70)
    print("PHASE 7: DGP COMPARISON (THE KILLER EXPERIMENT)")
    print("=" * 70)
    print("Goal: Compare p* ACF from real data against 4 synthetic DGPs")
    print()

    power_grid = get_power_grid()
    all_results = {}

    for asset in ASSETS:
        print(f"\n{'='*70}")
        print(f"  {asset}")
        print(f"{'='*70}")

        returns, _ = load_returns(asset)
        n_obs = len(returns)
        print(f"  Loaded {n_obs} observations")

        # Real p*
        print(f"\n  Computing real p*...")
        pstar_real = compute_pstar_series(returns, power_grid, horizon=HORIZON, verbose=False)
        acf_real = compute_acf(pstar_real, MAX_LAG)
        print(f"    Real rho_1 = {acf_real[1]:.4f}")

        # Fit GARCH
        print(f"\n  Fitting GARCH(1,1)...")
        garch_params = fit_garch(returns)
        print(f"    omega={garch_params['omega']:.6f}, alpha={garch_params['alpha']:.4f}, beta={garch_params['beta']:.4f}")

        # DGP 1: IID Gaussian
        print(f"\n  [1/4] DGP: IID Gaussian ({N_REPS} reps)...")
        acf_gaussian = np.zeros((N_REPS, MAX_LAG + 1))
        for rep in range(N_REPS):
            surr = np.random.normal(returns.mean(), returns.std(), n_obs)
            pstar_s = compute_pstar_series(surr, power_grid, horizon=HORIZON, verbose=False)
            acf_gaussian[rep] = compute_acf(pstar_s, MAX_LAG)
            if (rep + 1) % 50 == 0:
                print(f"      rep {rep+1}/{N_REPS}")

        # DGP 2: Student-t
        print(f"\n  [2/4] DGP: Student-t (df=5, {N_REPS} reps)...")
        acf_tdist = np.zeros((N_REPS, MAX_LAG + 1))
        for rep in range(N_REPS):
            surr = np.random.standard_t(df=5, size=n_obs) * returns.std() + returns.mean()
            pstar_s = compute_pstar_series(surr, power_grid, horizon=HORIZON, verbose=False)
            acf_tdist[rep] = compute_acf(pstar_s, MAX_LAG)
            if (rep + 1) % 50 == 0:
                print(f"      rep {rep+1}/{N_REPS}")

        # DGP 3: GARCH(1,1)
        print(f"\n  [3/4] DGP: GARCH(1,1) ({N_REPS} reps)...")
        acf_garch = np.zeros((N_REPS, MAX_LAG + 1))
        for rep in range(N_REPS):
            surr = generate_garch_surrogate(garch_params, n_obs)
            pstar_s = compute_pstar_series(surr, power_grid, horizon=HORIZON, verbose=False)
            acf_garch[rep] = compute_acf(pstar_s, MAX_LAG)
            if (rep + 1) % 50 == 0:
                print(f"      rep {rep+1}/{N_REPS}")

        # DGP 4: Regime-switching GARCH
        print(f"\n  [4/4] DGP: Regime-switching GARCH ({N_REPS} reps)...")
        acf_regime = np.zeros((N_REPS, MAX_LAG + 1))
        for rep in range(N_REPS):
            surr = generate_regime_garch_surrogate(garch_params, n_obs)
            pstar_s = compute_pstar_series(surr, power_grid, horizon=HORIZON, verbose=False)
            acf_regime[rep] = compute_acf(pstar_s, MAX_LAG)
            if (rep + 1) % 50 == 0:
                print(f"      rep {rep+1}/{N_REPS}")

        # Summary
        dgps = {
            "IID Gaussian": acf_gaussian,
            "Student-t (df=5)": acf_tdist,
            "GARCH(1,1)": acf_garch,
            "Regime-switching": acf_regime,
        }

        print(f"\n  RESULTS for {asset}:")
        print(f"  {'DGP':<25s} {'rho_1 mean':>10s} {'rho_1 std':>10s} {'rho_1 q05':>10s} {'rho_1 q95':>10s}")
        print(f"  {'-'*25} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
        print(f"  {'REAL DATA':<25s} {acf_real[1]:>10.4f} {'':>10s} {'':>10s} {'':>10s}")

        for name, acf_matrix in dgps.items():
            rho1 = acf_matrix[:, 1]
            print(f"  {name:<25s} {rho1.mean():>10.4f} {rho1.std():>10.4f} "
                  f"{np.percentile(rho1, 5):>10.4f} {np.percentile(rho1, 95):>10.4f}")

        # Which DGP is closest to real?
        real_rho1 = acf_real[1]
        distances = {}
        for name, acf_matrix in dgps.items():
            distances[name] = abs(acf_matrix[:, 1].mean() - real_rho1)
        closest = min(distances, key=distances.get)
        print(f"\n  Closest DGP: {closest} (distance = {distances[closest]:.4f})")

        # Where does real sit in null distribution?
        for name, acf_matrix in dgps.items():
            rho1_null = acf_matrix[:, 1]
            pval = np.mean(rho1_null >= real_rho1)
            print(f"  P(DGP {name} rho_1 >= real) = {pval:.4f}")

        all_results[asset] = {
            "real_acf": acf_real,
            "dgps": {name: acf_matrix for name, acf_matrix in dgps.items()},
        }

    # Save
    with open(RESULTS_DIR / "dgp_comparison.pkl", "wb") as f:
        pickle.dump(all_results, f)

    # CSV summary
    rows = []
    for asset, data in all_results.items():
        rows.append({"asset": asset, "model": "REAL", "rho_1": data["real_acf"][1],
                      "rho_5": data["real_acf"][5], "rho_10": data["real_acf"][10]})
        for name, acf_matrix in data["dgps"].items():
            rows.append({"asset": asset, "model": name,
                          "rho_1": acf_matrix[:, 1].mean(),
                          "rho_5": acf_matrix[:, 5].mean(),
                          "rho_10": acf_matrix[:, 10].mean()})
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "dgp_comparison.csv", index=False)

    print(f"\n\nSaved: results/dgp_comparison.csv")
    print(f"Saved: results/dgp_comparison.pkl")
    print("=" * 70)


if __name__ == "__main__":
    main()
