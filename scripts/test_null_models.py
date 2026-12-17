from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pickle
import numpy as np
import pandas as pd
from src.models.state_analysis import (
    load_returns, compute_pstar_series, compute_acf, get_power_grid,
    block_permute, fit_garch, generate_garch_surrogate,
)

RESULTS_DIR = Path("results")
ASSETS = ["BTC-USD", "ETH-USD", "SOL-USD"]
HORIZON = 7
MAX_LAG = 50
N_REPS = 20


def run_null_test(
    returns: np.ndarray, power_grid: np.ndarray, null_type: str,
    n_reps: int = N_REPS, **kwargs,
) -> dict:
    real_pstar = compute_pstar_series(returns, power_grid, horizon=HORIZON, verbose=False)
    real_acf = compute_acf(real_pstar, MAX_LAG)

    null_acfs = np.zeros((n_reps, MAX_LAG + 1))

    for rep in range(n_reps):
        if null_type == "iid":
            surr = np.random.permutation(returns)
        elif null_type == "block":
            block_size = kwargs.get("block_size", 50)
            surr = block_permute(returns, block_size)
        elif null_type == "garch":
            garch_params = kwargs.get("garch_params")
            if garch_params is None:
                garch_params = fit_garch(returns)
            surr = generate_garch_surrogate(garch_params, len(returns))
        else:
            raise ValueError(f"Unknown null type: {null_type}")

        pstar_null = compute_pstar_series(surr, power_grid, horizon=HORIZON, verbose=False)
        null_acfs[rep] = compute_acf(pstar_null, MAX_LAG)

        if (rep + 1) % 50 == 0:
            print(f"      [{null_type}] rep {rep+1}/{n_reps}", flush=True)

    rho1_real = real_acf[1]
    rho1_null = null_acfs[:, 1]
    p_value = np.mean(rho1_null >= rho1_real)
    ep = rho1_real - rho1_null.mean()

    return {
        "real_acf": real_acf,
        "null_acfs": null_acfs,
        "rho1_real": rho1_real,
        "rho1_null_mean": rho1_null.mean(),
        "rho1_null_std": rho1_null.std(),
        "rho1_null_q05": np.percentile(rho1_null, 5),
        "rho1_null_q95": np.percentile(rho1_null, 95),
        "p_value": p_value,
        "excess_persistence": ep,
    }


def main():
    print("=" * 70)
    print("PHASE 1B-1D: NULL MODEL TESTS")
    print("=" * 70)
    print(f"Reps per null: {N_REPS}")
    print()

    power_grid = get_power_grid()
    all_results = []
    null_distributions = {}

    for asset in ASSETS:
        print(f"\n{'='*70}")
        print(f"  {asset}")
        print(f"{'='*70}")

        returns, _ = load_returns(asset)
        print(f"  Loaded {len(returns)} observations")

        # Null A: IID permutation
        print(f"\n  [1/4] Null A: IID permutation ({N_REPS} reps)...")
        res_iid = run_null_test(returns, power_grid, "iid", n_reps=N_REPS)
        print(f"    Real rho_1: {res_iid['rho1_real']:.4f}")
        print(f"    Null  rho_1: {res_iid['rho1_null_mean']:.4f} ± {res_iid['rho1_null_std']:.4f}")
        print(f"    EP = {res_iid['excess_persistence']:.4f}, p-value = {res_iid['p_value']:.4f}")

        # Null B: Block permutation (block_size = 50)
        print(f"\n  [2/4] Null B: Block permutation (block=50, {N_REPS} reps)...")
        res_block = run_null_test(returns, power_grid, "block", n_reps=N_REPS, block_size=50)
        print(f"    Real rho_1: {res_block['rho1_real']:.4f}")
        print(f"    Null  rho_1: {res_block['rho1_null_mean']:.4f} ± {res_block['rho1_null_std']:.4f}")
        print(f"    EP = {res_block['excess_persistence']:.4f}, p-value = {res_block['p_value']:.4f}")

        # Null C: GARCH surrogate
        print(f"\n  [3/4] Null C: GARCH surrogate ({N_REPS} reps)...")
        garch_params = fit_garch(returns)
        print(f"    GARCH params: omega={garch_params['omega']:.6f}, "
              f"alpha={garch_params['alpha']:.4f}, beta={garch_params['beta']:.4f}")
        res_garch = run_null_test(returns, power_grid, "garch", n_reps=N_REPS, garch_params=garch_params)
        print(f"    Real rho_1: {res_garch['rho1_real']:.4f}")
        print(f"    Null  rho_1: {res_garch['rho1_null_mean']:.4f} ± {res_garch['rho1_null_std']:.4f}")
        print(f"    EP = {res_garch['excess_persistence']:.4f}, p-value = {res_garch['p_value']:.4f}")

        # Null B variants: different block sizes
        block_results = {}
        for bs in [50]:
            print(f"\n  [4/4] Null B variant: block={bs} ({N_REPS} reps)...")
            res = run_null_test(returns, power_grid, "block", n_reps=N_REPS, block_size=bs)
            block_results[bs] = res
            print(f"    Null  rho_1: {res['rho1_null_mean']:.4f}, EP={res['excess_persistence']:.4f}")

        # Collect all results
        for null_name, res in [("iid", res_iid), ("block_50", res_block),
                                ("garch", res_garch)]:
            for lag in [1, 5, 10, 20, 50]:
                all_results.append({
                    "asset": asset,
                    "null_model": null_name,
                    "lag": lag,
                    "real_acf": res["real_acf"][lag],
                    "null_mean": res["null_acfs"][:, lag].mean(),
                    "null_std": res["null_acfs"][:, lag].std(),
                })

        for bs, res in block_results.items():
            for lag in [1, 5, 10, 20, 50]:
                all_results.append({
                    "asset": asset,
                    "null_model": f"block_{bs}",
                    "lag": lag,
                    "real_acf": res["real_acf"][lag],
                    "null_mean": res["null_acfs"][:, lag].mean(),
                    "null_std": res["null_acfs"][:, lag].std(),
                })

        null_distributions[asset] = {
            "iid": res_iid,
            "block_50": res_block,
            "garch": res_garch,
        }

        # Summary table
        print(f"\n  SUMMARY for {asset}:")
        print(f"  {'Null Model':<20s} {'Real rho_1':>10s} {'Null mean':>10s} {'EP':>8s} {'p-value':>8s}")
        print(f"  {'-'*20} {'-'*10} {'-'*10} {'-'*8} {'-'*8}")
        for name, res in [("IID", res_iid), ("Block(50)", res_block), ("GARCH", res_garch)]:
            print(f"  {name:<20s} {res['rho1_real']:>10.4f} {res['rho1_null_mean']:>10.4f} "
                  f"{res['excess_persistence']:>8.4f} {res['p_value']:>8.4f}")

    # Save
    pd.DataFrame(all_results).to_csv(RESULTS_DIR / "null_model_results.csv", index=False)
    with open(RESULTS_DIR / "null_distributions.pkl", "wb") as f:
        pickle.dump(null_distributions, f)

    print(f"\n\nSaved: results/null_model_results.csv")
    print(f"Saved: results/null_distributions.pkl")
    print("=" * 70)


if __name__ == "__main__":
    main()
