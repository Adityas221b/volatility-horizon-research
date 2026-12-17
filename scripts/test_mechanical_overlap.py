from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from src.models.state_analysis import (
    load_returns, compute_pstar_series, compute_acf, get_power_grid,
)
from src.optimization.walk_forward import (
    compute_power_surface, compute_realized_targets, find_pstar_from_surface,
)

RESULTS_DIR = Path("results")
ASSETS = ["BTC-USD", "ETH-USD", "SOL-USD"]
HORIZON = 7
MAX_LAG = 50


def compute_pstar_nonoverlapping(
    returns: np.ndarray, power_grid: np.ndarray, block_size: int, horizon: int = 7,
) -> np.ndarray:
    n = len(returns)
    pstars = np.full(n, np.nan)
    lookback = min(252, block_size // 2)

    for start in range(0, n, block_size):
        end = min(start + block_size, n)
        block = returns[start:end]
        if len(block) < lookback + 50:
            continue

        surface = compute_power_surface(block, power_grid, lookback=lookback)
        realized = compute_realized_targets(block, [horizon])
        rv = realized[horizon]

        for t in range(lookback + 10, len(block) - horizon):
            p = find_pstar_from_surface(surface, rv, 0, t, power_grid, "mae")
            pstars[start + t] = p

    return pstars


def main():
    print("=" * 70)
    print("PHASE 1A: MECHANICAL OVERLAP TEST")
    print("=" * 70)
    print("Goal: Separate genuine persistence from estimation artifact")
    print("Methods: Expanding | Rolling(252/504/756) | Non-overlapping(100/200/504)")
    print()

    power_grid = get_power_grid()
    all_results = []

    for asset in ASSETS:
        print(f"\n{'='*70}")
        print(f"  {asset}")
        print(f"{'='*70}")

        returns, timestamps = load_returns(asset)
        print(f"  Loaded {len(returns)} observations")

        # 1. Expanding window (recompute to ensure consistency)
        print(f"\n  [1/5] Expanding window p*...")
        pstar_exp = compute_pstar_series(returns, power_grid, horizon=HORIZON, expanding=True)
        acf_exp = compute_acf(pstar_exp, MAX_LAG)
        rho1_exp = acf_exp[1]
        print(f"    rho_1 = {rho1_exp:.4f}")

        # 2. Rolling windows
        acf_rolling = {}
        for w in [252, 504, 756]:
            print(f"\n  [2/5] Rolling-{w} window p*...")
            pstar_r = compute_pstar_series(
                returns, power_grid, horizon=HORIZON, expanding=False,
                train_window=w, min_train=w,
            )
            acf_r = compute_acf(pstar_r, MAX_LAG)
            acf_rolling[w] = acf_r
            print(f"    rho_1 = {acf_r[1]:.4f}")

        # 3. Non-overlapping windows
        acf_nonoverlap = {}
        for block_size in [100, 200, 504]:
            print(f"\n  [3/5] Non-overlapping blocks (size={block_size})...")
            pstar_no = compute_pstar_nonoverlapping(returns, power_grid, block_size, HORIZON)
            acf_no = compute_acf(pstar_no, MAX_LAG)
            acf_nonoverlap[block_size] = acf_no
            print(f"    rho_1 = {acf_no[1]:.4f}")

        # 4. Collect results
        methods = [
            ("expanding", acf_exp),
            ("rolling_252", acf_rolling[252]),
            ("rolling_504", acf_rolling[504]),
            ("rolling_756", acf_rolling[756]),
            ("nonoverlap_100", acf_nonoverlap[100]),
            ("nonoverlap_200", acf_nonoverlap[200]),
            ("nonoverlap_504", acf_nonoverlap[504]),
        ]

        for method_name, acf_vals in methods:
            row = {"asset": asset, "method": method_name}
            for lag in [1, 5, 10, 20, 50]:
                row[f"acf_{lag}"] = acf_vals[lag] if lag < len(acf_vals) else np.nan
            all_results.append(row)

        # 5. Print summary
        print(f"\n  {'Method':<25s} {'rho_1':>8s} {'rho_5':>8s} {'rho_10':>8s} {'rho_20':>8s} {'rho_50':>8s}")
        print(f"  {'-'*25} {'-'*8} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
        for method_name, acf_vals in methods:
            print(f"  {method_name:<25s} {acf_vals[1]:>8.4f} {acf_vals[5]:>8.4f} "
                  f"{acf_vals[10]:>8.4f} {acf_vals[20]:>8.4f} {acf_vals[50]:>8.4f}")

        # 6. Key comparison
        print(f"\n  KEY COMPARISON:")
        print(f"    Expanding rho_1:        {acf_exp[1]:.4f}")
        print(f"    Rolling-504 rho_1:      {acf_rolling[504][1]:.4f}")
        print(f"    Non-overlap-504 rho_1:  {acf_nonoverlap[504][1]:.4f}")
        collapse = acf_exp[1] - acf_nonoverlap[504][1]
        print(f"    Collapse (exp - nonoverlap): {collapse:.4f}")
        if collapse < 0.1:
            print(f"    -> Persistence is GENUINE (survives removing overlap)")
        elif collapse < 0.3:
            print(f"    -> PARTLY mechanical overlap, partly genuine")
        else:
            print(f"    -> LARGELY mechanical overlap artifact")

    # Save results
    df = pd.DataFrame(all_results)
    df.to_csv(RESULTS_DIR / "mechanical_overlap_results.csv", index=False)
    print(f"\n\nSaved: results/mechanical_overlap_results.csv")
    print("=" * 70)


if __name__ == "__main__":
    main()
