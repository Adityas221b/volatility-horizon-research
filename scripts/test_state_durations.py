from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pickle
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from src.models.state_analysis import (
    load_returns, compute_pstar_series, compute_transition_matrix,
    compute_expected_duration, get_power_grid,
)

RESULTS_DIR = Path("results")
ASSETS = ["BTC-USD", "ETH-USD", "SOL-USD"]
HORIZON = 7


def classify_quantile(pstar: np.ndarray, q: list[float]) -> np.ndarray:
    quantiles = np.nanquantile(pstar, q)
    states = np.full_like(pstar, np.nan)
    labels = list(range(len(q) + 1))
    for i in range(len(q) + 1):
        if i == 0:
            mask = pstar <= quantiles[0]
        elif i == len(q):
            mask = pstar > quantiles[-1]
        else:
            mask = (pstar > quantiles[i - 1]) & (pstar <= quantiles[i])
        states[mask] = labels[i]
    return states


def main():
    print("=" * 70)
    print("PHASE 2: STATE DURATIONS + TRANSITION MATRICES")
    print("=" * 70)

    power_grid = get_power_grid()
    all_results = {}

    for asset in ASSETS:
        print(f"\n{'='*70}")
        print(f"  {asset}")
        print(f"{'='*70}")

        returns, timestamps = load_returns(asset)
        pstar = compute_pstar_series(returns, power_grid, horizon=HORIZON, verbose=False)
        valid = ~np.isnan(pstar)
        pstar_valid = pstar[valid]
        print(f"  Valid p* observations: {len(pstar_valid)}")
        print(f"  p* stats: mean={pstar_valid.mean():.3f}, std={pstar_valid.std():.3f}, "
              f"min={pstar_valid.min():.3f}, max={pstar_valid.max():.3f}")

        asset_results = {"pstar": pstar_valid}

        # Method A: Quantile terciles
        print(f"\n  Method A: Quantile terciles")
        states_q = classify_quantile(pstar, [0.33, 0.67])
        valid_q = states_q[~np.isnan(states_q)]
        trans_q, labels_q = compute_transition_matrix(states_q)
        dur_q = compute_expected_duration(trans_q)
        print(f"    States: {labels_q}")
        print(f"    Transition matrix:\n    {trans_q}")
        print(f"    Expected durations: {dur_q}")
        asset_results["quantile_terciles"] = {"trans": trans_q, "dur": dur_q, "labels": labels_q}

        # Method B: k-means (k=2,3,4)
        for k in [2, 3, 4]:
            print(f"\n  Method B{k}: k-means (k={k})")
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            states_km = km.fit_predict(pstar_valid.reshape(-1, 1)).astype(float)
            trans_km, labels_km = compute_transition_matrix(states_km)
            dur_km = compute_expected_duration(trans_km)
            print(f"    Cluster centers: {km.cluster_centers_.flatten()}")
            print(f"    Transition matrix:\n    {trans_km}")
            print(f"    Expected durations: {dur_km}")
            asset_results[f"kmeans_{k}"] = {"trans": trans_km, "dur": dur_km, "centers": km.cluster_centers_.flatten()}

        # Method C: Gaussian Mixture (BIC)
        print(f"\n  Method C: Gaussian Mixture")
        bic_scores = {}
        for k in [2, 3, 4, 5]:
            gmm = GaussianMixture(n_components=k, random_state=42, n_init=5)
            gmm.fit(pstar_valid.reshape(-1, 1))
            bic_scores[k] = gmm.bic(pstar_valid.reshape(-1, 1))
        best_k = min(bic_scores, key=bic_scores.get)
        print(f"    BIC scores: {bic_scores}")
        print(f"    Best k = {best_k}")

        gmm_best = GaussianMixture(n_components=best_k, random_state=42, n_init=5)
        states_gmm = gmm_best.predict(pstar_valid.reshape(-1, 1)).astype(float)
        trans_gmm, labels_gmm = compute_transition_matrix(states_gmm)
        dur_gmm = compute_expected_duration(trans_gmm)
        print(f"    State means: {gmm_best.means_.flatten()}")
        print(f"    State vars: {gmm_best.covars_.flatten()}")
        print(f"    Transition matrix:\n    {trans_gmm}")
        print(f"    Expected durations: {dur_gmm}")
        asset_results["gmm"] = {
            "trans": trans_gmm, "dur": dur_gmm, "best_k": best_k,
            "means": gmm_best.means_.flatten(), "vars": gmm_best.covars_.flatten(),
        }

        # Compare with null distributions
        null_file = RESULTS_DIR / "null_distributions.pkl"
        if null_file.exists():
            print(f"\n  Comparing with null distributions...")
            with open(null_file, "rb") as f:
                null_data = pickle.load(f)
            if asset in null_data:
                for null_name, null_res in null_data[asset].items():
                    dur_null = []
                    for rep in range(len(null_res["null_acfs"])):
                        null_pstar = null_res["null_acfs"][rep]
                        null_states = classify_quantile(null_pstar, [0.33, 0.67])
                        null_trans, _ = compute_transition_matrix(null_states)
                        null_dur = compute_expected_duration(null_trans)
                        dur_null.append(null_dur.mean())
                    dur_null = np.array(dur_null)
                    real_dur = dur_q.mean()
                    pval = np.mean(dur_null >= real_dur)
                    print(f"    vs {null_name}: real_dur={real_dur:.2f}, null_dur={dur_null.mean():.2f}, p={pval:.4f}")

        all_results[asset] = asset_results

    with open(RESULTS_DIR / "state_duration_results.pkl", "wb") as f:
        pickle.dump(all_results, f)

    print(f"\n\nSaved: results/state_duration_results.pkl")
    print("=" * 70)


if __name__ == "__main__":
    main()
