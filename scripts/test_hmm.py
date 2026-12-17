from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pickle
import numpy as np
import pandas as pd
from src.models.state_analysis import (
    load_returns, compute_pstar_series, compute_transition_matrix,
    compute_expected_duration, characterize_states, get_power_grid,
)

RESULTS_DIR = Path("results")
ASSETS = ["BTC-USD", "ETH-USD", "SOL-USD"]
HORIZON = 7


def main():
    print("=" * 70)
    print("PHASE 5-6: STATE-SPACE + HMM")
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

        asset_results = {}

        # State-Space (Local Level via statsmodels)
        print(f"\n  [1/2] State-Space (Local Level Model)")
        try:
            from statsmodels.tsa.statespace.structural import UnobservedComponents
            model = UnobservedComponents(pstar_valid, "local level")
            result = model.fit(disp=False)
            print(f"    Log-likelihood: {result.llf:.2f}")
            print(f"    AIC: {result.aic:.2f}")
            print(f"    BIC: {result.bic:.2f}")

            # Extract state
            state = result.level.smoothed
            if hasattr(state, "values"):
                state = state.values
            state = state.flatten()

            phi_approx = np.corrcoef(state[1:], state[:-1])[0, 1]
            print(f"    Estimated state persistence (phi): {phi_approx:.4f}")
            print(f"    State std: {np.std(state):.4f}")
            print(f"    Observation std: {np.std(pstar_valid - state):.4f}")

            asset_results["statespace"] = {
                "llf": result.llf, "aic": result.aic, "bic": result.bic,
                "phi": phi_approx, "state_std": np.std(state),
                "obs_std": np.std(pstar_valid - state),
                "state": state,
            }
        except Exception as e:
            print(f"    Error: {e}")

        # HMM (hmmlearn)
        print(f"\n  [2/2] Hidden Markov Model")
        try:
            from hmmlearn.hmm import GaussianHMM

            X = pstar_valid.reshape(-1, 1)

            bic_scores = {}
            models = {}
            for k in [2, 3, 4]:
                hmm = GaussianHMM(
                    n_components=k, covariance_type="full",
                    n_iter=200, random_state=42, tol=1e-4,
                )
                hmm.fit(X)
                score = hmm.score(X)
                n_params = k * k + k * 2  # transmat + means + covars
                bic = -2 * score + n_params * np.log(len(X))
                bic_scores[k] = bic
                models[k] = hmm
                print(f"    k={k}: log-lik={score:.2f}, BIC={bic:.2f}")

            best_k = min(bic_scores, key=bic_scores.get)
            best_hmm = models[best_k]
            states = best_hmm.predict(X)

            print(f"\n    Best k = {best_k}")
            print(f"    State means: {best_hmm.means_.flatten()}")
            print(f"    State vars: {best_hmm.covars_.flatten()}")
            print(f"    Transition matrix:\n    {best_hmm.transmat_}")

            dur = compute_expected_duration(best_hmm.transmat_)
            print(f"    Expected durations: {dur}")

            # Characterize states
            ticker = asset.replace("-", "_")
            features = pd.read_parquet(f"data/processed/{ticker}_features.parquet")
            features = features.iloc[:len(pstar)]
            features_valid = features[valid]
            state_chars = characterize_states(pstar_valid, features_valid, states)
            print(f"\n    State characteristics:")
            print(state_chars.to_string(index=False))

            asset_results["hmm"] = {
                "best_k": best_k, "bic": bic_scores,
                "means": best_hmm.means_.flatten(),
                "vars": best_hmm.covars_.flatten(),
                "transmat": best_hmm.transmat_,
                "durations": dur,
                "states": states,
                "state_chars": state_chars,
            }
        except ImportError:
            print("    hmmlearn not installed. Install: pip install hmmlearn")
        except Exception as e:
            print(f"    Error: {e}")

        all_results[asset] = asset_results

    with open(RESULTS_DIR / "hmm_results.pkl", "wb") as f:
        pickle.dump(all_results, f)

    print(f"\n\nSaved: results/hmm_results.pkl")
    print("=" * 70)


if __name__ == "__main__":
    main()
