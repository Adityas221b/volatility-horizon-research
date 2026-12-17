from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.linalg import lstsq
from typing import Optional


def fit_ols_with_robust_se(
    X: np.ndarray,
    y: np.ndarray,
) -> dict:
    n, k = X.shape
    X_with_const = np.column_stack([np.ones(n), X])
    coefs, _, _, _ = lstsq(X_with_const, y, rcond=None)
    y_hat = X_with_const @ coefs
    residuals = y - y_hat
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k - 1) if n > k + 1 else np.nan
    mse = ss_res / (n - k - 1) if n > k + 1 else np.nan
    try:
        cov_matrix = mse * np.linalg.inv(X_with_const.T @ X_with_const)
        se = np.sqrt(np.diag(cov_matrix))
        t_stats = coefs / se
        from scipy import stats
        p_values = 2 * (1 - stats.t.cdf(np.abs(t_stats), df=n - k - 1))
    except np.linalg.LinAlgError:
        se = np.full(k + 1, np.nan)
        t_stats = np.full(k + 1, np.nan)
        p_values = np.full(k + 1, np.nan)

    feature_names = ["intercept"] + [f"x{i}" for i in range(k)]
    return {
        "coefficients": dict(zip(feature_names, coefs)),
        "std_errors": dict(zip(feature_names, se)),
        "t_stats": dict(zip(feature_names, t_stats)),
        "p_values": dict(zip(feature_names, p_values)),
        "r_squared": r2,
        "adj_r_squared": adj_r2,
        "n_obs": n,
        "residuals": residuals,
    }


def build_design_matrix(
    df: pd.DataFrame,
    horizon_col: str = "horizon",
    vol_col: str = "garman_klass_vol_21",
    kurt_col: str = "kurtosis_21",
    dd_col: str = "current_drawdown",
    regime_col: str | None = None,
    include_interactions: bool = True,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    log_vol = np.log(df[vol_col].clip(lower=1e-6)).values
    kurt = df[kurt_col].fillna(0).values
    dd = df[dd_col].fillna(0).values
    h = df[horizon_col].values.astype(float)
    inv_h = 1.0 / h
    h_logvol = h * log_vol

    columns = [inv_h, log_vol, kurt, dd]
    names = ["1/h", "log_vol", "kurtosis", "drawdown"]

    if include_interactions:
        columns.append(h_logvol)
        names.append("h*log_vol")

    if regime_col and regime_col in df.columns:
        regime = df[regime_col].values
        for r_name in ["LOW", "HIGH"]:
            indicator = (regime == r_name).astype(float)
            columns.append(indicator)
            names.append(f"regime_{r_name}")

    X = np.column_stack(columns)
    valid = ~np.any(np.isnan(X), axis=1) & ~np.isnan(df["p_star"].values)
    return X[valid], names, valid


def fit_pstar_equation(
    df: pd.DataFrame,
    asset: str | None = None,
    include_interactions: bool = True,
    regime_col: str | None = None,
) -> dict:
    if asset is not None:
        df = df[df["asset"] == asset].copy()

    X, feature_names, valid = build_design_matrix(
        df, include_interactions=include_interactions, regime_col=regime_col,
    )
    y = df["p_star"].values[valid]

    result = fit_ols_with_robust_se(X, y)
    result["feature_names"] = feature_names
    result["asset"] = asset
    result["formula"] = _build_formula_string(feature_names, result["coefficients"])

    X_with_const = np.column_stack([np.ones(len(X)), X])
    result["y_pred"] = X_with_const @ np.array([result["coefficients"]["intercept"]] +
                                                [result["coefficients"][f"x{i}"]
                                                 for i in range(X.shape[1])])
    result["y_actual"] = y
    return result


def fit_pstar_equation_per_horizon(
    df: pd.DataFrame,
    asset: str | None = None,
) -> dict[int, dict]:
    results = {}
    for h in sorted(df["horizon"].unique()):
        sub = df[df["horizon"] == h].copy()
        if len(sub) < 50:
            continue
        X, feature_names, valid = build_design_matrix(
            sub, include_interactions=False,
        )
        y = sub["p_star"].values[valid]
        result = fit_ols_with_robust_se(X, y)
        result["feature_names"] = feature_names
        result["horizon"] = h
        result["asset"] = asset
        results[int(h)] = result
    return results


def predict_pstar_from_equation(
    df: pd.DataFrame,
    coefficients: dict,
    feature_names: list[str],
) -> np.ndarray:
    X, names, valid = build_design_matrix(df, include_interactions="h*log_vol" in feature_names)
    name_to_idx = {n: i for i, n in enumerate(names)}

    coefs = np.zeros(X.shape[1])
    for name in feature_names:
        if name in name_to_idx and name in coefficients:
            coefs[name_to_idx[name]] = coefficients[name]

    intercept = coefficients.get("intercept", 0.0)
    y_pred = intercept + X @ coefs

    full_pred = np.full(len(df), np.nan)
    full_pred[valid] = y_pred
    return np.clip(full_pred, 0.1, 3.0)


def cross_validate_equation(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    n_folds: int = 5,
) -> dict:
    if feature_cols is None:
        feature_cols = ["1/h", "log_vol", "kurtosis", "drawdown", "h*log_vol"]

    X, names, valid = build_design_matrix(df, include_interactions="h*log_vol" in feature_cols)
    y = df["p_star"].values[valid]

    n = len(y)
    fold_size = n // n_folds
    metrics = []

    for fold in range(n_folds):
        test_start = fold * fold_size
        test_end = min(test_start + fold_size, n)
        test_idx = np.arange(test_start, test_end)
        train_idx = np.concatenate([np.arange(0, test_start), np.arange(test_end, n)])

        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        coefs_train, _, _, _ = lstsq(
            np.column_stack([np.ones(len(X_train)), X_train]), y_train, rcond=None,
        )

        X_test_with_const = np.column_stack([np.ones(len(X_test)), X_test])
        y_pred = X_test_with_const @ coefs_train

        ss_res = np.sum((y_test - y_pred) ** 2)
        ss_tot = np.sum((y_test - y_test.mean()) ** 2) if len(y_test) > 1 else 1.0
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        mae = np.mean(np.abs(y_test - y_pred))
        metrics.append({"fold": fold, "r2": r2, "mae": mae, "n_test": len(y_test)})

    metrics_df = pd.DataFrame(metrics)
    return {
        "mean_r2": float(metrics_df["r2"].mean()),
        "std_r2": float(metrics_df["r2"].std()),
        "mean_mae": float(metrics_df["mae"].mean()),
        "std_mae": float(metrics_df["mae"].std()),
        "fold_metrics": metrics_df,
    }


def fit_rolling_equation(
    df: pd.DataFrame,
    window: int = 504,
    include_interactions: bool = True,
) -> pd.DataFrame:
    results = []
    timestamps = df["timestamp"].values
    p_stars = df["p_star"].values

    X_full, feature_names, valid_mask = build_design_matrix(
        df, include_interactions=include_interactions,
    )

    valid_indices = np.where(valid_mask)[0]

    for i in range(window, len(valid_indices)):
        train_idx = valid_indices[i - window: i]
        test_idx = valid_indices[i:i + 1]

        if len(test_idx) == 0:
            continue

        X_train = X_full[train_idx]
        y_train = p_stars[train_idx]
        X_test = X_full[test_idx]
        y_test = p_stars[test_idx]

        coefs, _, _, _ = lstsq(
            np.column_stack([np.ones(len(X_train)), X_train]), y_train, rcond=None,
        )
        X_test_c = np.column_stack([np.ones(1), X_test])
        y_pred = (X_test_c @ coefs)[0]

        orig_idx = valid_indices[i]
        results.append({
            "timestamp": timestamps[orig_idx],
            "p_star_actual": y_test[0],
            "p_star_predicted": y_pred,
            "abs_error": abs(y_test[0] - y_pred),
        })

    return pd.DataFrame(results)


def _build_formula_string(
    feature_names: list[str],
    coefficients: dict,
) -> str:
    parts = ["p* = {:.4f}".format(coefficients.get("intercept", 0))]
    for i, name in enumerate(feature_names):
        coeff = coefficients.get(f"x{i}", 0)
        sign = "+" if coeff >= 0 else "-"
        parts.append(f"{sign} {abs(coeff):.4f}*{name}")
    return " ".join(parts)


def fit_full_equation_pipeline(
    master: pd.DataFrame,
) -> dict:
    all_results = {}
    assets = master["asset"].unique()

    for asset in assets:
        asset_df = master[master["asset"] == asset].copy()

        overall = fit_pstar_equation(asset_df, asset=asset, include_interactions=True)
        per_h = fit_pstar_equation_per_horizon(asset_df, asset=asset)
        cv = cross_validate_equation(asset_df)
        rolling = fit_rolling_equation(asset_df, window=504)

        all_results[asset] = {
            "overall": overall,
            "per_horizon": per_h,
            "cross_validation": cv,
            "rolling": rolling,
        }

    combined_df = master.copy()
    for asset in assets:
        mask = combined_df["asset"] == asset
        combined_df.loc[mask, "p_star_predicted"] = predict_pstar_from_equation(
            combined_df[mask],
            all_results[asset]["overall"]["coefficients"],
            all_results[asset]["overall"]["feature_names"],
        )

    return {
        "per_asset": all_results,
        "combined_df": combined_df,
        "coefficients_summary": _summarize_coefficients(all_results),
    }


def _summarize_coefficients(all_results: dict) -> pd.DataFrame:
    rows = []
    for asset, res in all_results.items():
        overall = res["overall"]
        coefs = overall["coefficients"]
        se = overall["std_errors"]
        pvals = overall["p_values"]
        feature_names = overall["feature_names"]
        for i, name in enumerate(feature_names):
            rows.append({
                "asset": asset,
                "feature": name,
                "coefficient": coefs.get(f"x{i}", np.nan),
                "std_error": se.get(f"x{i}", np.nan),
                "t_stat": overall["t_stats"].get(f"x{i}", np.nan),
                "p_value": pvals.get(f"x{i}", np.nan),
                "r_squared_overall": overall["r_squared"],
                "cv_r2_mean": res["cross_validation"]["mean_r2"],
                "cv_r2_std": res["cross_validation"]["std_r2"],
            })
    return pd.DataFrame(rows)
