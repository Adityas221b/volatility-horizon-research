from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.regression.quantile_regression import QuantReg
from typing import Optional


_DEFAULT_TAUS = [0.10, 0.25, 0.50, 0.75, 0.90]


def build_design_matrix(
    df: pd.DataFrame,
    horizon_col: str = "horizon",
    vol_col: str = "garman_klass_vol_21",
    kurt_col: str = "kurtosis_21",
    dd_col: str = "current_drawdown",
    include_interactions: bool = True,
    extra_features: list[str] | None = None,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    log_vol = np.log(df[vol_col].clip(lower=1e-6)).values
    kurt = df[kurt_col].fillna(0).values
    dd = df[dd_col].fillna(0).values
    h = df[horizon_col].values.astype(float)
    inv_h = 1.0 / h

    columns = [inv_h, log_vol, kurt, dd]
    names = ["1/h", "log_vol", "kurtosis", "drawdown"]

    if include_interactions:
        columns.append(h * log_vol)
        names.append("h*log_vol")

    if extra_features:
        for feat in extra_features:
            if feat in df.columns:
                columns.append(df[feat].fillna(0).values)
                names.append(feat)

    X = np.column_stack(columns)
    valid = ~np.any(np.isnan(X), axis=1) & ~np.isnan(df["p_star"].values)
    return X[valid], names, valid


def fit_quantile_single(
    df: pd.DataFrame,
    tau: float,
    include_interactions: bool = True,
    extra_features: list[str] | None = None,
) -> dict:
    X, feature_names, valid = build_design_matrix(
        df, include_interactions=include_interactions, extra_features=extra_features,
    )
    y = df["p_star"].values[valid]

    if len(X) < 50 or X.shape[1] == 0:
        return {"error": "insufficient data", "tau": tau, "n_obs": len(y)}

    X_with_const = np.column_stack([np.ones(len(X)), X])

    try:
        model = QuantReg(y, X_with_const)
        result = model.fit(q=tau, max_iter=1000)
    except Exception as e:
        return {"error": str(e), "tau": tau, "n_obs": len(y)}

    coefs = result.params
    names_with_const = ["intercept"] + feature_names

    try:
        pseudo_r2 = result.prsquared
    except AttributeError:
        pseudo_r2 = np.nan

    return {
        "tau": tau,
        "coefficients": dict(zip(names_with_const, coefs)),
        "feature_names": feature_names,
        "pseudo_r2": pseudo_r2,
        "n_obs": len(y),
        "result": result,
    }


def fit_quantile_per_asset(
    master: pd.DataFrame,
    taus: list[float] | None = None,
    include_interactions: bool = True,
    extra_features: list[str] | None = None,
) -> dict:
    if taus is None:
        taus = _DEFAULT_TAUS

    all_results = {}
    assets = master["asset"].unique()

    for asset in assets:
        asset_df = master[master["asset"] == asset].copy()
        asset_results = {}

        for tau in taus:
            fit = fit_quantile_single(
                asset_df, tau,
                include_interactions=include_interactions,
                extra_features=extra_features,
            )
            asset_results[tau] = fit

        all_results[asset] = asset_results

    return all_results


def predict_quantile(
    df: pd.DataFrame,
    coefficients: dict,
    feature_names: list[str],
    tau: float,
) -> np.ndarray:
    log_vol = np.log(df["garman_klass_vol_21"].clip(lower=1e-6)).values
    kurt = df["kurtosis_21"].fillna(0).values
    dd = df["current_drawdown"].fillna(0).values
    h = df["horizon"].values.astype(float)

    pred = (
        coefficients.get("intercept", 0)
        + coefficients.get("1/h", 0) / h
        + coefficients.get("log_vol", 0) * log_vol
        + coefficients.get("kurtosis", 0) * kurt
        + coefficients.get("drawdown", 0) * dd
        + coefficients.get("h*log_vol", 0) * h * log_vol
    )

    for feat in feature_names:
        if feat not in ["1/h", "log_vol", "kurtosis", "drawdown", "h*log_vol"]:
            if feat in df.columns:
                pred += coefficients.get(feat, 0) * df[feat].fillna(0).values

    return np.clip(pred, 0.1, 3.0)


def predict_quantile_envelope(
    master: pd.DataFrame,
    all_results: dict,
    taus: list[float] | None = None,
) -> pd.DataFrame:
    if taus is None:
        taus = _DEFAULT_TAUS

    output = master[["timestamp", "asset", "horizon", "p_star"]].copy()

    for tau in taus:
        col_name = f"p_pred_{int(tau*100):02d}"
        output[col_name] = np.nan

    for asset in master["asset"].unique():
        asset_mask = master["asset"] == asset
        asset_df = master[asset_mask].copy()

        if asset not in all_results:
            continue

        for tau in taus:
            if tau not in all_results[asset]:
                continue
            fit = all_results[asset][tau]
            if "error" in fit:
                continue

            preds = predict_quantile(
                asset_df, fit["coefficients"], fit["feature_names"], tau,
            )
            col_name = f"p_pred_{int(tau*100):02d}"
            output.loc[asset_mask, col_name] = preds

    for tau in taus:
        col_name = f"p_pred_{int(tau*100):02d}"
        output[col_name] = output[col_name].clip(0.1, 3.0)

    output = enforce_coherence(output, taus)
    return output


def enforce_coherence(df: pd.DataFrame, taus: list[float] | None = None) -> pd.DataFrame:
    if taus is None:
        taus = _DEFAULT_TAUS

    pred_cols = [f"p_pred_{int(t*100):02d}" for t in taus]
    available = [c for c in pred_cols if c in df.columns]

    if len(available) < 2:
        return df

    result = df.copy()
    for i in range(1, len(available)):
        prev_col = available[i - 1]
        curr_col = available[i]
        mask = result[curr_col] < result[prev_col]
        result.loc[mask, curr_col] = result.loc[mask, prev_col]

    return result


def pinball_loss(forecast: np.ndarray, actual: np.ndarray, tau: float) -> float:
    error = actual - forecast
    return float(np.mean(np.where(error >= 0, tau * error, (tau - 1) * error)))


def interval_score(
    lower: np.ndarray, upper: np.ndarray, actual: np.ndarray, alpha: float = 0.20,
) -> float:
    width = upper - lower
    penalty_lower = np.where(actual < lower, 2 / alpha * (lower - actual), 0)
    penalty_upper = np.where(actual > upper, 2 / alpha * (actual - upper), 0)
    return float(np.mean(width + penalty_lower + penalty_upper))


def quantile_coverage(actual: np.ndarray, predicted_quantile: np.ndarray) -> float:
    return float(np.mean(actual <= predicted_quantile))


def compute_all_quantile_metrics(
    envelope_df: pd.DataFrame,
    taus: list[float] | None = None,
) -> dict:
    if taus is None:
        taus = _DEFAULT_TAUS

    actual = envelope_df["p_star"].values
    results = {}

    for tau in taus:
        col = f"p_pred_{int(tau*100):02d}"
        if col not in envelope_df.columns:
            continue
        predicted = envelope_df[col].values
        valid = ~np.isnan(predicted) & ~np.isnan(actual)
        if valid.sum() == 0:
            continue

        a, p = actual[valid], predicted[valid]

        pb_loss = pinball_loss(p, a, tau)
        coverage = quantile_coverage(a, p)
        mae = float(np.mean(np.abs(a - p)))
        bias = float(np.mean(p - a))

        results[tau] = {
            "pinball_loss": pb_loss,
            "coverage": coverage,
            "mae": mae,
            "bias": bias,
            "n_obs": int(valid.sum()),
            "pred_mean": float(p.mean()),
            "pred_std": float(p.std()),
        }

    if 0.10 in results and 0.90 in results:
        lower = envelope_df["p_pred_10"].values
        upper = envelope_df["p_pred_90"].values
        valid = ~np.isnan(lower) & ~np.isnan(upper) & ~np.isnan(actual)
        if valid.sum() > 0:
            results["interval_80"] = {
                "score": interval_score(lower[valid], upper[valid], actual[valid], alpha=0.20),
                "coverage": quantile_coverage(actual[valid], upper[valid]) - quantile_coverage(actual[valid], lower[valid]),
                "mean_width": float(np.mean(upper[valid] - lower[valid])),
            }

    if 0.25 in results and 0.75 in results:
        lower = envelope_df["p_pred_25"].values
        upper = envelope_df["p_pred_75"].values
        valid = ~np.isnan(lower) & ~np.isnan(upper) & ~np.isnan(actual)
        if valid.sum() > 0:
            results["interval_50"] = {
                "score": interval_score(lower[valid], upper[valid], actual[valid], alpha=0.50),
                "coverage": quantile_coverage(actual[valid], upper[valid]) - quantile_coverage(actual[valid], lower[valid]),
                "mean_width": float(np.mean(upper[valid] - lower[valid])),
            }

    return results


def fit_rolling_quantile(
    df: pd.DataFrame,
    tau: float,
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

        X_train_c = np.column_stack([np.ones(len(X_train)), X_train])
        X_test_c = np.column_stack([np.ones(1), X_test])

        try:
            model = QuantReg(y_train, X_train_c)
            res = model.fit(q=tau, max_iter=500)
            y_pred = (X_test_c @ res.params)[0]
        except Exception:
            y_pred = y_train.mean()

        orig_idx = valid_indices[i]
        results.append({
            "timestamp": timestamps[orig_idx],
            "p_star_actual": p_stars[orig_idx],
            "p_star_predicted": float(np.clip(y_pred, 0.1, 3.0)),
            "tau": tau,
        })

    return pd.DataFrame(results)


def summarize_quantile_coefficients(
    all_results: dict,
    taus: list[float] | None = None,
) -> pd.DataFrame:
    if taus is None:
        taus = _DEFAULT_TAUS

    rows = []
    for asset, tau_results in all_results.items():
        for tau, fit in tau_results.items():
            if "error" in fit:
                continue
            coefs = fit["coefficients"]
            for name, value in coefs.items():
                rows.append({
                    "asset": asset,
                    "tau": tau,
                    "feature": name,
                    "coefficient": value,
                })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    pivot = df.pivot_table(
        index=["asset", "feature"], columns="tau", values="coefficient",
    ).reset_index()
    pivot.columns.name = None
    return pivot


def full_quantile_pipeline(
    master: pd.DataFrame,
    taus: list[float] | None = None,
    include_interactions: bool = True,
) -> dict:
    if taus is None:
        taus = _DEFAULT_TAUS

    print("  Fitting quantile regressions...")
    all_results = fit_quantile_per_asset(
        master, taus=taus, include_interactions=include_interactions,
    )

    print("  Generating predictions...")
    envelope = predict_quantile_envelope(master, all_results, taus)

    print("  Computing metrics...")
    per_asset_metrics = {}
    for asset in master["asset"].unique():
        asset_env = envelope[envelope["asset"] == asset]
        metrics = compute_all_quantile_metrics(asset_env, taus)
        per_asset_metrics[asset] = metrics

        q50_mae = metrics.get(0.50, {}).get("mae", np.nan)
        pred_std = metrics.get(0.50, {}).get("pred_std", np.nan)
        print(f"    {asset}: Q50 MAE={q50_mae:.4f}  pred_std={pred_std:.4f}")

        if "interval_80" in metrics:
            iv = metrics["interval_80"]
            print(f"    {asset}: 80% interval coverage={iv['coverage']:.3f} "
                  f"(target=0.80)  width={iv['mean_width']:.3f}  score={iv['score']:.4f}")

    print("  Coefficient summary...")
    coeff_summary = summarize_quantile_coefficients(all_results, taus)

    return {
        "all_results": all_results,
        "envelope": envelope,
        "per_asset_metrics": per_asset_metrics,
        "coeff_summary": coeff_summary,
        "taus": taus,
    }
