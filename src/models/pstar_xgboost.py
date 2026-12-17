from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from typing import Optional

_DEFAULT_TAUS = [0.10, 0.25, 0.50, 0.75, 0.90]

DEFAULT_FEATURES = [
    "garman_klass_vol_21", "vol_of_vol_21",
    "kurtosis_21", "skewness_21", "down_tail_21",
    "current_drawdown", "rolling_max_dd_21",
    "return_7d", "return_30d",
    "jump_intensity_21",
    "acf_r_21", "acf_sq_r_21",
]


def build_xgb_features(
    df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    include_horizon: bool = True,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    if feature_cols is None:
        feature_cols = DEFAULT_FEATURES

    cols = []
    names = []
    for c in feature_cols:
        if c in df.columns:
            vals = pd.to_numeric(df[c], errors="coerce").fillna(0).values.astype(float)
            cols.append(vals)
            names.append(c)

    if include_horizon:
        h = df["horizon"].values.astype(float)
        log_vol = np.log(df["garman_klass_vol_21"].clip(lower=1e-6)).values
        cols.append(1.0 / h)
        names.append("1/h")
        cols.append(h * log_vol)
        names.append("h*log_vol")

    X = np.column_stack(cols) if cols else np.zeros((len(df), 0))
    valid = ~np.any(np.isnan(X), axis=1) & ~np.isnan(df["p_star"].values)
    return X[valid], names, valid


def fit_xgb_quantile_single(
    df: pd.DataFrame,
    tau: float,
    feature_cols: list[str] | None = None,
    xgb_params: dict | None = None,
) -> dict:
    X, feature_names, valid = build_xgb_features(df, feature_cols)
    y = df["p_star"].values[valid]

    if len(X) < 100:
        return {"error": "insufficient data", "tau": tau, "n_obs": len(y)}

    params = {
        "objective": "reg:quantileerror",
        "quantile_alpha": [tau],
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 10,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": 42,
        "verbosity": 0,
    }
    if xgb_params:
        params.update(xgb_params)

    model = XGBRegressor(**params)
    model.fit(X, y)

    y_pred = np.clip(model.predict(X), 0.1, 3.0)
    mae = float(np.mean(np.abs(y - y_pred)))
    pinball = float(np.mean(np.where(y >= y_pred, tau * (y - y_pred), (tau - 1) * (y - y_pred))))

    importances = dict(zip(feature_names, model.feature_importances_))

    return {
        "tau": tau,
        "model": model,
        "feature_names": feature_names,
        "n_obs": len(y),
        "train_mae": mae,
        "train_pinball": pinball,
        "feature_importances": importances,
    }


def fit_xgb_quantile_per_asset(
    master: pd.DataFrame,
    taus: list[float] | None = None,
    feature_cols: list[str] | None = None,
    xgb_params: dict | None = None,
) -> dict:
    if taus is None:
        taus = _DEFAULT_TAUS

    all_results = {}
    for asset in master["asset"].unique():
        asset_df = master[master["asset"] == asset].copy()
        asset_results = {}
        for tau in taus:
            fit = fit_xgb_quantile_single(
                asset_df, tau, feature_cols=feature_cols, xgb_params=xgb_params,
            )
            asset_results[tau] = fit
        all_results[asset] = asset_results
    return all_results


def predict_xgb_quantile(
    df: pd.DataFrame,
    model: XGBRegressor,
    feature_cols: list[str] | None = None,
) -> np.ndarray:
    X, _, _ = build_xgb_features(df, feature_cols)
    return np.clip(model.predict(X), 0.1, 3.0)


def predict_xgb_envelope(
    master: pd.DataFrame,
    all_results: dict,
    taus: list[float] | None = None,
    feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    if taus is None:
        taus = _DEFAULT_TAUS

    output = master[["timestamp", "asset", "horizon", "p_star"]].copy()

    for tau in taus:
        output[f"p_pred_{int(tau*100):02d}"] = np.nan

    for asset in master["asset"].unique():
        asset_mask = master["asset"] == asset
        asset_df = master[asset_mask].copy()

        if asset not in all_results:
            continue

        X, _, valid = build_xgb_features(asset_df, feature_cols)
        valid_indices = np.where(valid)[0]

        for tau in taus:
            if tau not in all_results[asset]:
                continue
            fit = all_results[asset][tau]
            if "error" in fit:
                continue

            model = fit["model"]
            preds = np.clip(model.predict(X), 0.1, 3.0)

            col = f"p_pred_{int(tau*100):02d}"
            pred_full = np.full(len(asset_df), np.nan)
            pred_full[valid_indices] = preds
            output.loc[asset_mask, col] = pred_full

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


def walk_forward_xgb(
    master: pd.DataFrame,
    taus: list[float] | None = None,
    feature_cols: list[str] | None = None,
    min_train: int = 504,
    retrain_every: int = 63,
    xgb_params: dict | None = None,
) -> pd.DataFrame:
    if taus is None:
        taus = _DEFAULT_TAUS

    all_assets = master["asset"].unique()
    all_rows = []

    for asset in all_assets:
        asset_df = master[master["asset"] == asset].sort_values("timestamp").reset_index(drop=True)
        timestamps = asset_df["timestamp"].values
        n = len(asset_df)

        X_all, feat_names, valid_all = build_xgb_features(asset_df, feature_cols)
        valid_idx = np.where(valid_all)[0]

        models = {tau: None for tau in taus}
        last_train = -retrain_every

        for pos_i in range(len(valid_idx)):
            abs_idx = valid_idx[pos_i]

            if pos_i - last_train >= retrain_every or models[0.50] is None:
                if pos_i < min_train:
                    continue

                train_abs = valid_idx[:pos_i]
                X_train = X_all[train_abs]
                y_train = asset_df["p_star"].values[train_abs]

                for tau in taus:
                    params = {
                        "objective": "reg:quantileerror",
                        "quantile_alpha": [tau],
                        "n_estimators": 100,
                        "max_depth": 3,
                        "learning_rate": 0.1,
                        "subsample": 0.8,
                        "colsample_bytree": 0.8,
                        "min_child_weight": 20,
                        "reg_alpha": 0.1,
                        "reg_lambda": 1.0,
                        "random_state": 42,
                        "verbosity": 0,
                    }
                    if xgb_params:
                        params.update(xgb_params)

                    m = XGBRegressor(**params)
                    m.fit(X_train, y_train)
                    models[tau] = m

                last_train = pos_i

            if any(m is None for m in models.values()):
                continue

            x_test = X_all[pos_i:pos_i + 1]
            actual = asset_df["p_star"].values[abs_idx]

            row = {
                "timestamp": timestamps[abs_idx],
                "asset": asset,
                "horizon": asset_df["horizon"].values[abs_idx],
                "p_star": actual,
            }

            for tau in taus:
                pred = float(np.clip(models[tau].predict(x_test)[0], 0.1, 3.0))
                row[f"p_pred_{int(tau*100):02d}"] = pred

            all_rows.append(row)

    result = pd.DataFrame(all_rows)
    result = enforce_coherence(result, taus)
    return result


def pinball_loss(forecast: np.ndarray, actual: np.ndarray, tau: float) -> float:
    error = actual - forecast
    return float(np.mean(np.where(error >= 0, tau * error, (tau - 1) * error)))


def interval_score(
    lower: np.ndarray, upper: np.ndarray, actual: np.ndarray, alpha: float = 0.20,
) -> float:
    width = upper - lower
    pl = np.where(actual < lower, 2 / alpha * (lower - actual), 0)
    pu = np.where(actual > upper, 2 / alpha * (actual - upper), 0)
    return float(np.mean(width + pl + pu))


def quantile_coverage(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(actual <= predicted))


def compute_xgb_metrics(envelope: pd.DataFrame, taus: list[float] | None = None) -> dict:
    if taus is None:
        taus = _DEFAULT_TAUS

    actual = envelope["p_star"].values
    results = {}

    for tau in taus:
        col = f"p_pred_{int(tau*100):02d}"
        if col not in envelope.columns:
            continue
        pred = envelope[col].values
        valid = ~np.isnan(pred) & ~np.isnan(actual)
        if valid.sum() == 0:
            continue

        a, p = actual[valid], pred[valid]
        results[tau] = {
            "pinball_loss": pinball_loss(p, a, tau),
            "coverage": quantile_coverage(a, p),
            "mae": float(np.mean(np.abs(a - p))),
            "bias": float(np.mean(p - a)),
            "n_obs": int(valid.sum()),
            "pred_mean": float(p.mean()),
            "pred_std": float(p.std()),
        }

    if 0.10 in results and 0.90 in results:
        lower = envelope["p_pred_10"].values
        upper = envelope["p_pred_90"].values
        valid = ~np.isnan(lower) & ~np.isnan(upper) & ~np.isnan(actual)
        if valid.sum() > 0:
            results["interval_80"] = {
                "score": interval_score(lower[valid], upper[valid], actual[valid]),
                "coverage": quantile_coverage(actual[valid], upper[valid]) - quantile_coverage(actual[valid], lower[valid]),
                "mean_width": float(np.mean(upper[valid] - lower[valid])),
            }

    if 0.25 in results and 0.75 in results:
        lower = envelope["p_pred_25"].values
        upper = envelope["p_pred_75"].values
        valid = ~np.isnan(lower) & ~np.isnan(upper) & ~np.isnan(actual)
        if valid.sum() > 0:
            results["interval_50"] = {
                "score": interval_score(lower[valid], upper[valid], actual[valid], alpha=0.50),
                "coverage": quantile_coverage(actual[valid], upper[valid]) - quantile_coverage(actual[valid], lower[valid]),
                "mean_width": float(np.mean(upper[valid] - lower[valid])),
            }

    return results


def summarize_xgb_importance(all_results: dict, taus: list[float] | None = None) -> pd.DataFrame:
    if taus is None:
        taus = _DEFAULT_TAUS

    rows = []
    for asset, tau_results in all_results.items():
        for tau, fit in tau_results.items():
            if "error" in fit or "feature_importances" not in fit:
                continue
            for feat, imp in fit["feature_importances"].items():
                rows.append({"asset": asset, "tau": tau, "feature": feat, "importance": imp})

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    pivot = df.pivot_table(
        index=["asset", "feature"], columns="tau", values="importance",
    ).reset_index()
    pivot.columns.name = None
    return pivot


def full_xgb_pipeline(
    master: pd.DataFrame,
    taus: list[float] | None = None,
    feature_cols: list[str] | None = None,
    min_train: int = 504,
    retrain_every: int = 63,
    xgb_params: dict | None = None,
) -> dict:
    if taus is None:
        taus = _DEFAULT_TAUS

    print("  Fitting XGBoost quantile regressions (expanding window)...")
    all_results = fit_xgb_quantile_per_asset(
        master, taus=taus, feature_cols=feature_cols, xgb_params=xgb_params,
    )

    print("  Walk-forward predictions...")
    envelope = walk_forward_xgb(
        master, taus=taus, feature_cols=feature_cols,
        min_train=min_train, retrain_every=retrain_every, xgb_params=xgb_params,
    )

    print("  Computing metrics...")
    per_asset_metrics = {}
    for asset in master["asset"].unique():
        asset_env = envelope[envelope["asset"] == asset]
        metrics = compute_xgb_metrics(asset_env, taus)
        per_asset_metrics[asset] = metrics

        q50_mae = metrics.get(0.50, {}).get("mae", np.nan)
        pred_std = metrics.get(0.50, {}).get("pred_std", np.nan)
        print(f"    {asset}: Q50 MAE={q50_mae:.4f}  pred_std={pred_std:.4f}")

        if "interval_80" in metrics:
            iv = metrics["interval_80"]
            print(f"    {asset}: 80% interval coverage={iv['coverage']:.3f} "
                  f"(target=0.80)  width={iv['mean_width']:.3f}")

    print("  Feature importance summary...")
    importance = summarize_xgb_importance(all_results, taus)

    return {
        "all_results": all_results,
        "envelope": envelope,
        "per_asset_metrics": per_asset_metrics,
        "importance": importance,
        "taus": taus,
    }
