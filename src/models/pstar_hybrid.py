from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from typing import Optional


def prepare_hybrid_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    sub = df.sort_values("timestamp").copy()
    sub["p_star_lag1"] = sub.groupby("asset")["p_star"].shift(1)
    sub["p_star_lag5"] = sub.groupby("asset")["p_star"].shift(5)
    sub["p_star_lag10"] = sub.groupby("asset")["p_star"].shift(10)
    sub["p_mean_5"] = sub.groupby("asset")["p_star"].transform(
        lambda x: x.shift(1).rolling(5, min_periods=1).mean()
    )
    sub["p_std_5"] = sub.groupby("asset")["p_star"].transform(
        lambda x: x.shift(1).rolling(5, min_periods=1).std()
    )
    if "garman_klass_vol_21" in sub.columns:
        sub["log_vol"] = np.log(sub["garman_klass_vol_21"].clip(lower=1e-6))
        sub["vol_pct5"] = sub.groupby("asset")["garman_klass_vol_21"].transform(
            lambda x: x.pct_change(5)
        )
    if "kurtosis_21" in sub.columns:
        sub["kurt_change5"] = sub.groupby("asset")["kurtosis_21"].transform(
            lambda x: x.diff(5)
        )
    if "current_drawdown" in sub.columns:
        sub["dd_change5"] = sub.groupby("asset")["current_drawdown"].transform(
            lambda x: x.diff(5)
        )
    if "acf_abs_r_5" in sub.columns:
        sub["acf_abs_r_5"] = sub["acf_abs_r_5"].fillna(0)
    if "jump_intensity_21" in sub.columns:
        sub["jump_intensity_21"] = sub["jump_intensity_21"].fillna(0)
    if "down_tail_21" in sub.columns:
        sub["down_tail_21"] = sub["down_tail_21"].fillna(0)
    if "vol_of_vol_21" in sub.columns:
        sub["vol_of_vol_21"] = sub["vol_of_vol_21"].fillna(0)
    if "parkinson_vol_21" in sub.columns:
        sub["parkinson_vol_21"] = sub["parkinson_vol_21"].fillna(0)
    return sub


def get_feature_matrix(
    df: pd.DataFrame,
    include_lags: bool = True,
    include_state: bool = True,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    features = []
    names = []

    if include_lags:
        for col in ["p_star_lag1", "p_star_lag5", "p_star_lag10", "p_mean_5", "p_std_5"]:
            if col in df.columns:
                features.append(df[col].ffill().fillna(0).values)
                names.append(col)

    if include_state:
        for col in ["log_vol", "vol_pct5", "kurtosis_21", "kurt_change5",
                     "current_drawdown", "dd_change5", "acf_abs_r_5",
                     "jump_intensity_21", "down_tail_21", "vol_of_vol_21",
                     "parkinson_vol_21"]:
            if col in df.columns:
                features.append(df[col].fillna(0).values)
                names.append(col)

    if not features:
        return np.array([]).reshape(0, 0), [], np.array([], dtype=bool)

    X = np.column_stack(features)
    valid = ~np.any(np.isnan(X), axis=1) & ~np.isnan(df["p_star"].values)
    return X[valid], names, valid


def train_hybrid_model(
    train_df: pd.DataFrame,
    alpha: float = 1.0,
    include_lags: bool = True,
    include_state: bool = True,
) -> dict:
    X, names, valid = get_feature_matrix(train_df, include_lags, include_state)
    y = train_df["p_star"].values[valid]

    if len(X) < 10 or X.shape[1] == 0:
        return {"model": None, "scaler": None, "feature_names": names, "intercept": y.mean() if len(y) > 0 else 0.5}

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = Ridge(alpha=alpha)
    model.fit(X_scaled, y)

    importances = pd.Series(np.abs(model.coef_), index=names).sort_values(ascending=False)

    return {
        "model": model,
        "scaler": scaler,
        "feature_names": names,
        "intercept": model.intercept_,
        "coefficients": dict(zip(names, model.coef_)),
        "feature_importance": importances,
        "n_train": len(y),
    }


def predict_hybrid(
    test_df: pd.DataFrame,
    trained: dict,
) -> np.ndarray:
    if trained["model"] is None:
        return np.full(len(test_df), trained["intercept"])

    X, names, valid = get_feature_matrix(test_df, include_lags=True, include_state=True)

    if X.shape[1] == 0 or len(X) == 0:
        return np.full(len(test_df), trained["intercept"])

    model = trained["model"]
    scaler = trained["scaler"]

    predictions = np.full(len(test_df), np.nan)
    X_scaled = scaler.transform(X)
    preds = model.predict(X_scaled)
    predictions[valid] = np.clip(preds, 0.1, 3.0)

    return predictions


def walk_forward_hybrid(
    master: pd.DataFrame,
    min_train: int = 504,
    rolling_window: int | None = None,
    alpha: float = 1.0,
    include_lags: bool = True,
    include_state: bool = True,
) -> tuple[pd.DataFrame, dict]:
    master = prepare_hybrid_features(master)
    all_predictions = []
    asset_coefficients = {}

    for asset in master["asset"].unique():
        asset_df = master[master["asset"] == asset].sort_values("timestamp").reset_index(drop=True)
        asset_preds = []
        coefs_history = []

        for t in range(min_train, len(asset_df)):
            if rolling_window:
                train_start = max(0, t - rolling_window)
            else:
                train_start = 0

            train_df = asset_df.iloc[train_start:t]
            test_row = asset_df.iloc[t:t + 1]

            trained = train_hybrid_model(train_df, alpha=alpha,
                                         include_lags=include_lags,
                                         include_state=include_state)
            pred = predict_hybrid(test_row, trained)

            orig_idx = asset_df.index[t]
            asset_preds.append({
                "timestamp": asset_df.loc[orig_idx, "timestamp"],
                "horizon": asset_df.loc[orig_idx, "horizon"],
                "asset": asset,
                "p_star_actual": asset_df.loc[orig_idx, "p_star"],
                "p_star_hybrid": pred[0],
                "p_star_lag1": asset_df.loc[orig_idx, "p_star_lag1"] if "p_star_lag1" in asset_df.columns else np.nan,
                "time_index": t,
            })

            if trained["model"] is not None:
                coefs_history.append({
                    "timestamp": asset_df.loc[orig_idx, "timestamp"],
                    **trained["coefficients"],
                })

        asset_preds_df = pd.DataFrame(asset_preds)
        all_predictions.append(asset_preds_df)
        asset_coefficients[asset] = pd.DataFrame(coefs_history) if coefs_history else pd.DataFrame()

    predictions_df = pd.concat(all_predictions, ignore_index=True) if all_predictions else pd.DataFrame()

    if not predictions_df.empty:
        for asset in predictions_df["asset"].unique():
            mask = predictions_df["asset"] == asset
            actuals = predictions_df.loc[mask, "p_star_actual"].values
            hybrid = predictions_df.loc[mask, "p_star_hybrid"].values
            naive = predictions_df.loc[mask, "p_star_lag1"].values

            valid = ~np.isnan(actuals) & ~np.isnan(hybrid)
            if valid.sum() > 0:
                ss_res = np.sum((actuals[valid] - hybrid[valid]) ** 2)
                ss_res_naive = np.sum((actuals[valid] - naive[valid]) ** 2)
                ss_tot = np.sum((actuals[valid] - actuals[valid].mean()) ** 2)
                r2 = 1 - ss_res / ss_tot
                r2_naive = 1 - ss_res_naive / ss_tot
                mae = np.mean(np.abs(actuals[valid] - hybrid[valid]))
                mae_naive = np.mean(np.abs(actuals[valid] - naive[valid]))
                print(f"  {asset}: Hybrid R2={r2:.4f}  Naive R2={r2_naive:.4f}  "
                      f"MAE={mae:.4f}  Naive MAE={mae_naive:.4f}  n={valid.sum()}")

    return predictions_df, asset_coefficients


def compute_hybrid_coefficients_summary(
    asset_coefficients: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    summaries = []
    for asset, coefs_df in asset_coefficients.items():
        if coefs_df.empty:
            continue
        numeric_cols = [c for c in coefs_df.columns if c != "timestamp"]
        summary = coefs_df[numeric_cols].agg(["mean", "std"]).T
        summary["asset"] = asset
        summary["feature"] = summary.index
        summaries.append(summary.reset_index(drop=True))
    return pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()
