from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
from typing import Optional

_EXCLUDE_COLS = {"timestamp", "asset", "horizon", "regime_3", "regime_4", "window_type",
                 "realized_vol_rv"}


def _numeric_feature_cols(df: pd.DataFrame, pstar_col: str = "p_star") -> list[str]:
    exclude = _EXCLUDE_COLS | {pstar_col}
    return [c for c in df.columns
            if c not in exclude
            and pd.api.types.is_numeric_dtype(df[c])
            and df[c].notna().sum() >= 20]


def correlation_analysis(df: pd.DataFrame, pstar_col: str = "p_star",
                          feature_cols: list[str] | None = None) -> pd.DataFrame:
    if feature_cols is None:
        feature_cols = _numeric_feature_cols(df, pstar_col)

    results = []
    for col in feature_cols:
        valid = df[[pstar_col, col]].dropna()
        if len(valid) < 20:
            continue

        pearson_r, pearson_p = sp_stats.pearsonr(valid[pstar_col], valid[col])
        spearman_r, spearman_p = sp_stats.spearmanr(valid[pstar_col], valid[col])

        results.append({
            "feature": col,
            "pearson_r": pearson_r,
            "pearson_p": pearson_p,
            "spearman_r": spearman_r,
            "spearman_p": spearman_p,
            "n_obs": len(valid),
        })

    return pd.DataFrame(results).sort_values("spearman_r", key=abs, ascending=False)


def univariate_regressions(df: pd.DataFrame, pstar_col: str = "p_star",
                            feature_cols: list[str] | None = None) -> pd.DataFrame:
    if feature_cols is None:
        feature_cols = _numeric_feature_cols(df, pstar_col)

    results = []
    for col in feature_cols:
        valid = df[[pstar_col, col]].dropna()
        if len(valid) < 20:
            continue

        X = valid[col].values.reshape(-1, 1)
        y = valid[pstar_col].values

        from sklearn.linear_model import LinearRegression
        model = LinearRegression().fit(X, y)
        y_pred = model.predict(X)
        r2 = r2_score(y, y_pred)

        n = len(y)
        k = 1
        adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k - 1) if n > k + 1 else np.nan

        se = np.sqrt(np.sum((y - y_pred) ** 2) / (n - k - 1)) if n > k + 1 else np.nan
        X_with_const = np.column_stack([np.ones(n), X])
        try:
            cov = se ** 2 * np.linalg.inv(X_with_const.T @ X_with_const)
            se_slope = np.sqrt(cov[1, 1])
            t_stat = model.coef_[0] / se_slope if se_slope > 0 else np.nan
            p_value = 2 * (1 - sp_stats.t.cdf(abs(t_stat), df=n - k - 1)) if n > k + 1 else np.nan
        except Exception:
            se_slope = np.nan
            t_stat = np.nan
            p_value = np.nan

        results.append({
            "feature": col,
            "intercept": model.intercept_,
            "slope": model.coef_[0],
            "se_slope": se_slope,
            "t_stat": t_stat,
            "p_value": p_value,
            "r_squared": r2,
            "adj_r_squared": adj_r2,
            "n_obs": n,
        })

    return pd.DataFrame(results).sort_values("r_squared", ascending=False)


def power_law_regression(df: pd.DataFrame, pstar_col: str = "p_star",
                          vol_col: str = "rolling_std_21") -> dict:
    valid = df[[pstar_col, vol_col]].dropna()
    valid = valid[valid[pstar_col] > 0]
    valid = valid[valid[vol_col] > 0]

    if len(valid) < 20:
        return {"error": "insufficient data"}

    log_p = np.log(valid[pstar_col].values)
    log_v = np.log(valid[vol_col].values)

    from sklearn.linear_model import LinearRegression
    model = LinearRegression().fit(log_v.reshape(-1, 1), log_p)
    y_pred = model.predict(log_v.reshape(-1, 1))
    r2 = r2_score(log_p, y_pred)

    n = len(log_p)
    se = np.sqrt(np.sum((log_p - y_pred) ** 2) / (n - 2)) if n > 3 else np.nan
    X_with_const = np.column_stack([np.ones(n), log_v])
    try:
        cov = se ** 2 * np.linalg.inv(X_with_const.T @ X_with_const)
        se_slope = np.sqrt(cov[1, 1])
        t_stat = model.coef_[0] / se_slope if se_slope > 0 else np.nan
        p_value = 2 * (1 - sp_stats.t.cdf(abs(t_stat), df=n - 2)) if n > 3 else np.nan
    except Exception:
        se_slope = np.nan
        t_stat = np.nan
        p_value = np.nan

    return {
        "form": "p* = exp(a) * sigma^b",
        "a": model.intercept_,
        "b": model.coef_[0],
        "se_b": se_slope,
        "t_stat_b": t_stat,
        "p_value_b": p_value,
        "r_squared": r2,
        "n_obs": n,
    }


def regularized_regression(df: pd.DataFrame, pstar_col: str = "p_star",
                            feature_cols: list[str] | None = None,
                            method: str = "ridge",
                            alpha: float = 1.0) -> dict:
    if feature_cols is None:
        feature_cols = _numeric_feature_cols(df, pstar_col)

    valid = df[[pstar_col] + feature_cols].dropna()
    if len(valid) < 50:
        return {"error": "insufficient data"}

    X = valid[feature_cols].values
    y = valid[pstar_col].values

    tscv = TimeSeriesSplit(n_splits=5)
    cv_scores = []

    for train_idx, val_idx in tscv.split(X):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_idx])
        X_val = scaler.transform(X[val_idx])
        y_tr, y_val = y[train_idx], y[val_idx]

        if method == "ridge":
            model = Ridge(alpha=alpha)
        elif method == "lasso":
            model = Lasso(alpha=alpha, max_iter=10000)
        elif method == "elasticnet":
            model = ElasticNet(alpha=alpha, l1_ratio=0.5, max_iter=10000)
        else:
            raise ValueError(f"Unknown method: {method}")

        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_val)
        cv_scores.append(r2_score(y_val, y_pred))

    scaler_final = StandardScaler()
    X_scaled = scaler_final.fit_transform(X)

    if method == "ridge":
        final_model = Ridge(alpha=alpha)
    elif method == "lasso":
        final_model = Lasso(alpha=alpha, max_iter=10000)
    else:
        final_model = ElasticNet(alpha=alpha, l1_ratio=0.5, max_iter=10000)

    final_model.fit(X_scaled, y)
    y_pred_full = final_model.predict(X_scaled)
    full_r2 = r2_score(y, y_pred_full)

    importances = pd.Series(np.abs(final_model.coef_), index=feature_cols).sort_values(ascending=False)

    return {
        "method": method,
        "alpha": alpha,
        "cv_r2_mean": float(np.mean(cv_scores)),
        "cv_r2_std": float(np.std(cv_scores)),
        "full_r2": full_r2,
        "intercept": final_model.intercept_,
        "coefficients": final_model.coef_,
        "feature_importance": importances,
        "n_features": int(np.sum(final_model.coef_ != 0)),
        "n_obs": len(y),
    }


def random_forest_discovery(df: pd.DataFrame, pstar_col: str = "p_star",
                             feature_cols: list[str] | None = None,
                             n_estimators: int = 100) -> dict:
    if feature_cols is None:
        feature_cols = _numeric_feature_cols(df, pstar_col)

    valid = df[[pstar_col] + feature_cols].dropna()
    if len(valid) < 50:
        return {"error": "insufficient data"}

    X = valid[feature_cols].values
    y = valid[pstar_col].values

    tscv = TimeSeriesSplit(n_splits=5)
    cv_scores = []

    for train_idx, val_idx in tscv.split(X):
        X_tr, X_val = X[train_idx], X[val_idx]
        y_tr, y_val = y[train_idx], y[val_idx]

        rf = RandomForestRegressor(n_estimators=n_estimators, max_depth=5, random_state=42, n_jobs=-1)
        rf.fit(X_tr, y_tr)
        y_pred = rf.predict(X_val)
        cv_scores.append(r2_score(y_val, y_pred))

    rf_final = RandomForestRegressor(n_estimators=n_estimators, max_depth=5, random_state=42, n_jobs=-1)
    rf_final.fit(X, y)
    importances = pd.Series(rf_final.feature_importances_, index=feature_cols).sort_values(ascending=False)

    return {
        "method": "random_forest",
        "cv_r2_mean": float(np.mean(cv_scores)),
        "cv_r2_std": float(np.std(cv_scores)),
        "oob_r2": rf_final.oob_score,
        "feature_importance": importances,
        "n_obs": len(y),
    }
