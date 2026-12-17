"""Fixed-rule audit for BTC p(h)=0.960*h**(-0.136).

This script intentionally never estimates either coefficient.  It evaluates the
rule on the stored expanding-window walk-forward BTC observations, writes a
row-level audit CSV and a compact summary CSV, and creates the requested plots.
"""
from pathlib import Path
import json
import sys
import os

import numpy as np
import pandas as pd
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent.parent / ".matplotlib"))
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.features.power_measures import compute_M_single

RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
HORIZONS = [1, 3, 7, 14, 30]


def metric_block(actual, predicted):
    error = actual - predicted
    squared = error ** 2
    ss_tot = np.sum((actual - actual.mean()) ** 2)
    r2 = np.nan if ss_tot == 0 else 1 - np.sum(squared) / ss_tot
    corr = np.nan if len(actual) < 2 or np.std(actual) == 0 or np.std(predicted) == 0 else np.corrcoef(actual, predicted)[0, 1]
    return {
        "N": len(actual), "MAE": np.abs(error).mean(), "RMSE": np.sqrt(squared.mean()),
        "ME_Bias_actual_minus_pred": error.mean(), "MaxAE": np.abs(error).max(),
        "max_overprediction": (predicted - actual).max(),
        "max_underprediction": error.max(), "R2": r2, "Pearson_correlation": corr,
    }


def qlike(forecast, realized):
    # Same scale convention as the project's forecast metric module.
    f = np.maximum(forecast, 1e-300)
    r = np.maximum(realized, 1e-300)
    return np.mean(np.log(f ** 2 / r) + r / f ** 2)


def svg_timeseries(audit, value_col, filename, title, zero_line=False):
    """Dependency-free SVG plot: one aligned panel per horizon."""
    width, height, left, right, top, bottom = 1300, 1200, 95, 25, 60, 45
    panel_h = (height - top - bottom) / len(HORIZONS)
    x0, x1 = audit.timestamp.min().value, audit.timestamp.max().value
    vals = audit[value_col]
    y0, y1 = float(vals.min()), float(vals.max())
    if value_col == "p_star":
        y0 = min(y0, float(audit.p_pred.min()))
        y1 = max(y1, float(audit.p_pred.max()))
    if zero_line:
        y0, y1 = min(y0, 0), max(y1, 0)
    pad = max((y1 - y0) * .08, .03)
    y0, y1 = y0 - pad, y1 + pad
    def xp(x): return left + (x - x0) / (x1 - x0) * (width - left - right)
    def yp(y, panel): return top + panel * panel_h + (y1 - y) / (y1 - y0) * (panel_h - 26)
    pieces = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="white"/>', f'<text x="{width/2}" y="28" text-anchor="middle" font-family="Arial" font-size="20" font-weight="bold">{title}</text>']
    for j, h in enumerate(HORIZONS):
        sub = audit[audit.horizon == h]
        base = top + j * panel_h
        pieces.append(f'<line x1="{left}" y1="{base+panel_h-26}" x2="{width-right}" y2="{base+panel_h-26}" stroke="#444"/>')
        pieces.append(f'<text x="14" y="{base+panel_h/2}" font-family="Arial" font-size="16">h={h}</text>')
        if zero_line:
            y = yp(0, j); pieces.append(f'<line x1="{left}" y1="{y}" x2="{width-right}" y2="{y}" stroke="#222" stroke-width="1"/>')
        points = ' '.join(f'{xp(t.value):.2f},{yp(v,j):.2f}' for t, v in zip(sub.timestamp, sub[value_col]))
        pieces.append(f'<polyline points="{points}" fill="none" stroke="#1f77b4" stroke-width="1"/>')
        if value_col == "p_star":
            y = yp(float(sub.p_pred.iloc[0]), j)
            pieces.append(f'<line x1="{left}" y1="{y}" x2="{width-right}" y2="{y}" stroke="#d62728" stroke-width="2" stroke-dasharray="7,5"/>')
    pieces.append(f'<text x="{width/2}" y="{height-12}" text-anchor="middle" font-family="Arial" font-size="14">Validation timestamp</text></svg>')
    (FIGURES / filename).write_text(''.join(pieces), encoding="utf-8")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    master = pd.read_parquet(RESULTS / "master_pstar_dataset.parquet")
    audit = master[(master["asset"] == "BTC-USD") & (master["window_type"] == "expanding")].copy()
    audit = audit[audit["horizon"].isin(HORIZONS)].dropna(subset=["timestamp", "p_star", "time_index", "realized_target"])
    audit["timestamp"] = pd.to_datetime(audit["timestamp"])
    audit = audit.sort_values(["timestamp", "horizon"]).reset_index(drop=True)
    audit["p_pred"] = 0.960 * audit["horizon"].astype(float) ** (-0.136)
    audit["error"] = audit["p_star"] - audit["p_pred"]
    audit["abs_error"] = audit["error"].abs()
    audit["squared_error"] = audit["error"] ** 2

    overall = metric_block(audit["p_star"].to_numpy(), audit["p_pred"].to_numpy())
    by_h = []
    for h, sub in audit.groupby("horizon", sort=True):
        row = {"Horizon": h, "Pred p": sub["p_pred"].iloc[0], "Actual Mean": sub["p_star"].mean(), "Actual Std": sub["p_star"].std(ddof=1)}
        row.update(metric_block(sub["p_star"].to_numpy(), sub["p_pred"].to_numpy()))
        # With a constant prediction at one horizon, correlation is undefined.
        row["Pearson_correlation"] = np.nan
        by_h.append(row)
    by_h = pd.DataFrame(by_h)

    errors = audit["error"]
    abs_errors = audit["abs_error"]
    distribution = {
        "error": {"min": errors.min(), "p25": errors.quantile(.25), "median": errors.median(), "p75": errors.quantile(.75), "max": errors.max()},
        "absolute_error": {"min": abs_errors.min(), "p25": abs_errors.quantile(.25), "median": abs_errors.median(), "p75": abs_errors.quantile(.75), "max": abs_errors.max()},
        "within_threshold_pct": {str(x): float((abs_errors < x).mean() * 100) for x in [.05, .10, .20, .30, .50]},
    }

    regimes = pd.DataFrame([
        (1, "HIGH", 1.081), (1, "LOW", .868), (1, "NORMAL", .718),
        (7, "HIGH", .747), (7, "LOW", .817), (7, "NORMAL", .647),
        (30, "HIGH", .519), (30, "LOW", .650), (30, "NORMAL", .464),
    ], columns=["Horizon", "Regime", "Reported actual p*"])
    regimes["Formula p"] = .960 * regimes["Horizon"] ** (-.136)
    regimes["Error actual_minus_formula"] = regimes["Reported actual p*"] - regimes["Formula p"]
    regimes["Abs error"] = regimes["Error actual_minus_formula"].abs()

    # Optional forecast bridge: exactly the timestamps in the audited rows and a
    # 252-day history as used by the project's adaptive forecast implementation.
    raw = pd.read_parquet(ROOT / "data" / "processed" / "BTC_USD.parquet")
    returns = raw["log_return"].to_numpy()
    rows = []
    for row in audit.itertuples(index=False):
        t = int(row.time_index)
        if t < 252 or t + int(row.horizon) >= len(returns):
            continue
        window = returns[t - 252:t]
        mu = window.mean()
        realized = row.realized_target
        for name, p in [("horizon_power", row.p_pred), ("fixed_p0.5", .5), ("fixed_p1.0", 1.), ("fixed_p2.0", 2.), ("oracle_walkforward_pstar", row.p_star)]:
            forecast = compute_M_single(window, mu, p)
            rows.append({"method": name, "timestamp": row.timestamp, "horizon": row.horizon, "forecast": forecast, "realized": realized})
    forecasts = pd.DataFrame(rows)
    # The existing equation model is retained as a distinct legacy comparator;
    # it is not treated as equivalent to this fixed horizon-only rule.
    legacy = pd.read_csv(RESULTS / "forecast_BTC-USD_equation_pstar.csv", parse_dates=["timestamp"])
    audit_keys = audit[["timestamp", "horizon"]]
    legacy = legacy.merge(audit_keys, on=["timestamp", "horizon"], how="inner")
    legacy = legacy.rename(columns={"forecast": "forecast", "realized": "realized"})
    legacy["method"] = "previous_equation_pstar"
    forecasts = pd.concat([forecasts, legacy[["method", "timestamp", "horizon", "forecast", "realized"]]], ignore_index=True)
    forecast_summary = forecasts.groupby(["method", "horizon"], as_index=False).apply(
        lambda x: pd.Series({"N": len(x), "MAE": np.abs(x.forecast - x.realized).mean(), "RMSE": np.sqrt(np.mean((x.forecast - x.realized) ** 2)), "QLIKE": qlike(x.forecast.to_numpy(), x.realized.to_numpy())}), include_groups=False
    ).reset_index(drop=True)
    forecast_overall = forecasts.groupby("method", as_index=False).apply(
        lambda x: pd.Series({"N": len(x), "MAE": np.abs(x.forecast - x.realized).mean(), "RMSE": np.sqrt(np.mean((x.forecast - x.realized) ** 2)), "QLIKE": qlike(x.forecast.to_numpy(), x.realized.to_numpy())}), include_groups=False
    ).reset_index(drop=True)

    audit.to_csv(RESULTS / "btc_horizon_power_law_observation_results.csv", index=False)
    by_h.to_csv(RESULTS / "btc_horizon_power_law_by_horizon.csv", index=False)
    regimes.to_csv(RESULTS / "btc_horizon_power_law_regime_check.csv", index=False)
    forecast_summary.to_csv(RESULTS / "btc_horizon_power_law_forecast_metrics.csv", index=False)
    forecast_overall.to_csv(RESULTS / "btc_horizon_power_law_forecast_metrics_overall.csv", index=False)
    worst = audit.nlargest(20, "abs_error")[["timestamp", "horizon", "p_star", "p_pred", "error", "abs_error"]].copy()
    worst.insert(0, "Rank", range(1, len(worst) + 1))
    worst.to_csv(RESULTS / "btc_horizon_power_law_worst_20.csv", index=False)

    summary = {"formula": "p(h) = 0.960*h**(-0.136)", "dataset": {"asset": "BTC-USD", "window_type": "expanding", "date_start": str(audit.timestamp.min().date()), "date_end": str(audit.timestamp.max().date()), "observations": len(audit)}, "overall": overall, "error_distribution": distribution, "per_horizon": by_h.to_dict(orient="records"), "regime_check": regimes.to_dict(orient="records"), "forecast_overall": forecast_overall.to_dict(orient="records")}
    (RESULTS / "btc_horizon_power_law_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    svg_timeseries(audit, "p_star", "btc_horizon_power_actual_vs_predicted.svg", "BTC: actual walk-forward p* vs fixed horizon-power rule")
    svg_timeseries(audit, "error", "btc_horizon_power_error_over_time.svg", "BTC: p* error (actual − fixed horizon-power prediction)", zero_line=True)

    # PNG counterparts include markers as requested and are easier to inspect.
    fig, axes = plt.subplots(len(HORIZONS), 1, figsize=(13, 12), sharex=True)
    for ax, h in zip(axes, HORIZONS):
        sub = audit[audit.horizon == h]
        ax.plot(sub.timestamp, sub.p_star, color="black", lw=.6, marker=".", markersize=1.5, label="Actual walk-forward p*")
        ax.axhline(sub.p_pred.iloc[0], color="#d62728", ls="--", lw=1.4, label="Fixed horizon-power prediction")
        ax.set_ylabel(f"h={h}\np*"); ax.grid(alpha=.25)
    axes[0].legend(ncol=2, loc="upper right"); axes[-1].set_xlabel("Validation timestamp")
    fig.suptitle("BTC: actual walk-forward p* vs fixed horizon-power rule", y=.995); fig.tight_layout()
    fig.savefig(FIGURES / "btc_horizon_power_actual_vs_predicted.png", dpi=180); plt.close(fig)
    fig, axes = plt.subplots(len(HORIZONS), 1, figsize=(13, 12), sharex=True)
    for ax, h in zip(axes, HORIZONS):
        sub = audit[audit.horizon == h]
        ax.plot(sub.timestamp, sub.error, color="#1f77b4", lw=.6, marker=".", markersize=1.5)
        ax.axhline(0, color="black", lw=.8); ax.set_ylabel(f"h={h}\nerror"); ax.grid(alpha=.25)
    axes[-1].set_xlabel("Validation timestamp")
    fig.suptitle("BTC: p* error (actual − fixed horizon-power prediction)", y=.995); fig.tight_layout()
    fig.savefig(FIGURES / "btc_horizon_power_error_over_time.png", dpi=180); plt.close(fig)

    print("OVERALL", json.dumps(overall, indent=2))
    print("BY HORIZON\n", by_h.to_string(index=False))
    print("DISTRIBUTION", json.dumps(distribution, indent=2))
    print("REGIMES\n", regimes.to_string(index=False))
    print("FORECAST OVERALL\n", forecast_overall.to_string(index=False))
    print("WORST 20\n", worst.to_string(index=False))


if __name__ == "__main__":
    main()
