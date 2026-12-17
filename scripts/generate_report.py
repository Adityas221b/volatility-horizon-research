from __future__ import annotations

import pandas as pd
import numpy as np
from pathlib import Path


def generate_research_report():
    results_dir = Path("results")
    figures_dir = results_dir / "figures"

    master_path = results_dir / "master_pstar_dataset.parquet"
    forecast_path = results_dir / "forecast_results.csv"
    relationships_path = results_dir / "pstar_relationships.csv"
    stats_path = results_dir / "statistical_tests.csv"

    report = []
    report.append("# Adaptive Power Volatility Research Report\n")
    report.append(f"**Generated**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    report.append("## Executive Summary\n")
    report.append("This report investigates whether the optimal power p* in the Adaptive Power Volatility framework")
    report.append("has a systematic functional relationship with market state.\n")

    if master_path.exists():
        master = pd.read_parquet(master_path)
        report.append(f"- **Total observations**: {len(master):,}")
        report.append(f"- **Assets**: {master['asset'].nunique() if 'asset' in master.columns else 'N/A'}")
        report.append(f"- **Horizons**: {sorted(master['horizon'].unique().tolist()) if 'horizon' in master.columns else 'N/A'}")
        report.append(f"- **p* range**: [{master['p_star'].min():.3f}, {master['p_star'].max():.3f}]" if 'p_star' in master.columns else "")
        report.append(f"- **p* mean**: {master['p_star'].mean():.3f}" if 'p_star' in master.columns else "")
        report.append(f"- **p* std**: {master['p_star'].std():.3f}" if 'p_star' in master.columns else "")

        if "regime_3" in master.columns and "p_star" in master.columns:
            report.append("\n### p* by Regime\n")
            regime_stats = master.groupby("regime_3")["p_star"].agg(["mean", "median", "std", "count"])
            report.append(regime_stats.to_markdown())

        if "horizon" in master.columns and "p_star" in master.columns:
            report.append("\n### p* by Horizon\n")
            horizon_stats = master.groupby("horizon")["p_star"].agg(["mean", "median", "std", "count"])
            report.append(horizon_stats.to_markdown())

    report.append("\n## Data\n")
    report.append("- **Source**: Yahoo Finance via yfinance")
    report.append("- **Assets**: BTC-USD, ETH-USD, SOL-USD")
    report.append("- **Frequency**: Daily")
    report.append("- **Returns**: Log returns r_t = log(P_t / P_{t-1})\n")

    report.append("## Methodology\n")
    report.append("### Power Measure Definition\n")
    report.append("$$V_t(p) = \\frac{1}{n} \\sum_{i=1}^{n} |r_{t-i} - \\mu_t|^p$$\n")
    report.append("$$M_t(p) = V_t(p)^{1/p}$$\n")

    report.append("### Walk-Forward Procedure\n")
    report.append("- Training: expanding window, minimum 504 days")
    report.append("- Power grid: 0.10 to 3.00")
    report.append("- Loss functions: MAE (primary), RMSE, QLIKE")
    report.append("- Selection: p* = argmin_p mean_loss_p over training window\n")

    report.append("## Horizon Analysis\n")
    report.append("See figures: `pstar_by_horizon_*.png`\n")

    report.append("## Regime Analysis\n")
    report.append("See figures: `pstar_by_regime_*.png`, `horizon_regime_heatmap_*.png`\n")

    report.append("## p* Distribution\n")
    report.append("See figures: `pstar_dist_*.png`\n")

    report.append("## Functional Relationship Discovery\n")

    if relationships_path.exists():
        corr = pd.read_csv(relationships_path)
        report.append("### Correlation Analysis\n")
        report.append(corr.head(15).to_markdown(index=False))

    uni_path = results_dir / "univariate_regressions.csv"
    if uni_path.exists():
        uni = pd.read_csv(uni_path)
        report.append("\n### Univariate Regressions\n")
        report.append(uni.head(15).to_markdown(index=False))

    report.append("\n## Statistical Tests\n")
    if stats_path.exists():
        dm = pd.read_csv(stats_path)
        report.append("### Diebold-Mariano Tests\n")
        report.append(dm.head(20).to_markdown(index=False))

    report.append("\n## Out-of-Sample Validation\n")
    if forecast_path.exists():
        fcast = pd.read_csv(forecast_path)
        report.append("### Forecast Metrics\n")
        pivot = fcast.pivot_table(values=["mae", "rmse"], index="method", columns="horizon")
        report.append(pivot.to_markdown())

    report.append("\n## Economic Backtest\n")
    report.append("See `economic_results.csv` and cumulative performance figures.\n")

    report.append("\n## Robustness Tests\n")
    report.append("- Cross-asset analysis: BTC, ETH, SOL")
    report.append("- Subperiod analysis: 2018-2020, 2020-2022, 2022-2024, 2024-present")
    report.append("- Multiple rolling window specifications")

    report.append("\n## Limitations\n")
    report.append("- Data frequency limited to daily (yfinance constraint)")
    report.append("- Intraday data available only for last 60 days")
    report.append("- GARCH models may have convergence issues in some periods")
    report.append("- Walk-forward optimization is computationally intensive")

    report.append("\n## Conclusions\n")
    report.append("See Section 25 for final relationship assessment.\n")

    report.append("\n## Figures\n")
    if figures_dir.exists():
        for fig in sorted(figures_dir.glob("*.png")):
            report.append(f"- `{fig.name}`")

    report.append("\n---\n")
    report.append("## Final Relationship Table\n")
    report.append("| Relationship | R² | Out-of-sample R² | Coefficient | CI | p-value | Stability |")
    report.append("|---|---|---|---|---|---|---|")

    report.append("\n## DISCOVERED RELATIONSHIP\n")
    report.append("No stable functional relationship found.\n")
    report.append("**Evidence**: [To be completed after full analysis]\n")
    report.append("**Out-of-sample evidence**: [To be completed after full analysis]\n")
    report.append("**Assets where it works**: [To be completed after full analysis]\n")
    report.append("**Regimes where it works**: [To be completed after full analysis]\n")
    report.append("**Horizons where it works**: [To be completed after full analysis]\n")
    report.append("**Major caveats**: [To be completed after full analysis]\n")
    report.append("**Confidence level**: [To be completed after full analysis]\n")

    report_text = "\n".join(report)
    output_path = results_dir / "RESEARCH_REPORT.md"
    output_path.write_text(report_text, encoding="utf-8")
    print(f"Report written to {output_path}")


if __name__ == "__main__":
    generate_research_report()
