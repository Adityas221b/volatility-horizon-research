from __future__ import annotations

import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class PowerConfig:
    grid_values: list[float] = field(default_factory=lambda: [
        0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50,
        0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95,
        1.00, 1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.35, 1.40,
        1.45, 1.50, 1.55, 1.60, 1.65, 1.70, 1.75, 1.80, 1.85,
        1.90, 1.95, 2.00, 2.10, 2.20, 2.30, 2.40, 2.50, 2.60,
        2.70, 2.80, 2.90, 3.00,
    ])
    grid_coarse_start: float = 0.10
    grid_coarse_end: float = 3.00
    grid_coarse_step: float = 0.05
    grid_fine_step: float = 0.01
    grid_fine_offset: float = 0.025


@dataclass
class DataConfig:
    assets: list[str] = field(default_factory=lambda: ["BTC-USD", "ETH-USD", "SOL-USD"])
    start_date: str = "2014-09-17"
    end_date: Optional[str] = None
    cache_dir: str = "data/raw"
    processed_dir: str = "data/processed"


@dataclass
class WalkForwardConfig:
    min_train_size: int = 504
    expanding: bool = True
    rolling_windows: list[int] = field(default_factory=lambda: [252, 504, 756])
    primary_window: int = 504
    loss_functions: list[str] = field(default_factory=lambda: ["mae", "rmse", "qlike"])
    primary_loss: str = "mae"


@dataclass
class FeatureConfig:
    vol_lookbacks: list[int] = field(default_factory=lambda: [5, 10, 14, 21, 30, 60])
    acf_lags: list[int] = field(default_factory=lambda: [1, 2, 3, 5, 10, 21])
    momentum_horizons: list[int] = field(default_factory=lambda: [1, 3, 7, 14, 30])
    ewma_lambda: float = 0.94
    jump_threshold: float = 3.0


@dataclass
class RegimeConfig:
    n_regimes_3: list[float] = field(default_factory=lambda: [0.33, 0.67])
    n_regimes_4: list[float] = field(default_factory=lambda: [0.25, 0.50, 0.75, 0.95])
    rolling_window: int = 252


@dataclass
class BacktestConfig:
    vol_target: float = 0.15
    transaction_costs_bps: list[int] = field(default_factory=lambda: [0, 2, 5, 10, 20])
    risk_free_rate: float = 0.0


@dataclass
class RobustnessConfig:
    subperiods: list[list[str]] = field(default_factory=lambda: [
        ["2018-01-01", "2020-01-01"],
        ["2020-01-01", "2022-01-01"],
        ["2022-01-01", "2024-01-01"],
        ["2024-01-01", "2026-09-14"],
    ])


@dataclass
class AppConfig:
    data: DataConfig = field(default_factory=DataConfig)
    power: PowerConfig = field(default_factory=PowerConfig)
    horizons: list[int] = field(default_factory=lambda: [1, 3, 7, 14, 30])
    regimes: RegimeConfig = field(default_factory=RegimeConfig)
    walkforward: WalkForwardConfig = field(default_factory=WalkForwardConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    baselines_fixed_p: list[float] = field(default_factory=lambda: [0.5, 1.0, 2.0])
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    robustness: RobustnessConfig = field(default_factory=RobustnessConfig)
    results_dir: str = "results"
    figures_dir: str = "results/figures"


def load_config(path: str | Path = "config/settings.yaml") -> AppConfig:
    path = Path(path)
    if not path.exists():
        return AppConfig()

    with open(path, "r") as f:
        raw = yaml.safe_load(f)

    cfg = AppConfig()

    if "data" in raw:
        cfg.data = DataConfig(**{k: v for k, v in raw["data"].items() if hasattr(cfg.data, k)})
    if "power" in raw:
        p = raw["power"]
        if "grid_values" in p:
            cfg.power.grid_values = p["grid_values"]
        for k in ["grid_coarse_start", "grid_coarse_end", "grid_coarse_step",
                   "grid_fine_step", "grid_fine_offset"]:
            if k in p:
                setattr(cfg.power, k, p[k])
    if "horizons" in raw:
        cfg.horizons = raw["horizons"]
    if "regimes" in raw:
        cfg.regimes = RegimeConfig(**{k: v for k, v in raw["regimes"].items() if hasattr(cfg.regimes, k)})
    if "walkforward" in raw:
        cfg.walkforward = WalkForwardConfig(**{k: v for k, v in raw["walkforward"].items() if hasattr(cfg.walkforward, k)})
    if "features" in raw:
        cfg.features = FeatureConfig(**{k: v for k, v in raw["features"].items() if hasattr(cfg.features, k)})
    if "baselines" in raw and "fixed_p_values" in raw["baselines"]:
        cfg.baselines_fixed_p = raw["baselines"]["fixed_p_values"]
    if "backtest" in raw:
        cfg.backtest = BacktestConfig(**{k: v for k, v in raw["backtest"].items() if hasattr(cfg.backtest, k)})
    if "robustness" in raw:
        cfg.robustness = RobustnessConfig(**{k: v for k, v in raw["robustness"].items() if hasattr(cfg.robustness, k)})
    if "output" in raw:
        cfg.results_dir = raw["output"].get("results_dir", cfg.results_dir)
        cfg.figures_dir = raw["output"].get("figures_dir", cfg.figures_dir)

    return cfg
