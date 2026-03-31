"""Shared constants used across strategy optimizer modules."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType
from typing import Final, Mapping

APP_NAME: Final[str] = "strategy_optimizer"
DEFAULT_TIMEZONE: Final[str] = "UTC"
DEFAULT_TIMESTAMP_COLUMN: Final[str] = "timestamp"

OHLCV_COLUMNS: Final[tuple[str, ...]] = (
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
)

DEFAULT_BACKTEST_PARAMS: Final[Mapping[str, float | str]] = MappingProxyType(
    {
        "fees": 0.0004,
        "slippage_bps": 2.0,
        "leverage": 1.0,
        "position_sizing": "fixed_fractional",
        "initial_capital": 10000.0,
    }
)

DEFAULT_SCORING_WEIGHTS: Final[Mapping[str, float]] = MappingProxyType(
    {
        "profitability": 0.30,
        "risk": 0.25,
        "consistency": 0.20,
        "robustness": 0.15,
        "sample_quality": 0.10,
    }
)

DEFAULT_DATA_PATHS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "root_dir": "data",
        "raw_dir": "data/raw",
        "cleaned_dir": "data/cleaned",
        "interim_dir": "data/interim",
        "feature_store_dir": "artifacts/features",
    }
)

DEFAULT_EXPERIMENT_PATHS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "root_dir": "artifacts/experiments",
        "runs_dir": "artifacts/experiments/runs",
        "reports_dir": "artifacts/experiments/reports",
        "checkpoints_dir": "artifacts/experiments/checkpoints",
    }
)

DEFAULT_CACHE_PATHS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "root_dir": "artifacts/cache",
        "feature_cache_dir": "artifacts/cache/features",
        "backtest_cache_dir": "artifacts/cache/backtest",
        "regime_cache_dir": "artifacts/cache/regime",
    }
)

DEFAULT_RESULTS_DIR: Final[Path] = Path("artifacts/results")
DEFAULT_LOG_DIR: Final[Path] = Path("artifacts/logs")

