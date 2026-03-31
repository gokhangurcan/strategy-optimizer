"""App-level shared models and backward-compatible config aliases."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from app.config import (
    BacktestConfig as BacktestEngineConfig,
    CachePathsConfig,
    DataConfig,
    ExperimentPathsConfig,
    FeatureConfig,
    LoggingConfig,
    RuntimeConfig,
    ScoringConfig as EvaluationConfig,
    StorageConfig,
    StrategyGenerationConfig,
    WalkForwardConfig,
)


@dataclass(slots=True)
class DatasetEntry:
    """Catalog entry representing one selectable dataset."""

    symbol: str
    timeframe: str
    file_path: str
    file_type: str
    row_count: int | None = None
    detected_columns: tuple[str, ...] = (
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
    )
    delimiter: str = "\t"


@dataclass(slots=True)
class OptimizationRunConfig:
    """Runtime options for one optimizer execution."""

    asof_timestamp: datetime | None = None
    max_generations: int = 1
    max_candidates: int | None = None
    indicator_names: list[str] = field(default_factory=list)
    event_names: list[str] = field(default_factory=list)
    train_bars: int | None = None
    test_bars: int | None = None
    step_bars: int | None = None
    folds: int | None = None


@dataclass(slots=True)
class OptimizationRunStatus:
    """Progress snapshot exposed to UI or CLI polling."""

    run_id: str
    symbol: str
    timeframe: str
    start_time: datetime
    current_stage: str = "idle"
    current_generation: int = 0
    tested_strategy_count: int = 0
    best_score_so_far: float = 0.0
    status: str = "idle"
    last_updated: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    message: str = ""
    error: str | None = None
    end_time: datetime | None = None


@dataclass(slots=True)
class StrategyTableRow:
    """UI-friendly strategy summary row for sortable tables."""

    rank: int
    strategy_id: str
    family: str
    template_name: str
    symbol: str
    timeframe: str
    generation: int
    total_trades: int
    win_rate: float
    net_profit: float
    total_return: float
    profit_factor: float
    expectancy: float
    avg_trade: float
    max_drawdown: float
    recovery_factor: float
    consistency_score: float
    robustness_score: float
    final_score: float
    regime_fit_score: float | None
    last_updated: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(slots=True)
class TradeReportRow:
    """Normalized trade record for strategy detail report view."""

    fold_id: str
    trade_id: str
    side: str
    entry_ts: datetime
    exit_ts: datetime
    entry_px: float
    exit_px: float
    net_pnl: float
    return_pct: float
    exit_reason: str
    holding_bars: int
    stop_price: float | None = None
    take_profit_price: float | None = None
    regime_at_entry: str | None = None
    rule_trigger_summary: str | None = None


@dataclass(slots=True)
class ChartOverlayTrade:
    """Trade marker payload used to overlay trades on chart bars."""

    trade_id: str
    side: str
    entry_ts: datetime
    exit_ts: datetime
    entry_px: float
    exit_px: float
    net_pnl: float
    stop_price: float | None = None
    take_profit_price: float | None = None


@dataclass(slots=True)
class StrategySummaryReport:
    """Compact strategy report for detail panel header/summary blocks."""

    strategy_id: str
    symbol: str
    timeframe: str
    generation: int
    final_score: float
    metrics: dict[str, float] = field(default_factory=dict)
    score_components: dict[str, float] = field(default_factory=dict)
    quality_reasons: list[str] = field(default_factory=list)


@dataclass(slots=True)
class StrategyDetailView:
    """Full strategy detail payload for UI detail screen."""

    strategy_id: str
    symbol: str
    timeframe: str
    generation: int
    family: str
    template_name: str
    status: str
    final_score: float
    config: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    rules: dict[str, Any] = field(default_factory=dict)
    scoring_breakdown: dict[str, float] = field(default_factory=dict)
    evaluation_metrics: dict[str, float] = field(default_factory=dict)
    lineage: list[str] = field(default_factory=list)
    trade_log: list[TradeReportRow] = field(default_factory=list)
    chart_bars: list[dict[str, Any]] = field(default_factory=list)
    chart_trades: list[ChartOverlayTrade] = field(default_factory=list)
    summary_report: StrategySummaryReport | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)


__all__ = [
    "BacktestEngineConfig",
    "CachePathsConfig",
    "DataConfig",
    "DatasetEntry",
    "EvaluationConfig",
    "ExperimentPathsConfig",
    "FeatureConfig",
    "LoggingConfig",
    "OptimizationRunConfig",
    "OptimizationRunStatus",
    "RuntimeConfig",
    "StrategyDetailView",
    "StorageConfig",
    "StrategySummaryReport",
    "StrategyTableRow",
    "StrategyGenerationConfig",
    "TradeReportRow",
    "ChartOverlayTrade",
    "WalkForwardConfig",
]
