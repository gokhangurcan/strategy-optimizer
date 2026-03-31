"""Storage-layer models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass(slots=True)
class StrategyResultRecord:
    """Backward-compatible normalized record for generic result stores."""

    strategy_id: str
    generation: int
    fold_id: str
    asof_timestamp: datetime
    metrics: dict[str, float] = field(default_factory=dict)
    final_score: float = 0.0
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class StrategyRecord:
    """Persistent strategy definition + lineage record."""

    strategy_id: str
    strategy_hash: str
    family: str
    template_name: str
    generation: int = 0
    parent_id: str | None = None
    lineage: list[str] = field(default_factory=list)
    config_payload: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(slots=True)
class EvaluationRecord:
    """Persistent evaluation result row."""

    strategy_id: str
    fold_id: str
    asof_timestamp: datetime
    final_score: float
    pre_filter_score: float
    post_filter_score: float
    passed_quality_filters: bool
    metrics: dict[str, float | int | None] = field(default_factory=dict)
    component_scores: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    row_id: int | None = None


@dataclass(slots=True)
class GenerationRecord:
    """Persistent generation-history event."""

    generation: int
    strategy_id: str
    status: str
    parent_id: str | None = None
    final_score: float | None = None
    passed_quality_filters: bool | None = None
    asof_timestamp: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    row_id: int | None = None


@dataclass(slots=True)
class HistoricalPerformancePoint:
    """Flattened historical performance point for one strategy-time."""

    strategy_id: str
    fold_id: str
    asof_timestamp: datetime
    final_score: float
    net_profit: float
    total_return: float
    max_drawdown: float
    total_trades: int


@dataclass(slots=True)
class FeatureArtifactRecord:
    """Feature artifact metadata tracked by storage IO layer."""

    feature_set_id: str
    frame_path: str
    metadata_path: str
    file_format: str
    asof_timestamp: datetime | None = None
    row_count: int = 0
    column_count: int = 0
    symbol: str | None = None
    timeframe: str | None = None
    base_columns: list[str] = field(default_factory=list)
    feature_columns: list[str] = field(default_factory=list)
    event_columns: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
