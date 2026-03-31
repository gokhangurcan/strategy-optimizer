"""Feature-layer models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from app.pandas_compat import pd
from features.schemas import FeatureMetadata


@dataclass(slots=True)
class FeatureTable:
    """Unified feature table used by strategy/backtest layers."""

    frame: pd.DataFrame
    base_columns: list[str] = field(default_factory=list)
    feature_columns: list[str] = field(default_factory=list)
    event_columns: list[str] = field(default_factory=list)
    asof_timestamp: datetime | None = None
    metadata: FeatureMetadata | None = None

    @property
    def all_columns(self) -> list[str]:
        """Return combined feature + event column names."""

        return [*self.base_columns, *self.feature_columns, *self.event_columns]


@dataclass(slots=True)
class FeatureBuildTelemetry:
    """Structured telemetry for one feature cache/build decision."""

    source: Literal["cache", "build"]
    cache_key: str | None = None
    cache_hit: bool = False
    cache_miss: bool = False
    cache_load_ms: float = 0.0
    feature_build_ms: float = 0.0
    dataset_rows: int = 0
    feature_rows: int = 0
    base_column_count: int = 0
    indicator_column_count: int = 0
    event_column_count: int = 0
    total_column_count: int = 0
    indicator_non_null_counts: dict[str, int] = field(default_factory=dict)
    event_non_zero_counts: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize feature telemetry for logs/UI payload."""

        return {
            "source": self.source,
            "cache_key": self.cache_key,
            "cache_hit": self.cache_hit,
            "cache_miss": self.cache_miss,
            "cache_load_ms": self.cache_load_ms,
            "feature_build_ms": self.feature_build_ms,
            "dataset_rows": self.dataset_rows,
            "feature_rows": self.feature_rows,
            "base_column_count": self.base_column_count,
            "indicator_column_count": self.indicator_column_count,
            "event_column_count": self.event_column_count,
            "total_column_count": self.total_column_count,
            "indicator_non_null_counts": dict(self.indicator_non_null_counts),
            "event_non_zero_counts": dict(self.event_non_zero_counts),
            "notes": list(self.notes),
        }


@dataclass(slots=True)
class FeatureBuildResult:
    """Feature table plus deterministic build/cache telemetry."""

    table: FeatureTable
    telemetry: FeatureBuildTelemetry
