"""Schema and metadata models for unified feature layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from indicators import IndicatorSpec
from price_action import PriceActionEventSpec


@dataclass(slots=True)
class FeatureSchema:
    """Schema requirements for unified feature table."""

    timestamp_column: str = "timestamp"
    required_base_columns: tuple[str, ...] = (
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "volume",
    )


@dataclass(slots=True)
class FeatureBuildConfig:
    """Config-driven build request for FeatureBuilder."""

    indicator_specs: list[IndicatorSpec] = field(default_factory=list)
    price_action_specs: list[PriceActionEventSpec] = field(default_factory=list)
    include_base_columns: bool = True
    base_columns: list[str] = field(default_factory=list)
    allow_column_overwrite: bool = False
    symbol: str | None = None
    timeframe: str | None = None
    tags: list[str] = field(default_factory=list)


@dataclass(slots=True)
class FeatureMetadata:
    """Metadata describing one unified feature table artifact."""

    feature_set_id: str
    asof_timestamp: datetime
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    symbol: str | None = None
    timeframe: str | None = None
    row_count: int = 0
    column_count: int = 0
    base_columns: list[str] = field(default_factory=list)
    indicator_columns: list[str] = field(default_factory=list)
    event_columns: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    persisted_path: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def all_feature_columns(self) -> list[str]:
        """Return all non-base feature columns."""

        return [*self.indicator_columns, *self.event_columns]


@dataclass(slots=True)
class FeatureValidationReport:
    """Validation report for unified feature table checks."""

    is_valid: bool
    missing_columns: list[str] = field(default_factory=list)
    duplicate_columns: list[str] = field(default_factory=list)
    conflicting_columns: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

