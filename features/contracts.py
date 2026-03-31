"""Feature-layer interface contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from app.pandas_compat import pd
from features.models import FeatureBuildResult, FeatureBuildTelemetry, FeatureTable
from features.schemas import FeatureBuildConfig


class FeatureBuilder(Protocol):
    """Builds a unified feature table for downstream strategy logic."""

    def build(
        self,
        frame: pd.DataFrame,
        indicator_names: list[str],
        event_names: list[str],
        asof_timestamp: datetime,
    ) -> FeatureTable:
        """Return a feature table constrained by `asof_timestamp`."""

    def build_from_config(
        self,
        *,
        frame: pd.DataFrame,
        config: FeatureBuildConfig,
        asof_timestamp: datetime,
    ) -> FeatureTable:
        """Return a feature table from config-driven request."""


class FeatureTelemetryBuilder(Protocol):
    """Contracts for telemetry-rich feature generation."""

    def build_from_config_with_telemetry(
        self,
        *,
        frame: pd.DataFrame,
        config: FeatureBuildConfig,
        asof_timestamp: datetime,
        store_in_memory: bool = True,
        cache_key: str | None = None,
        cache_hit: bool = False,
        cache_miss: bool = False,
        cache_load_ms: float = 0.0,
    ) -> FeatureBuildResult:
        """Return feature table with cache/build telemetry."""

    def describe_table(
        self,
        *,
        table: FeatureTable,
        dataset_rows: int,
        source: str,
        cache_key: str | None = None,
        cache_hit: bool = False,
        cache_miss: bool = False,
        cache_load_ms: float = 0.0,
        feature_build_ms: float = 0.0,
    ) -> FeatureBuildTelemetry:
        """Return deterministic telemetry for one feature table."""
