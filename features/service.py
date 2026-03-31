"""Feature assembly service."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from time import perf_counter
from typing import Literal, Sequence

from app.pandas_compat import pd
from features.feature_builder import UnifiedFeatureBuilder
from features.feature_store import FeatureStore
from features.models import FeatureBuildResult, FeatureBuildTelemetry, FeatureTable
from features.schemas import FeatureBuildConfig
from indicators.service import IndicatorService
from price_action.service import PriceActionService


@dataclass(slots=True)
class FeatureService:
    """Combines indicator and price-action outputs into one table."""

    indicator_service: IndicatorService
    price_action_service: PriceActionService
    builder: UnifiedFeatureBuilder | None = None
    store: FeatureStore = field(default_factory=FeatureStore)

    def __post_init__(self) -> None:
        """Initialize default builder when not provided."""

        if self.builder is None:
            self.builder = UnifiedFeatureBuilder(
                indicator_service=self.indicator_service,
                price_action_service=self.price_action_service,
            )

    def build_feature_table(
        self,
        frame: pd.DataFrame,
        indicator_names: Sequence[str],
        event_names: Sequence[str],
        asof_timestamp: datetime,
    ) -> FeatureTable:
        """Backward-compatible API for building unified features."""

        assert self.builder is not None
        table = self.builder.build(
            frame=frame,
            indicator_names=indicator_names,
            event_names=event_names,
            asof_timestamp=asof_timestamp,
        )
        self.store.put(table)
        return table

    def build_from_config(
        self,
        *,
        frame: pd.DataFrame,
        config: FeatureBuildConfig,
        asof_timestamp: datetime,
        store_in_memory: bool = True,
    ) -> FeatureTable:
        """Config-driven unified feature build API."""

        assert self.builder is not None
        table = self.builder.build_from_config(
            frame=frame,
            config=config,
            asof_timestamp=asof_timestamp,
        )
        if store_in_memory:
            self.store.put(table)
        return table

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
        """Build feature table and emit deterministic telemetry payload."""

        started = perf_counter()
        table = self.build_from_config(
            frame=frame,
            config=config,
            asof_timestamp=asof_timestamp,
            store_in_memory=store_in_memory,
        )
        elapsed_ms = max(0.0, (perf_counter() - started) * 1000.0)
        telemetry = self.describe_table(
            table=table,
            dataset_rows=len(frame),
            source="build",
            cache_key=cache_key,
            cache_hit=cache_hit,
            cache_miss=cache_miss,
            cache_load_ms=cache_load_ms,
            feature_build_ms=elapsed_ms,
        )
        return FeatureBuildResult(table=table, telemetry=telemetry)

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
        notes: Sequence[str] | None = None,
    ) -> FeatureBuildTelemetry:
        """Generate compact feature telemetry for cache/build observability."""

        indicator_counts: dict[str, int] = {}
        for column in table.feature_columns:
            values = pd.to_numeric(table.frame[column], errors="coerce")
            indicator_counts[column] = int(values.notna().sum())

        event_counts: dict[str, int] = {}
        for column in table.event_columns:
            values = pd.to_numeric(table.frame[column], errors="coerce").fillna(0.0)
            event_counts[column] = int((values != 0.0).sum())

        resolved_source: Literal["cache", "build"] = "cache" if str(source).lower() == "cache" else "build"
        return FeatureBuildTelemetry(
            source=resolved_source,
            cache_key=cache_key,
            cache_hit=bool(cache_hit),
            cache_miss=bool(cache_miss),
            cache_load_ms=max(0.0, float(cache_load_ms)),
            feature_build_ms=max(0.0, float(feature_build_ms)),
            dataset_rows=int(dataset_rows),
            feature_rows=int(len(table.frame)),
            base_column_count=int(len(table.base_columns)),
            indicator_column_count=int(len(table.feature_columns)),
            event_column_count=int(len(table.event_columns)),
            total_column_count=int(len(table.frame.columns)),
            indicator_non_null_counts=indicator_counts,
            event_non_zero_counts=event_counts,
            notes=[] if notes is None else [str(item) for item in notes],
        )
