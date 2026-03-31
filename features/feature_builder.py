"""Config-driven unified feature table builder."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Sequence

from app.pandas_compat import pd
from app.utils import fingerprint_payload, parse_datetime
from features.models import FeatureTable
from features.schemas import FeatureBuildConfig, FeatureMetadata, FeatureSchema
from features.validators import FeatureValidationError, FeatureValidator
from indicators import IndicatorService, IndicatorSpec
from price_action import PriceActionEventSpec, PriceActionService


@dataclass(slots=True)
class UnifiedFeatureBuilder:
    """Build unified feature table from OHLCV + indicator + price action outputs."""

    indicator_service: IndicatorService
    price_action_service: PriceActionService
    schema: FeatureSchema = field(default_factory=FeatureSchema)
    validator: FeatureValidator | None = None

    def __post_init__(self) -> None:
        """Initialize validator when omitted."""

        if self.validator is None:
            self.validator = FeatureValidator(schema=self.schema)

    def build(
        self,
        frame: pd.DataFrame,
        indicator_names: Sequence[str],
        event_names: Sequence[str],
        asof_timestamp: datetime,
    ) -> FeatureTable:
        """Compatibility build API for existing service usage."""

        config = FeatureBuildConfig(
            indicator_specs=[IndicatorSpec(name=name) for name in indicator_names],
            price_action_specs=[PriceActionEventSpec(name=name) for name in event_names],
            include_base_columns=True,
        )
        return self.build_from_config(frame=frame, config=config, asof_timestamp=asof_timestamp)

    def build_from_config(
        self,
        *,
        frame: pd.DataFrame,
        config: FeatureBuildConfig,
        asof_timestamp: datetime,
    ) -> FeatureTable:
        """Build unified feature table using explicit config object."""

        assert self.validator is not None
        self.validator.validate_base_frame(frame)

        base_slice = self._slice_until_asof(frame, asof_timestamp=asof_timestamp)
        base_columns = self._resolve_base_columns(base_slice, config)
        base_frame = base_slice[base_columns].copy() if config.include_base_columns else pd.DataFrame(index=base_slice.index)

        indicator_frame = self.indicator_service.compute_many(
            names=config.indicator_specs,
            frame=base_slice,
            asof_timestamp=asof_timestamp,
        )
        event_frame = self.price_action_service.detect_many(
            names=config.price_action_specs,
            frame=base_slice,
            asof_timestamp=asof_timestamp,
        )

        report = self.validator.validate_merge(
            base_frame=base_frame,
            indicator_frame=indicator_frame,
            event_frame=event_frame,
            allow_column_overwrite=config.allow_column_overwrite,
        )
        if not report.is_valid:
            raise FeatureValidationError(
                f"Feature merge validation failed: issues={report.issues}, "
                f"duplicates={report.duplicate_columns}, conflicts={report.conflicting_columns}"
            )

        merged = pd.concat([base_frame, indicator_frame, event_frame], axis=1)
        if config.allow_column_overwrite and merged.columns.duplicated().any():
            merged = merged.loc[:, ~merged.columns.duplicated(keep="last")]

        indicator_columns = list(indicator_frame.columns)
        event_columns = list(event_frame.columns)
        metadata = self._build_metadata(
            merged=merged,
            base_columns=base_columns if config.include_base_columns else [],
            indicator_columns=indicator_columns,
            event_columns=event_columns,
            config=config,
            asof_timestamp=asof_timestamp,
        )
        return FeatureTable(
            frame=merged,
            base_columns=base_columns if config.include_base_columns else [],
            feature_columns=indicator_columns,
            event_columns=event_columns,
            asof_timestamp=asof_timestamp,
            metadata=metadata,
        )

    def _slice_until_asof(self, frame: pd.DataFrame, *, asof_timestamp: datetime) -> pd.DataFrame:
        """Trim frame to rows up to and including asof timestamp."""

        timestamp_col = self.schema.timestamp_column
        ts = pd.to_datetime(frame[timestamp_col], errors="raise", utc=True)
        asof = parse_datetime(asof_timestamp, default_tz="UTC")
        asof_utc = pd.Timestamp(asof).tz_convert("UTC")
        sliced = frame.loc[ts <= asof_utc].copy()
        sliced[timestamp_col] = ts.loc[ts <= asof_utc]
        return sliced

    def _resolve_base_columns(self, frame: pd.DataFrame, config: FeatureBuildConfig) -> list[str]:
        """Resolve base column list from schema/config with validation."""

        if config.base_columns:
            missing = [column for column in config.base_columns if column not in frame.columns]
            if missing:
                raise FeatureValidationError(f"Requested base columns are missing: {missing}")
            return list(config.base_columns)
        return [column for column in self.schema.required_base_columns if column in frame.columns]

    def _build_metadata(
        self,
        *,
        merged: pd.DataFrame,
        base_columns: list[str],
        indicator_columns: list[str],
        event_columns: list[str],
        config: FeatureBuildConfig,
        asof_timestamp: datetime,
    ) -> FeatureMetadata:
        """Build deterministic metadata model for unified feature table."""

        feature_set_id = self._build_feature_set_id(
            asof_timestamp=asof_timestamp,
            columns=list(merged.columns),
            symbol=config.symbol,
            timeframe=config.timeframe,
        )
        return FeatureMetadata(
            feature_set_id=feature_set_id,
            asof_timestamp=asof_timestamp,
            symbol=config.symbol,
            timeframe=config.timeframe,
            row_count=len(merged),
            column_count=len(merged.columns),
            base_columns=base_columns,
            indicator_columns=indicator_columns,
            event_columns=event_columns,
            tags=list(config.tags),
            extra={
                "indicator_request_count": len(config.indicator_specs),
                "price_action_request_count": len(config.price_action_specs),
            },
        )

    def _build_feature_set_id(
        self,
        *,
        asof_timestamp: datetime,
        columns: list[str],
        symbol: str | None,
        timeframe: str | None,
    ) -> str:
        """Create deterministic feature set id from key metadata."""

        fp = fingerprint_payload(
            {
                "asof_timestamp": asof_timestamp.isoformat(),
                "columns": columns,
                "symbol": symbol,
                "timeframe": timeframe,
            }
        )
        return f"feat_{fp[:16]}"

