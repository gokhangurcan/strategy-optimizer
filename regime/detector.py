"""Regime detection orchestration over unified feature tables.

Core output levels:
1. Bar labels (`RegimeLabel`)
2. Segment labels (`RegimeSegmentLabel`)
3. Current summary (`CurrentRegimeSummary`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from app.pandas_compat import pd
from app.utils import parse_datetime
from regime.labels import RegimeLabeler
from regime.market_state import MarketStateBuilder
from regime.models import (
    CurrentRegimeSummary,
    RegimeDetectionConfig,
    RegimeDetectionResult,
    RegimeLabel,
    RegimeSegmentLabel,
)


@dataclass(slots=True)
class RegimeDetectorEngine:
    """Deterministic detector for bar/segment regime labeling."""

    config: RegimeDetectionConfig = field(default_factory=RegimeDetectionConfig)
    state_builder: MarketStateBuilder | None = None
    labeler: RegimeLabeler | None = None

    def __post_init__(self) -> None:
        """Initialize builder/labeler with shared config."""

        self.config.validate()
        if self.state_builder is None:
            self.state_builder = MarketStateBuilder(config=self.config)
        if self.labeler is None:
            self.labeler = RegimeLabeler(config=self.config)

    def detect(self, frame: pd.DataFrame, asof_timestamp: datetime) -> list[RegimeLabel]:
        """Return bar-level historical regime labels up to `asof_timestamp`."""

        state = self.build_state_frame(frame=frame, asof_timestamp=asof_timestamp)
        assert self.labeler is not None
        return self.labeler.label_bars(state)

    def detect_segments(
        self,
        frame: pd.DataFrame,
        *,
        asof_timestamp: datetime,
        segment_bars: int | None = None,
    ) -> list[RegimeSegmentLabel]:
        """Return fixed-window segment regime labels."""

        labels = self.detect(frame=frame, asof_timestamp=asof_timestamp)
        assert self.labeler is not None
        return self.labeler.label_segments(labels=labels, segment_bars=segment_bars)

    def summarize_current(
        self,
        frame: pd.DataFrame,
        *,
        asof_timestamp: datetime,
        lookback_bars: int | None = None,
    ) -> CurrentRegimeSummary:
        """Return current regime summary from recent bar labels."""

        normalized_asof = parse_datetime(asof_timestamp, default_tz="UTC")
        labels = self.detect(frame=frame, asof_timestamp=normalized_asof)
        assert self.labeler is not None
        return self.labeler.summarize_current(
            labels=labels,
            asof_timestamp=normalized_asof,
            lookback_bars=lookback_bars,
        )

    def detect_historical(
        self,
        frame: pd.DataFrame,
        *,
        asof_timestamp: datetime,
        segment_bars: int | None = None,
        summary_lookback_bars: int | None = None,
    ) -> RegimeDetectionResult:
        """Return full historical labeling bundle (bars + segments + current summary)."""

        normalized_asof = parse_datetime(asof_timestamp, default_tz="UTC")
        state = self.build_state_frame(frame=frame, asof_timestamp=normalized_asof)
        assert self.labeler is not None

        bar_labels = self.labeler.label_bars(state)
        segment_labels = self.labeler.label_segments(bar_labels, segment_bars=segment_bars)
        current_summary = self.labeler.summarize_current(
            labels=bar_labels,
            asof_timestamp=normalized_asof,
            lookback_bars=summary_lookback_bars,
        )
        return RegimeDetectionResult(
            asof_timestamp=normalized_asof,
            bar_labels=bar_labels,
            segment_labels=segment_labels,
            current_summary=current_summary,
            state_columns=tuple(str(column) for column in state.columns),
            metadata={
                "state_rows": len(state),
                "segment_bars": segment_bars or self.config.segment_bars,
                "summary_lookback_bars": summary_lookback_bars or self.config.summary_lookback_bars,
                "input_sources": dict(state.attrs.get("regime_input_columns", {})),
            },
        )

    def build_state_frame(self, frame: pd.DataFrame, *, asof_timestamp: datetime) -> pd.DataFrame:
        """Build normalized market-state frame up to and including `asof_timestamp`."""

        assert self.state_builder is not None
        normalized_asof = parse_datetime(asof_timestamp, default_tz="UTC")
        return self.state_builder.build(frame=frame, asof_timestamp=normalized_asof)

    def labels_as_frame(self, labels: list[RegimeLabel]) -> pd.DataFrame:
        """Convert bar labels to DataFrame."""

        assert self.labeler is not None
        return self.labeler.labels_to_frame(labels)

    def segments_as_frame(self, labels: list[RegimeSegmentLabel]) -> pd.DataFrame:
        """Convert segment labels to DataFrame."""

        assert self.labeler is not None
        return self.labeler.segments_to_frame(labels)

