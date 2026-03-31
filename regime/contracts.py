"""Regime interface contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from app.pandas_compat import pd
from regime.models import CurrentRegimeSummary, RegimeCompatibility, RegimeDetectionResult, RegimeLabel, RegimeSegmentLabel


class RegimeDetector(Protocol):
    """Detects market regimes from features/prices."""

    def detect(self, frame: pd.DataFrame, asof_timestamp: datetime) -> list[RegimeLabel]:
        """Return ordered regime labels."""

    def detect_segments(
        self,
        frame: pd.DataFrame,
        *,
        asof_timestamp: datetime,
        segment_bars: int | None = None,
    ) -> list[RegimeSegmentLabel]:
        """Return ordered segment regime labels."""

    def summarize_current(
        self,
        frame: pd.DataFrame,
        *,
        asof_timestamp: datetime,
        lookback_bars: int | None = None,
    ) -> CurrentRegimeSummary:
        """Return current regime summary."""

    def detect_historical(
        self,
        frame: pd.DataFrame,
        *,
        asof_timestamp: datetime,
        segment_bars: int | None = None,
        summary_lookback_bars: int | None = None,
    ) -> RegimeDetectionResult:
        """Return complete historical detection bundle."""


class RegimeCompatibilityAnalyzer(Protocol):
    """Evaluates strategy/regime compatibility."""

    def analyze(
        self,
        strategy_scores: dict[str, float],
        labels: list[RegimeLabel],
        asof_timestamp: datetime,
    ) -> list[RegimeCompatibility]:
        """Return compatibility scores per strategy/regime pair."""
