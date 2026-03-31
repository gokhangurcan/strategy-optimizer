"""Regime service orchestration and compatibility scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from app.pandas_compat import pd
from app.utils import parse_datetime
from regime.detector import RegimeDetectorEngine
from regime.models import (
    CurrentRegimeSummary,
    RegimeCompatibility,
    RegimeDetectionConfig,
    RegimeDetectionResult,
    RegimeLabel,
    RegimeSegmentLabel,
)


@dataclass(slots=True)
class RegimeService:
    """Detect market regimes and compute strategy/regime compatibility maps."""

    config: RegimeDetectionConfig = field(default_factory=RegimeDetectionConfig)
    detector: RegimeDetectorEngine | None = None

    def __post_init__(self) -> None:
        """Build detector engine when not injected."""

        if self.detector is None:
            self.detector = RegimeDetectorEngine(config=self.config)

    def detect(self, frame: pd.DataFrame, asof_timestamp: datetime) -> list[RegimeLabel]:
        """Detect bar-level regimes for data up to `asof_timestamp`."""

        assert self.detector is not None
        return self.detector.detect(frame=frame, asof_timestamp=asof_timestamp)

    def detect_segments(
        self,
        frame: pd.DataFrame,
        *,
        asof_timestamp: datetime,
        segment_bars: int | None = None,
    ) -> list[RegimeSegmentLabel]:
        """Detect segment-level regimes from bar labels."""

        assert self.detector is not None
        return self.detector.detect_segments(
            frame=frame,
            asof_timestamp=asof_timestamp,
            segment_bars=segment_bars,
        )

    def summarize_current(
        self,
        frame: pd.DataFrame,
        *,
        asof_timestamp: datetime,
        lookback_bars: int | None = None,
    ) -> CurrentRegimeSummary:
        """Build current-regime summary over lookback window."""

        assert self.detector is not None
        return self.detector.summarize_current(
            frame=frame,
            asof_timestamp=asof_timestamp,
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
        """Detect historical bar/segment regimes and current summary in one call."""

        assert self.detector is not None
        return self.detector.detect_historical(
            frame=frame,
            asof_timestamp=asof_timestamp,
            segment_bars=segment_bars,
            summary_lookback_bars=summary_lookback_bars,
        )

    def analyze_compatibility(
        self,
        strategy_scores: dict[str, float],
        labels: list[RegimeLabel],
        asof_timestamp: datetime,
    ) -> list[RegimeCompatibility]:
        """Map strategy quality to current regime context deterministically."""

        asof = parse_datetime(asof_timestamp, default_tz="UTC")
        current = labels[-1] if labels else None
        current_regime = current.regime_type if current is not None else "range"
        current_volatility = current.volatility_regime if current is not None else "normal volatility"
        current_pattern = current.volatility_pattern if current is not None else "neutral"
        context_tags = tuple(current.tags) if current is not None else ("range", "normal volatility")

        out: list[RegimeCompatibility] = []
        for strategy_id in sorted(strategy_scores.keys()):
            base_score = _to_float(strategy_scores.get(strategy_id, 0.0))
            style = self._infer_style(strategy_id)
            multiplier = self._compatibility_multiplier(
                style=style,
                regime=current_regime,
                volatility=current_volatility,
                pattern=current_pattern,
            )
            score = max(0.0, base_score * multiplier)
            out.append(
                RegimeCompatibility(
                    strategy_id=strategy_id,
                    regime_type=current_regime,
                    score=score,
                    asof_timestamp=asof,
                    context_tags=context_tags,
                    metadata={
                        "base_score": base_score,
                        "style": style,
                        "multiplier": multiplier,
                        "volatility_regime": current_volatility,
                        "volatility_pattern": current_pattern,
                    },
                )
            )
        return out

    def _infer_style(self, strategy_id: str) -> str:
        """Infer broad strategy style from naming tokens."""

        key = strategy_id.lower()
        if "mean_reversion" in key or "reversion" in key or "liquidity_reversal" in key:
            return "mean_reversion"
        if "breakout" in key or "expansion" in key:
            return "breakout"
        if "trend" in key or "momentum" in key or "continuation" in key:
            return "trend"
        if "hybrid" in key:
            return "hybrid"
        return "generic"

    def _compatibility_multiplier(
        self,
        *,
        style: str,
        regime: str,
        volatility: str,
        pattern: str,
    ) -> float:
        """Compute explainable compatibility multiplier."""

        multiplier = 1.0

        if regime in {"bullish trend", "bearish trend"}:
            if style in {"trend", "breakout"}:
                multiplier *= 1.10
            elif style == "mean_reversion":
                multiplier *= 0.90
        elif regime == "range":
            if style == "mean_reversion":
                multiplier *= 1.10
            elif style in {"trend", "breakout"}:
                multiplier *= 0.90

        if volatility == "high volatility":
            if style in {"trend", "breakout"}:
                multiplier *= 1.05
            elif style == "mean_reversion":
                multiplier *= 0.95
        elif volatility == "low volatility":
            if style == "mean_reversion":
                multiplier *= 1.05
            elif style == "breakout":
                multiplier *= 0.90

        if pattern == "squeeze":
            if style == "breakout":
                multiplier *= 1.10
            elif style == "trend":
                multiplier *= 0.95
        elif pattern == "expansion":
            if style in {"trend", "breakout"}:
                multiplier *= 1.08

        return float(max(0.5, min(1.75, multiplier)))


def _to_float(value: object) -> float:
    """Best-effort float conversion with deterministic fallback."""

    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
