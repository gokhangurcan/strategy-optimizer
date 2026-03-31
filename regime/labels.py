"""Regime labeling and aggregation utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from app.pandas_compat import pd
from regime.models import (
    CurrentRegimeSummary,
    RegimeDetectionConfig,
    RegimeLabel,
    RegimeSegmentLabel,
)


@dataclass(slots=True)
class RegimeLabeler:
    """Create bar-level and segment-level regime labels from market state."""

    config: RegimeDetectionConfig = field(default_factory=RegimeDetectionConfig)

    def label_bars(self, state_frame: pd.DataFrame) -> list[RegimeLabel]:
        """Create one `RegimeLabel` per row in market-state frame."""

        timestamp_col = self.config.timestamp_column
        labels: list[RegimeLabel] = []
        for row in state_frame.itertuples(index=False):
            label = self._label_row(row._asdict(), timestamp_col=timestamp_col)
            labels.append(label)
        return labels

    def labels_to_frame(self, labels: list[RegimeLabel]) -> pd.DataFrame:
        """Convert bar labels to DataFrame for storage/reporting."""

        rows = [
            {
                "timestamp": label.timestamp,
                "regime_type": label.regime_type,
                "volatility_regime": label.volatility_regime,
                "volatility_pattern": label.volatility_pattern,
                "confidence": label.confidence,
                "tags": "|".join(label.tags),
            }
            for label in labels
        ]
        return pd.DataFrame(rows)

    def label_segments(
        self,
        labels: list[RegimeLabel],
        *,
        segment_bars: int | None = None,
    ) -> list[RegimeSegmentLabel]:
        """Aggregate bar labels into fixed-size segment labels."""

        if not labels:
            return []
        segment_size = max(1, segment_bars or self.config.segment_bars)
        segments: list[RegimeSegmentLabel] = []
        for idx in range(0, len(labels), segment_size):
            chunk = labels[idx : idx + segment_size]
            if not chunk:
                continue
            segments.append(self._aggregate_chunk(chunk=chunk, segment_index=len(segments)))
        return segments

    def segments_to_frame(self, labels: list[RegimeSegmentLabel]) -> pd.DataFrame:
        """Convert segment labels to DataFrame for reporting."""

        rows = [
            {
                "segment_id": segment.segment_id,
                "start_ts": segment.start_ts,
                "end_ts": segment.end_ts,
                "bars": segment.bars,
                "dominant_regime": segment.dominant_regime,
                "dominant_volatility": segment.dominant_volatility,
                "dominant_pattern": segment.dominant_pattern,
                "confidence": segment.confidence,
                "tags": "|".join(segment.tags),
            }
            for segment in labels
        ]
        return pd.DataFrame(rows)

    def summarize_current(
        self,
        labels: list[RegimeLabel],
        *,
        asof_timestamp: datetime,
        lookback_bars: int | None = None,
    ) -> CurrentRegimeSummary:
        """Build current regime summary from recent labels."""

        window = max(1, lookback_bars or self.config.summary_lookback_bars)
        recent = labels[-window:] if labels else []
        if not recent:
            return CurrentRegimeSummary(
                asof_timestamp=asof_timestamp,
                lookback_bars=window,
                current_label=None,
                dominant_regime="range",
                dominant_volatility="normal volatility",
                dominant_pattern="neutral",
                confidence=0.0,
            )

        current = recent[-1]
        regime_dist = self._distribution([item.regime_type for item in recent])
        vol_dist = self._distribution([item.volatility_regime for item in recent])
        pattern_dist = self._distribution([item.volatility_pattern for item in recent])
        dominant_regime, regime_conf = self._dominant(regime_dist, fallback=current.regime_type)
        dominant_vol, vol_conf = self._dominant(vol_dist, fallback=current.volatility_regime)
        dominant_pattern, patt_conf = self._dominant(pattern_dist, fallback=current.volatility_pattern)
        confidence = float((regime_conf + vol_conf + patt_conf) / 3.0)

        tags = [dominant_regime, dominant_vol]
        if dominant_pattern != "neutral":
            tags.append(dominant_pattern)

        return CurrentRegimeSummary(
            asof_timestamp=asof_timestamp,
            lookback_bars=window,
            current_label=current,
            dominant_regime=dominant_regime,
            dominant_volatility=dominant_vol,
            dominant_pattern=dominant_pattern,
            confidence=confidence,
            regime_distribution=regime_dist,
            volatility_distribution=vol_dist,
            pattern_distribution=pattern_dist,
            tags=tuple(tags),
        )

    def _label_row(self, row: dict[str, object], *, timestamp_col: str) -> RegimeLabel:
        """Map market-state row to one regime label."""

        timestamp = _to_datetime(row.get(timestamp_col))
        trend_spread = _to_float(row.get("trend_spread"))
        ema_slope = _to_float(row.get("ema_slope"))
        structure_bias = _to_float(row.get("structure_bias"))

        is_bullish = (
            trend_spread >= self.config.trend_strength_threshold
            and ema_slope >= self.config.slope_threshold
            and structure_bias >= 0.0
        )
        is_bearish = (
            trend_spread <= -self.config.trend_strength_threshold
            and ema_slope <= -self.config.slope_threshold
            and structure_bias <= 0.0
        )
        if is_bullish:
            regime_type = "bullish trend"
            confidence = min(1.0, 0.5 + abs(trend_spread) + abs(ema_slope))
        elif is_bearish:
            regime_type = "bearish trend"
            confidence = min(1.0, 0.5 + abs(trend_spread) + abs(ema_slope))
        else:
            regime_type = "range"
            confidence = max(0.4, 0.8 - abs(trend_spread) - abs(ema_slope))

        is_high_vol = bool(row.get("is_high_vol", False))
        is_low_vol = bool(row.get("is_low_vol", False))
        is_squeeze = bool(row.get("is_squeeze", False))
        is_expansion = bool(row.get("is_expansion", False))

        volatility_regime = "normal volatility"
        if is_high_vol:
            volatility_regime = "high volatility"
        elif is_low_vol:
            volatility_regime = "low volatility"

        volatility_pattern = "neutral"
        if is_squeeze:
            volatility_pattern = "squeeze"
        elif is_expansion:
            volatility_pattern = "expansion"

        tags = [regime_type, volatility_regime]
        if volatility_pattern != "neutral":
            tags.append(volatility_pattern)

        return RegimeLabel(
            timestamp=timestamp,
            regime_type=regime_type,
            confidence=float(max(0.0, min(1.0, confidence))),
            volatility_regime=volatility_regime,
            volatility_pattern=volatility_pattern,
            tags=tuple(tags),
            metadata={
                "trend_spread": trend_spread,
                "ema_slope": ema_slope,
                "structure_bias": structure_bias,
                "composite_vol": _to_float(row.get("composite_vol")),
            },
        )

    def _aggregate_chunk(self, *, chunk: list[RegimeLabel], segment_index: int) -> RegimeSegmentLabel:
        """Aggregate one chunk of bar labels."""

        regime_dist = self._distribution([item.regime_type for item in chunk])
        vol_dist = self._distribution([item.volatility_regime for item in chunk])
        pattern_dist = self._distribution([item.volatility_pattern for item in chunk])
        dominant_regime, regime_conf = self._dominant(regime_dist, fallback=chunk[-1].regime_type)
        dominant_vol, vol_conf = self._dominant(vol_dist, fallback=chunk[-1].volatility_regime)
        dominant_pattern, patt_conf = self._dominant(pattern_dist, fallback=chunk[-1].volatility_pattern)
        confidence = float((regime_conf + vol_conf + patt_conf) / 3.0)

        tags = [dominant_regime, dominant_vol]
        if dominant_pattern != "neutral":
            tags.append(dominant_pattern)

        return RegimeSegmentLabel(
            segment_id=f"segment_{segment_index:04d}",
            start_ts=chunk[0].timestamp,
            end_ts=chunk[-1].timestamp,
            bars=len(chunk),
            dominant_regime=dominant_regime,
            dominant_volatility=dominant_vol,
            dominant_pattern=dominant_pattern,
            confidence=confidence,
            label_distribution=regime_dist,
            volatility_distribution=vol_dist,
            pattern_distribution=pattern_dist,
            tags=tuple(tags),
            metadata={
                "avg_bar_confidence": float(sum(item.confidence for item in chunk) / len(chunk)),
            },
        )

    def _distribution(self, values: list[str]) -> dict[str, float]:
        """Normalize frequency distribution."""

        if not values:
            return {}
        counts: dict[str, int] = {}
        for value in values:
            counts[value] = counts.get(value, 0) + 1
        total = float(len(values))
        return {key: count / total for key, count in sorted(counts.items())}

    def _dominant(self, distribution: dict[str, float], *, fallback: str) -> tuple[str, float]:
        """Return dominant label and confidence from distribution."""

        if not distribution:
            return fallback, 0.0
        key = max(distribution.items(), key=lambda item: (item[1], item[0]))[0]
        return key, float(distribution[key])


def _to_float(value: object) -> float:
    """Best-effort float cast with deterministic fallback."""

    try:
        if value is None or pd.isna(value):
            return 0.0
        return float(value)
    except Exception:
        return 0.0


def _to_datetime(value: object) -> datetime:
    """Best-effort datetime conversion for label timestamp."""

    if isinstance(value, datetime):
        return value
    if hasattr(value, "to_pydatetime"):
        return value.to_pydatetime()
    raise ValueError(f"Unsupported timestamp value for regime label: {value!r}")
