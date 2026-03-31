"""Regime-layer models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

PrimaryRegime = Literal[
    "bullish trend",
    "bearish trend",
    "range",
]
VolatilityRegime = Literal[
    "high volatility",
    "low volatility",
    "normal volatility",
]
VolatilityPattern = Literal[
    "squeeze",
    "expansion",
    "neutral",
]
SupportedRegimeTag = Literal[
    "bullish trend",
    "bearish trend",
    "range",
    "high volatility",
    "low volatility",
    "squeeze",
    "expansion",
]


@dataclass(slots=True)
class RegimeLabel:
    """Detected market regime label for one bar timestamp."""

    timestamp: datetime
    regime_type: str
    confidence: float
    volatility_regime: str = "normal volatility"
    volatility_pattern: str = "neutral"
    tags: tuple[str, ...] = field(default_factory=tuple)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RegimeCompatibility:
    """Strategy performance compatibility with the current regime context."""

    strategy_id: str
    regime_type: str
    score: float
    asof_timestamp: datetime | None = None
    context_tags: tuple[str, ...] = field(default_factory=tuple)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RegimeSegmentLabel:
    """Aggregated regime label for one segment/window."""

    segment_id: str
    start_ts: datetime
    end_ts: datetime
    bars: int
    dominant_regime: str
    dominant_volatility: str
    dominant_pattern: str
    confidence: float
    label_distribution: dict[str, float] = field(default_factory=dict)
    volatility_distribution: dict[str, float] = field(default_factory=dict)
    pattern_distribution: dict[str, float] = field(default_factory=dict)
    tags: tuple[str, ...] = field(default_factory=tuple)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CurrentRegimeSummary:
    """Current regime snapshot over recent lookback bars."""

    asof_timestamp: datetime
    lookback_bars: int
    current_label: RegimeLabel | None
    dominant_regime: str
    dominant_volatility: str
    dominant_pattern: str
    confidence: float
    regime_distribution: dict[str, float] = field(default_factory=dict)
    volatility_distribution: dict[str, float] = field(default_factory=dict)
    pattern_distribution: dict[str, float] = field(default_factory=dict)
    tags: tuple[str, ...] = field(default_factory=tuple)


@dataclass(slots=True)
class RegimeDetectionResult:
    """Combined output for bar/segment labels and current summary."""

    asof_timestamp: datetime
    bar_labels: list[RegimeLabel] = field(default_factory=list)
    segment_labels: list[RegimeSegmentLabel] = field(default_factory=list)
    current_summary: CurrentRegimeSummary | None = None
    state_columns: tuple[str, ...] = field(default_factory=tuple)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RegimeDetectionConfig:
    """Regime detection behavior and thresholds."""

    timestamp_column: str = "timestamp"
    close_column: str = "close"
    high_column: str = "high"
    low_column: str = "low"
    atr_column_candidates: tuple[str, ...] = ("atr_14", "atr_21")
    bollinger_width_candidates: tuple[str, ...] = ("bb_width_20_2", "bb_width_20_2p5", "bb_width_30_2")
    ema_fast_candidates: tuple[str, ...] = ("ema_12", "ema_20")
    ema_slow_candidates: tuple[str, ...] = ("ema_34", "ema_50", "ema_89")
    structure_bias_candidates: tuple[str, ...] = (
        "structure_bias_close_ps3",
        "structure_bias_wick_ps3",
        "structure_bias",
        "market_bias",
    )
    volatility_lookback: int = 30
    slope_lookback: int = 5
    trend_strength_threshold: float = 0.0025
    slope_threshold: float = 0.0005
    high_vol_quantile: float = 0.70
    low_vol_quantile: float = 0.30
    squeeze_quantile: float = 0.20
    expansion_quantile: float = 0.75
    summary_lookback_bars: int = 100
    segment_bars: int = 50

    def validate(self) -> None:
        """Validate detector configuration values."""

        if self.volatility_lookback <= 1:
            raise ValueError("RegimeDetectionConfig.volatility_lookback must be > 1.")
        if self.slope_lookback <= 0:
            raise ValueError("RegimeDetectionConfig.slope_lookback must be > 0.")
        for name, value in (
            ("high_vol_quantile", self.high_vol_quantile),
            ("low_vol_quantile", self.low_vol_quantile),
            ("squeeze_quantile", self.squeeze_quantile),
            ("expansion_quantile", self.expansion_quantile),
        ):
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"RegimeDetectionConfig.{name} must be in [0, 1].")
        if self.low_vol_quantile > self.high_vol_quantile:
            raise ValueError("RegimeDetectionConfig.low_vol_quantile cannot exceed high_vol_quantile.")
        if self.segment_bars <= 0:
            raise ValueError("RegimeDetectionConfig.segment_bars must be > 0.")
        if self.summary_lookback_bars <= 0:
            raise ValueError("RegimeDetectionConfig.summary_lookback_bars must be > 0.")
