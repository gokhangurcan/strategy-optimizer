"""Evaluation-layer models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass(slots=True)
class MetricSet:
    """Normalized metric bundle used by scoring and selection layers."""

    net_profit: float = 0.0
    total_return: float = 0.0
    profit_factor: float = 0.0
    expectancy: float = 0.0
    win_rate: float = 0.0
    average_trade: float = 0.0
    average_trade_return: float = 0.0
    max_drawdown: float = 0.0
    recovery_factor: float = 0.0
    total_trades: int = 0
    segment_consistency: float = 0.0
    positive_segment_ratio: float = 0.0
    oos_performance: float = 0.0
    parameter_sensitivity: float | None = None
    parameter_stability: float = 0.5
    regime_robustness: float = 0.5
    sample_quality: float = 0.0
    robustness_proxy: float = 0.5
    diagnostics: dict[str, float] = field(default_factory=dict)

    @property
    def trade_count(self) -> int:
        """Backward-compatible alias for previous field name."""

        return self.total_trades

    def as_dict(self) -> dict[str, float | int | None]:
        """Return a dictionary representation without nested diagnostics."""

        return {
            "net_profit": self.net_profit,
            "total_return": self.total_return,
            "profit_factor": self.profit_factor,
            "expectancy": self.expectancy,
            "win_rate": self.win_rate,
            "average_trade": self.average_trade,
            "average_trade_return": self.average_trade_return,
            "max_drawdown": self.max_drawdown,
            "recovery_factor": self.recovery_factor,
            "total_trades": self.total_trades,
            "segment_consistency": self.segment_consistency,
            "positive_segment_ratio": self.positive_segment_ratio,
            "oos_performance": self.oos_performance,
            "parameter_sensitivity": self.parameter_sensitivity,
            "parameter_stability": self.parameter_stability,
            "regime_robustness": self.regime_robustness,
            "sample_quality": self.sample_quality,
            "robustness_proxy": self.robustness_proxy,
        }


@dataclass(slots=True)
class QualityFilterResult:
    """Hard quality-filter decision with detailed check report."""

    passed: bool
    reasons: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=dict)
    thresholds: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Serialize filter result for diagnostics/logging."""

        return {
            "passed": self.passed,
            "reasons": list(self.reasons),
            "checks": dict(self.checks),
            "thresholds": dict(self.thresholds),
        }


@dataclass(slots=True)
class ScoreCard:
    """Composite score and explainability payload."""

    component_scores: dict[str, float] = field(default_factory=dict)
    weighted_contributions: dict[str, float] = field(default_factory=dict)
    normalization_details: dict[str, float] = field(default_factory=dict)
    explanation: dict[str, str] = field(default_factory=dict)
    raw_score: float = 0.0
    quality_adjusted_score: float = 0.0
    leaderboard_score: float = 0.0
    pre_filter_score: float = 0.0
    post_filter_score: float = 0.0
    final_score: float = 0.0
    passed_quality_filters: bool = False
    reasons: list[str] = field(default_factory=list)


@dataclass(slots=True)
class EvaluationResult:
    """Full evaluation payload: metrics + filters + scores."""

    strategy_id: str
    fold_id: str
    asof_timestamp: datetime
    metrics: MetricSet
    quality_filter: QualityFilterResult
    score_card: ScoreCard
    diagnostics: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def passed_quality_filters(self) -> bool:
        """Expose hard-filter pass status for convenience."""

        return self.quality_filter.passed

    def to_strategy_result(
        self,
        *,
        generation: int,
        regime_performance: dict[str, float] | None = None,
        diagnostics: dict[str, Any] | None = None,
    ) -> "StrategyResult":
        """Convert evaluation payload into `StrategyResult` model."""

        from strategies.models import StrategyResult

        merged_diagnostics: dict[str, Any] = dict(self.diagnostics)
        if diagnostics:
            merged_diagnostics.update(diagnostics)
        merged_diagnostics["quality_filter"] = self.quality_filter.as_dict()
        merged_diagnostics["score_card"] = {
            "component_scores": dict(self.score_card.component_scores),
            "weighted_contributions": dict(self.score_card.weighted_contributions),
            "normalization_details": dict(self.score_card.normalization_details),
            "raw_score": self.score_card.raw_score,
            "quality_adjusted_score": self.score_card.quality_adjusted_score,
            "leaderboard_score": self.score_card.leaderboard_score,
            "pre_filter_score": self.score_card.pre_filter_score,
            "post_filter_score": self.score_card.post_filter_score,
            "final_score": self.score_card.final_score,
            "passed_quality_filters": self.score_card.passed_quality_filters,
            "reasons": list(self.score_card.reasons),
        }

        return StrategyResult(
            strategy_id=self.strategy_id,
            generation=generation,
            fold_id=self.fold_id,
            metrics={key: float(value) for key, value in self.metrics.as_dict().items() if isinstance(value, (int, float))},
            score=float(self.score_card.final_score),
            regime_performance=dict(regime_performance or {}),
            diagnostics=merged_diagnostics,
        )
