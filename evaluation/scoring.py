"""Backward-compatible scoring and evaluation service wrappers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from backtest.models import BacktestResult
from evaluation.metrics import MetricsEngine
from evaluation.models import EvaluationResult, MetricSet, ScoreCard
from evaluation.quality_filters import HardQualityFilter, QualityFilterConfig
from evaluation.score import WeightedScoreEngine


@dataclass(slots=True)
class ScoringEngine:
    """Map metrics to component scores and final weighted score."""

    score_weights: dict[str, float] = field(default_factory=dict)
    min_trade_count: int = 80
    min_profit_factor: float = 1.1
    max_drawdown: float = 0.25
    min_sample_quality: float = 0.2
    min_positive_segment_ratio: float = 0.4
    min_expectancy: float = 0.0
    min_regime_robustness: float = 0.35
    min_parameter_stability: float = 0.35
    min_oos_performance: float = -0.10
    enforce_oos_performance: bool = True
    failed_filter_penalty_floor: float = 0.08
    score_contrast_gamma: float = 1.15
    _quality_filter: HardQualityFilter = field(init=False, repr=False)
    _score_engine: WeightedScoreEngine = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Prepare internal hard-filter and weighted score calculators."""

        self._quality_filter = HardQualityFilter(
            QualityFilterConfig(
                min_total_trades=self.min_trade_count,
                min_profit_factor=self.min_profit_factor,
                max_drawdown=self.max_drawdown,
                min_sample_quality=self.min_sample_quality,
                min_positive_segment_ratio=self.min_positive_segment_ratio,
                min_expectancy=self.min_expectancy,
                min_regime_robustness=self.min_regime_robustness,
                min_parameter_stability=self.min_parameter_stability,
                min_oos_performance=self.min_oos_performance,
                enforce_oos_performance=self.enforce_oos_performance,
            )
        )
        self._score_engine = WeightedScoreEngine(
            score_weights=dict(self.score_weights),
            failed_filter_penalty_floor=self.failed_filter_penalty_floor,
            score_contrast_gamma=self.score_contrast_gamma,
        )

    def apply_quality_filters(self, metrics: MetricSet) -> "QualityFilterResult":
        """Apply hard quality checks to metric set."""

        return self._quality_filter.apply(metrics)

    def score(self, metrics: MetricSet, asof_timestamp: datetime, fold_id: str) -> ScoreCard:
        """Score one metric set and apply hard filters."""

        _ = asof_timestamp
        _ = fold_id
        quality = self.apply_quality_filters(metrics)
        return self._score_engine.score(metrics, quality_filter=quality)


@dataclass(slots=True)
class EvaluationService:
    """Orchestrate metrics + scoring for one strategy/fold result."""

    metrics_engine: MetricsEngine
    scoring_engine: ScoringEngine

    def evaluate(self, result: BacktestResult, asof_timestamp: datetime, fold_id: str) -> ScoreCard:
        """Compatibility API: return score card only."""

        return self.evaluate_result(result=result, asof_timestamp=asof_timestamp, fold_id=fold_id).score_card

    def evaluate_result(self, result: BacktestResult, asof_timestamp: datetime, fold_id: str) -> EvaluationResult:
        """Extended API: return full evaluation payload."""

        metrics = self.metrics_engine.compute(result=result, asof_timestamp=asof_timestamp, fold_id=fold_id)
        quality = self.scoring_engine.apply_quality_filters(metrics)
        score_card = self.scoring_engine.score(metrics=metrics, asof_timestamp=asof_timestamp, fold_id=fold_id)
        return EvaluationResult(
            strategy_id=result.strategy_id,
            fold_id=fold_id,
            asof_timestamp=asof_timestamp,
            metrics=metrics,
            quality_filter=quality,
            score_card=score_card,
            diagnostics={
                "hard_filter_report": quality.as_dict(),
            },
        )
