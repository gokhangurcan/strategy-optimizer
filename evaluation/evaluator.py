"""High-level evaluation orchestrator."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from backtest.models import BacktestResult
from evaluation.metrics_consistency import ConsistencyMetricsCalculator
from evaluation.metrics_profit import ProfitabilityMetricsCalculator
from evaluation.metrics_regime import RegimeMetricsCalculator
from evaluation.metrics_risk import RiskMetricsCalculator
from evaluation.metrics_sample_quality import SampleQualityMetricsCalculator
from evaluation.models import EvaluationResult, MetricSet
from evaluation.quality_filters import HardQualityFilter, QualityFilterConfig
from evaluation.score import WeightedScoreEngine


@dataclass(slots=True)
class StrategyEvaluator:
    """Compute metrics, apply hard filters, and produce final weighted score."""

    profit_metrics: ProfitabilityMetricsCalculator = field(default_factory=ProfitabilityMetricsCalculator)
    risk_metrics: RiskMetricsCalculator = field(default_factory=RiskMetricsCalculator)
    consistency_metrics: ConsistencyMetricsCalculator = field(default_factory=ConsistencyMetricsCalculator)
    regime_metrics: RegimeMetricsCalculator = field(default_factory=RegimeMetricsCalculator)
    sample_quality_metrics: SampleQualityMetricsCalculator = field(default_factory=SampleQualityMetricsCalculator)
    quality_filter: HardQualityFilter = field(default_factory=HardQualityFilter)
    score_engine: WeightedScoreEngine = field(default_factory=WeightedScoreEngine)

    def compute_metrics(self, result: BacktestResult) -> MetricSet:
        """Build `MetricSet` from backtest result and optional metadata hints."""

        profitability = self.profit_metrics.compute(result)
        risk = self.risk_metrics.compute(
            result,
            net_profit=float(profitability["net_profit"]),
            total_return=float(profitability["total_return"]),
        )
        consistency = self.consistency_metrics.compute(result)
        regime = self.regime_metrics.compute(result)
        sample_quality = self.sample_quality_metrics.compute(
            result,
            total_trades=int(profitability["total_trades"]),
            win_rate=float(profitability["win_rate"]),
        )

        diagnostics = {
            key: float(value)
            for key, value in {**profitability, **sample_quality}.items()
            if isinstance(value, (int, float))
        }
        metrics = MetricSet(
            net_profit=float(profitability["net_profit"]),
            total_return=float(profitability["total_return"]),
            profit_factor=float(profitability["profit_factor"]),
            expectancy=float(profitability["expectancy"]),
            win_rate=float(profitability["win_rate"]),
            average_trade=float(profitability["average_trade"]),
            average_trade_return=float(profitability["average_trade_return"]),
            max_drawdown=float(risk["max_drawdown"]),
            recovery_factor=float(risk["recovery_factor"]),
            total_trades=int(profitability["total_trades"]),
            segment_consistency=float(consistency["segment_consistency"]),
            positive_segment_ratio=float(consistency["positive_segment_ratio"]),
            oos_performance=float(consistency["oos_performance"]),
            parameter_sensitivity=(
                float(regime["parameter_sensitivity"])
                if regime["parameter_sensitivity"] is not None
                else None
            ),
            parameter_stability=float(regime["parameter_stability"]),
            regime_robustness=float(regime["regime_robustness"]),
            sample_quality=float(sample_quality["sample_quality"]),
            robustness_proxy=float(regime["robustness_proxy"]),
            diagnostics=diagnostics,
        )
        return metrics

    def evaluate(
        self,
        *,
        result: BacktestResult,
        asof_timestamp: datetime,
        fold_id: str,
        extra_diagnostics: dict[str, Any] | None = None,
    ) -> EvaluationResult:
        """Run full evaluation pipeline and return explainable result."""

        metrics = self.compute_metrics(result)
        quality = self.quality_filter.apply(metrics)
        score_card = self.score_engine.score(metrics, quality_filter=quality)

        diagnostics = {
            "fold_id": fold_id,
            "asof_timestamp": asof_timestamp.isoformat(),
            "hard_filter": quality.as_dict(),
            "normalization_details": dict(score_card.normalization_details),
        }
        if extra_diagnostics:
            diagnostics.update(extra_diagnostics)

        return EvaluationResult(
            strategy_id=result.strategy_id,
            fold_id=fold_id,
            asof_timestamp=asof_timestamp,
            metrics=metrics,
            quality_filter=quality,
            score_card=score_card,
            diagnostics=diagnostics,
        )

    @classmethod
    def from_thresholds(
        cls,
        *,
        score_weights: dict[str, float],
        min_trade_count: int,
        min_profit_factor: float,
        max_drawdown: float,
    ) -> "StrategyEvaluator":
        """Build evaluator with explicit config-derived threshold values."""

        quality_filter = HardQualityFilter(
            config=QualityFilterConfig(
                min_total_trades=min_trade_count,
                min_profit_factor=min_profit_factor,
                max_drawdown=max_drawdown,
            )
        )
        score_engine = WeightedScoreEngine(score_weights=dict(score_weights))
        return cls(
            quality_filter=quality_filter,
            score_engine=score_engine,
            sample_quality_metrics=SampleQualityMetricsCalculator(target_trade_count=min_trade_count),
        )

