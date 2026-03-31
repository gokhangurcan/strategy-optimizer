"""Hard quality-filter rules for strategy evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field

from evaluation.models import MetricSet, QualityFilterResult


@dataclass(slots=True)
class QualityFilterConfig:
    """Threshold configuration for deterministic hard filters."""

    min_total_trades: int = 80
    min_profit_factor: float = 1.10
    max_drawdown: float = 0.25
    min_sample_quality: float = 0.20
    min_positive_segment_ratio: float = 0.40
    min_expectancy: float = 0.0
    min_regime_robustness: float = 0.35
    min_parameter_stability: float = 0.35
    min_oos_performance: float = -0.20
    enforce_oos_performance: bool = False


@dataclass(slots=True)
class HardQualityFilter:
    """Apply hard pass/fail constraints before final strategy ranking."""

    config: QualityFilterConfig = field(default_factory=QualityFilterConfig)

    def apply(self, metrics: MetricSet) -> QualityFilterResult:
        """Evaluate all configured checks and return pass/fail decision."""

        checks: dict[str, bool] = {
            "min_total_trades": metrics.total_trades >= self.config.min_total_trades,
            "min_profit_factor": metrics.profit_factor >= self.config.min_profit_factor,
            "max_drawdown": metrics.max_drawdown <= self.config.max_drawdown,
            "min_sample_quality": metrics.sample_quality >= self.config.min_sample_quality,
            "min_positive_segment_ratio": metrics.positive_segment_ratio >= self.config.min_positive_segment_ratio,
            "min_expectancy": metrics.expectancy >= self.config.min_expectancy,
            "min_regime_robustness": metrics.regime_robustness >= self.config.min_regime_robustness,
            "min_parameter_stability": metrics.parameter_stability >= self.config.min_parameter_stability,
        }
        if self.config.enforce_oos_performance:
            checks["min_oos_performance"] = metrics.oos_performance >= self.config.min_oos_performance

        reasons = [name for name, passed in checks.items() if not passed]
        thresholds = {
            "min_total_trades": float(self.config.min_total_trades),
            "min_profit_factor": float(self.config.min_profit_factor),
            "max_drawdown": float(self.config.max_drawdown),
            "min_sample_quality": float(self.config.min_sample_quality),
            "min_positive_segment_ratio": float(self.config.min_positive_segment_ratio),
            "min_expectancy": float(self.config.min_expectancy),
            "min_regime_robustness": float(self.config.min_regime_robustness),
            "min_parameter_stability": float(self.config.min_parameter_stability),
            "min_oos_performance": float(self.config.min_oos_performance),
        }
        return QualityFilterResult(
            passed=len(reasons) == 0,
            reasons=reasons,
            checks=checks,
            thresholds=thresholds,
        )
