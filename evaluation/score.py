"""Normalization and weighted score computation."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import tanh

from app.constants import DEFAULT_SCORING_WEIGHTS
from evaluation.models import MetricSet, QualityFilterResult, ScoreCard


@dataclass(slots=True)
class ScoreNormalizationConfig:
    """Anchors used by normalization functions."""

    total_return_scale: float = 0.25
    expectancy_scale: float = 0.50
    avg_trade_return_scale: float = 0.01
    profit_factor_low: float = 1.0
    profit_factor_high: float = 2.5
    recovery_factor_low: float = 0.0
    recovery_factor_high: float = 3.0
    max_drawdown_high: float = 0.40
    oos_scale: float = 0.15


@dataclass(slots=True)
class WeightedScoreEngine:
    """Compute explainable multi-component weighted score."""

    score_weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_SCORING_WEIGHTS))
    normalization: ScoreNormalizationConfig = field(default_factory=ScoreNormalizationConfig)
    failed_filter_penalty_floor: float = 0.08
    score_contrast_gamma: float = 1.15

    def score(self, metrics: MetricSet, quality_filter: QualityFilterResult) -> ScoreCard:
        """Compute component scores, weighted score, and post-filter score."""

        component_scores, normalization_details = self._component_scores(metrics)
        weighted_contributions = self._weighted_contributions(component_scores)
        pre_filter_score = sum(weighted_contributions.values())
        quality_multiplier = self._quality_multiplier(quality_filter)
        post_filter_score = pre_filter_score * quality_multiplier
        final_score = self._apply_score_contrast(post_filter_score)
        normalization_details["quality_multiplier"] = quality_multiplier
        normalization_details["score_contrast_gamma"] = float(max(0.01, self.score_contrast_gamma))

        return ScoreCard(
            component_scores=component_scores,
            weighted_contributions=weighted_contributions,
            normalization_details=normalization_details,
            explanation=self._explanation_map(),
            raw_score=float(pre_filter_score),
            quality_adjusted_score=float(post_filter_score),
            leaderboard_score=float(final_score),
            pre_filter_score=float(pre_filter_score),
            post_filter_score=float(post_filter_score),
            final_score=float(final_score),
            passed_quality_filters=quality_filter.passed,
            reasons=list(quality_filter.reasons),
        )

    def _component_scores(self, metrics: MetricSet) -> tuple[dict[str, float], dict[str, float]]:
        """Compute all score components using deterministic normalization."""

        profitability_sub = {
            "total_return_norm": self._symmetric_tanh(metrics.total_return, self.normalization.total_return_scale),
            "profit_factor_norm": self._linear(metrics.profit_factor, self.normalization.profit_factor_low, self.normalization.profit_factor_high),
            "expectancy_norm": self._symmetric_tanh(metrics.expectancy, self.normalization.expectancy_scale),
            "avg_trade_return_norm": self._symmetric_tanh(metrics.average_trade_return, self.normalization.avg_trade_return_scale),
        }
        risk_sub = {
            "drawdown_norm": self._inverse_linear(metrics.max_drawdown, 0.0, self.normalization.max_drawdown_high),
            "recovery_factor_norm": self._linear(metrics.recovery_factor, self.normalization.recovery_factor_low, self.normalization.recovery_factor_high),
        }
        consistency_sub = {
            "segment_consistency_norm": self._clamp01(metrics.segment_consistency),
            "positive_segment_ratio_norm": self._clamp01(metrics.positive_segment_ratio),
            "oos_performance_norm": self._symmetric_tanh(metrics.oos_performance, self.normalization.oos_scale),
        }
        robustness_sub = {
            "regime_robustness_norm": self._clamp01(metrics.regime_robustness),
            "parameter_stability_norm": self._clamp01(metrics.parameter_stability),
        }

        components = {
            "profitability": self._mean(list(profitability_sub.values())),
            "risk": self._mean(list(risk_sub.values())),
            "consistency": self._mean(list(consistency_sub.values())),
            "robustness": self._mean(list(robustness_sub.values())),
            "sample_quality": self._clamp01(metrics.sample_quality),
        }
        details = {
            **profitability_sub,
            **risk_sub,
            **consistency_sub,
            **robustness_sub,
            "sample_quality_norm": self._clamp01(metrics.sample_quality),
        }
        return components, details

    def _weighted_contributions(self, components: dict[str, float]) -> dict[str, float]:
        """Apply normalized component weights."""

        cleaned_weights = {key: max(0.0, float(self.score_weights.get(key, 0.0))) for key in components}
        total_weight = sum(cleaned_weights.values())
        if total_weight <= 0:
            equal = 1.0 / max(len(components), 1)
            return {key: value * equal for key, value in components.items()}
        return {
            key: (cleaned_weights[key] / total_weight) * value
            for key, value in components.items()
        }

    def _quality_multiplier(self, quality_filter: QualityFilterResult) -> float:
        """Resolve soft quality multiplier while keeping hard-filter signal intact."""

        if quality_filter.passed:
            return 1.0
        # Hard filter failure means strategy is not leaderboard-eligible.
        # Keep score signal for diagnostics but apply a deterministic heavy penalty.
        return self._clamp01(self.failed_filter_penalty_floor)

    def _apply_score_contrast(self, score: float) -> float:
        """Apply monotonic contrast transform for better score separation."""

        clamped = self._clamp01(score)
        gamma = max(0.01, float(self.score_contrast_gamma))
        return self._clamp01(clamped**gamma)

    def _explanation_map(self) -> dict[str, str]:
        """Human-readable descriptions for each score component."""

        return {
            "profitability": "Normalized blend of total return, profit factor, expectancy and average trade return.",
            "risk": "Drawdown penalty combined with recovery factor reward.",
            "consistency": "Segment stability + positive segment ratio + out-of-sample performance.",
            "robustness": "Regime robustness and parameter stability blend.",
            "sample_quality": "Sample sufficiency and distribution quality proxy.",
            "raw_score": "Unfiltered weighted component score before hard quality penalties.",
            "quality_adjusted_score": "Raw score after hard quality-filter penalty multiplier.",
            "leaderboard_score": "Display-ready score after monotonic contrast transform.",
            "final_score": "Backward-compatible alias of leaderboard score.",
        }

    def _linear(self, value: float, low: float, high: float) -> float:
        """Linear normalization into [0, 1] with clipping."""

        if high <= low:
            return 0.0
        return self._clamp01((value - low) / (high - low))

    def _inverse_linear(self, value: float, low: float, high: float) -> float:
        """Inverse linear normalization where lower raw value is better."""

        return 1.0 - self._linear(value, low, high)

    def _symmetric_tanh(self, value: float, scale: float) -> float:
        """Symmetric bounded normalization for signed metrics."""

        if scale <= 0:
            return 0.5
        return self._clamp01((tanh(value / scale) + 1.0) / 2.0)

    def _mean(self, values: list[float]) -> float:
        """Simple deterministic mean."""

        if not values:
            return 0.0
        return float(sum(values) / len(values))

    def _clamp01(self, value: float) -> float:
        """Clamp to [0, 1]."""

        return max(0.0, min(1.0, float(value)))
