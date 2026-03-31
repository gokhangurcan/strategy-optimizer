"""Historical regime-performance mapping and compatibility scoring.

Example usage:
    >>> engine = RegimeCompatibilityEngine()
    >>> stats = engine.build_historical_mapping(evaluation_history)
    >>> scores = engine.score_candidates(
    ...     strategy_ids=["trend_01", "mean_rev_02"],
    ...     current_regime=current_summary,
    ...     history=stats,
    ... )
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from statistics import mean
from typing import Any, Mapping, Sequence

from app.utils import parse_datetime
from evaluation.models import EvaluationResult
from regime.models import CurrentRegimeSummary, RegimeCompatibility
from strategies.models import StrategyResult


@dataclass(slots=True)
class StrategyRegimeStats:
    """Historical regime-performance summary for one strategy."""

    strategy_id: str
    observations: int
    global_score: float
    tag_scores: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RegimeCompatibilityConfig:
    """Configuration for historical compatibility scoring."""

    default_score: float = 0.5
    primary_regime_weight: float = 0.70
    volatility_weight: float = 0.20
    pattern_weight: float = 0.10
    min_observations_for_full_confidence: int = 12
    smoothing_to_global: float = 0.15

    def validate(self) -> None:
        """Validate scoring configuration."""

        if not (0.0 <= self.default_score <= 1.0):
            raise ValueError("RegimeCompatibilityConfig.default_score must be in [0, 1].")
        if self.min_observations_for_full_confidence <= 0:
            raise ValueError("RegimeCompatibilityConfig.min_observations_for_full_confidence must be > 0.")
        if not (0.0 <= self.smoothing_to_global <= 1.0):
            raise ValueError("RegimeCompatibilityConfig.smoothing_to_global must be in [0, 1].")
        weights = (self.primary_regime_weight, self.volatility_weight, self.pattern_weight)
        if any(weight < 0.0 for weight in weights):
            raise ValueError("Compatibility component weights must be >= 0.")
        if sum(weights) <= 0.0:
            raise ValueError("At least one compatibility component weight must be > 0.")


@dataclass(slots=True)
class RegimeCompatibilityEngine:
    """Build historical mapping and score strategy/regime compatibility."""

    config: RegimeCompatibilityConfig = field(default_factory=RegimeCompatibilityConfig)

    def build_historical_mapping(
        self,
        evaluation_history: Sequence[StrategyResult | EvaluationResult | Mapping[str, Any]],
    ) -> dict[str, StrategyRegimeStats]:
        """Aggregate historical global and regime-tag performance per strategy."""

        self.config.validate()
        buckets: dict[str, dict[str, Any]] = {}

        for item in evaluation_history:
            strategy_id = _extract_strategy_id(item)
            if not strategy_id:
                continue

            bucket = buckets.setdefault(
                strategy_id,
                {
                    "observations": 0,
                    "global_scores": [],
                    "tag_values": {},
                },
            )
            bucket["observations"] += 1

            global_score = _extract_global_score(item)
            if global_score is not None:
                bucket["global_scores"].append(global_score)

            regime_map = _extract_regime_performance(item)
            for tag, value in regime_map.items():
                tag_key = str(tag).strip().lower()
                if not tag_key:
                    continue
                tag_bucket = bucket["tag_values"].setdefault(tag_key, [])
                tag_bucket.append(value)

        output: dict[str, StrategyRegimeStats] = {}
        for strategy_id, bucket in buckets.items():
            global_scores = bucket["global_scores"]
            global_score = mean(global_scores) if global_scores else self.config.default_score

            tag_scores: dict[str, float] = {}
            for tag_key, values in bucket["tag_values"].items():
                if not values:
                    continue
                tag_scores[tag_key] = float(mean(values))

            output[strategy_id] = StrategyRegimeStats(
                strategy_id=strategy_id,
                observations=int(bucket["observations"]),
                global_score=float(global_score),
                tag_scores=tag_scores,
                metadata={
                    "global_observations": len(global_scores),
                    "tag_observations": {tag: len(values) for tag, values in bucket["tag_values"].items()},
                },
            )
        return output

    def historical_regime_mapping(
        self,
        evaluation_history: Sequence[StrategyResult | EvaluationResult | Mapping[str, Any]],
    ) -> dict[str, dict[str, float]]:
        """Return normalized historical regime map (strategy -> tag -> score)."""

        stats = self.build_historical_mapping(evaluation_history)
        return {sid: dict(item.tag_scores) for sid, item in stats.items()}

    def score_candidates(
        self,
        *,
        strategy_ids: Sequence[str],
        current_regime: CurrentRegimeSummary,
        history: Mapping[str, StrategyRegimeStats],
        global_scores: Mapping[str, float] | None = None,
        asof_timestamp: datetime | None = None,
    ) -> list[RegimeCompatibility]:
        """Score strategy compatibility using historical regime-performance mapping."""

        self.config.validate()
        asof = parse_datetime(asof_timestamp or current_regime.asof_timestamp, default_tz="UTC")
        outputs: list[RegimeCompatibility] = []

        for strategy_id in strategy_ids:
            stats = history.get(strategy_id)
            fallback_global = self._fallback_global_score(strategy_id=strategy_id, stats=stats, global_scores=global_scores)
            regime_fit, details = self._compute_regime_fit(
                stats=stats,
                current_regime=current_regime,
                fallback_global=fallback_global,
            )

            outputs.append(
                RegimeCompatibility(
                    strategy_id=strategy_id,
                    regime_type=current_regime.dominant_regime,
                    score=regime_fit,
                    asof_timestamp=asof,
                    context_tags=current_regime.tags,
                    metadata={
                        "fallback_global_score": fallback_global,
                        "observations": 0 if stats is None else stats.observations,
                        **details,
                    },
                )
            )
        return outputs

    def _fallback_global_score(
        self,
        *,
        strategy_id: str,
        stats: StrategyRegimeStats | None,
        global_scores: Mapping[str, float] | None,
    ) -> float:
        """Resolve fallback global score for one strategy."""

        if global_scores is not None and strategy_id in global_scores:
            return _clamp01(_to_float(global_scores[strategy_id], default=self.config.default_score))
        if stats is not None:
            return _clamp01(stats.global_score)
        return self.config.default_score

    def _compute_regime_fit(
        self,
        *,
        stats: StrategyRegimeStats | None,
        current_regime: CurrentRegimeSummary,
        fallback_global: float,
    ) -> tuple[float, dict[str, Any]]:
        """Compute compatibility score and component-level details."""

        tag_scores = {} if stats is None else stats.tag_scores
        observations = 0 if stats is None else stats.observations
        observation_conf = min(1.0, observations / float(self.config.min_observations_for_full_confidence))

        primary_score = self._weighted_distribution_score(
            distribution=current_regime.regime_distribution,
            tag_scores=tag_scores,
            fallback=fallback_global,
            dominant=current_regime.dominant_regime,
        )
        volatility_score = self._weighted_distribution_score(
            distribution=current_regime.volatility_distribution,
            tag_scores=tag_scores,
            fallback=fallback_global,
            dominant=current_regime.dominant_volatility,
        )
        pattern_score = self._weighted_distribution_score(
            distribution=current_regime.pattern_distribution,
            tag_scores=tag_scores,
            fallback=fallback_global,
            dominant=current_regime.dominant_pattern,
        )

        weighted_sum = (
            self.config.primary_regime_weight * primary_score
            + self.config.volatility_weight * volatility_score
            + self.config.pattern_weight * pattern_score
        )
        total_weight = self.config.primary_regime_weight + self.config.volatility_weight + self.config.pattern_weight
        base_fit = weighted_sum / total_weight
        smoothed_fit = (
            (1.0 - self.config.smoothing_to_global) * base_fit + self.config.smoothing_to_global * fallback_global
        )
        final_fit = observation_conf * smoothed_fit + (1.0 - observation_conf) * fallback_global
        clamped_fit = _clamp01(final_fit)

        details = {
            "components": {
                "primary_regime_score": primary_score,
                "volatility_score": volatility_score,
                "pattern_score": pattern_score,
            },
            "weights": {
                "primary_regime_weight": self.config.primary_regime_weight,
                "volatility_weight": self.config.volatility_weight,
                "pattern_weight": self.config.pattern_weight,
            },
            "observation_confidence": observation_conf,
            "base_fit": base_fit,
            "smoothed_fit": smoothed_fit,
            "final_fit": clamped_fit,
        }
        return clamped_fit, details

    def _weighted_distribution_score(
        self,
        *,
        distribution: Mapping[str, float],
        tag_scores: Mapping[str, float],
        fallback: float,
        dominant: str,
    ) -> float:
        """Compute weighted score from a regime distribution and historical tag map."""

        if not distribution:
            return _clamp01(_to_float(tag_scores.get(dominant.lower()), default=fallback))

        score = 0.0
        total = 0.0
        for tag, weight in distribution.items():
            casted_weight = _to_float(weight, default=0.0)
            if casted_weight <= 0.0:
                continue
            tag_key = str(tag).strip().lower()
            value = _to_float(tag_scores.get(tag_key), default=fallback)
            score += casted_weight * value
            total += casted_weight
        if total <= 0.0:
            return fallback
        return _clamp01(score / total)


def _extract_strategy_id(item: StrategyResult | EvaluationResult | Mapping[str, Any]) -> str | None:
    """Extract strategy id from supported history record types."""

    if isinstance(item, StrategyResult):
        return item.strategy_id
    if isinstance(item, EvaluationResult):
        return item.strategy_id
    if isinstance(item, Mapping):
        raw = item.get("strategy_id") or item.get("id")
        if raw is None:
            return None
        return str(raw)
    return None


def _extract_global_score(item: StrategyResult | EvaluationResult | Mapping[str, Any]) -> float | None:
    """Extract global score from supported history record types."""

    if isinstance(item, StrategyResult):
        return _to_optional_float(item.score)
    if isinstance(item, EvaluationResult):
        return _to_optional_float(item.score_card.final_score)
    if isinstance(item, Mapping):
        if "score" in item:
            return _to_optional_float(item.get("score"))
        if "final_score" in item:
            return _to_optional_float(item.get("final_score"))
    return None


def _extract_regime_performance(item: StrategyResult | EvaluationResult | Mapping[str, Any]) -> dict[str, float]:
    """Extract regime-performance map from supported history record types."""

    raw: Any = None
    if isinstance(item, StrategyResult):
        raw = item.regime_performance
    elif isinstance(item, EvaluationResult):
        raw = item.diagnostics.get("regime_performance")
    elif isinstance(item, Mapping):
        raw = item.get("regime_performance")

    if not isinstance(raw, Mapping):
        return {}

    out: dict[str, float] = {}
    for key, value in raw.items():
        casted = _to_optional_float(value)
        if casted is None:
            continue
        out[str(key)] = casted
    return out


def _to_optional_float(value: Any) -> float | None:
    """Safely cast value to float."""

    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_float(value: Any, *, default: float) -> float:
    """Cast value to float with default fallback."""

    casted = _to_optional_float(value)
    if casted is None:
        return float(default)
    return float(casted)


def _clamp01(value: float) -> float:
    """Clamp value into [0, 1]."""

    return max(0.0, min(1.0, value))
