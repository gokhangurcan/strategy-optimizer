"""Recent performance monitoring and degradation analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from statistics import mean
from typing import Any, Iterable, Mapping, Sequence

from app.utils import parse_datetime
from adaptation.models import DegradationInsight, DegradationReport
from evaluation.models import EvaluationResult
from strategies.models import StrategyResult


@dataclass(slots=True)
class DegradationConfig:
    """Configuration for degradation analysis windows and thresholds."""

    recent_window: int = 10
    baseline_window: int = 40
    min_observations: int = 6
    warn_threshold: float = 0.15
    critical_threshold: float = 0.30
    drop_weight: float = 0.70
    trend_weight: float = 0.30

    def validate(self) -> None:
        """Validate degradation configuration values."""

        if self.recent_window <= 0:
            raise ValueError("DegradationConfig.recent_window must be > 0.")
        if self.baseline_window <= 0:
            raise ValueError("DegradationConfig.baseline_window must be > 0.")
        if self.min_observations <= 1:
            raise ValueError("DegradationConfig.min_observations must be > 1.")
        if not (0.0 <= self.warn_threshold <= 1.0):
            raise ValueError("DegradationConfig.warn_threshold must be in [0, 1].")
        if not (0.0 <= self.critical_threshold <= 1.0):
            raise ValueError("DegradationConfig.critical_threshold must be in [0, 1].")
        if self.critical_threshold < self.warn_threshold:
            raise ValueError("critical_threshold cannot be below warn_threshold.")
        if self.drop_weight < 0.0 or self.trend_weight < 0.0:
            raise ValueError("Degradation weights must be >= 0.")
        if (self.drop_weight + self.trend_weight) <= 0.0:
            raise ValueError("At least one degradation weight must be > 0.")


@dataclass(slots=True)
class DegradationAnalyzer:
    """Analyze performance degradation from recent vs historical results."""

    config: DegradationConfig = field(default_factory=DegradationConfig)

    def __post_init__(self) -> None:
        """Validate analyzer configuration."""

        self.config.validate()

    def analyze(
        self,
        *,
        strategy_ids: Sequence[str],
        new_results: Sequence[StrategyResult | EvaluationResult | Mapping[str, Any]] = (),
        historical_results: Sequence[StrategyResult | EvaluationResult | Mapping[str, Any]] = (),
        asof_timestamp: datetime,
    ) -> DegradationReport:
        """Build explainable degradation report for requested strategy ids."""

        asof = parse_datetime(asof_timestamp, default_tz="UTC")
        merged_points = self._collect_points(historical_results, new_results, asof_timestamp=asof)
        grouped = self._group_scores_by_strategy(merged_points)

        records: list[DegradationInsight] = []
        scores: dict[str, float] = {}
        recent_scores: dict[str, float] = {}
        critical_ids: list[str] = []
        warning_ids: list[str] = []

        for strategy_id in strategy_ids:
            score_series = grouped.get(strategy_id, [])
            insight = self._analyze_series(strategy_id=strategy_id, scores=score_series)
            records.append(insight)
            scores[strategy_id] = insight.degradation_score
            recent_scores[strategy_id] = insight.recent_score
            if insight.severity == "critical":
                critical_ids.append(strategy_id)
            elif insight.severity == "warn":
                warning_ids.append(strategy_id)

        return DegradationReport(
            asof_timestamp=asof,
            records=records,
            scores=scores,
            recent_scores=recent_scores,
            critical_ids=critical_ids,
            warning_ids=warning_ids,
            summary={
                "strategy_count": len(strategy_ids),
                "critical_count": len(critical_ids),
                "warning_count": len(warning_ids),
                "max_degradation": max(scores.values()) if scores else 0.0,
            },
        )

    def _collect_points(
        self,
        historical_results: Sequence[StrategyResult | EvaluationResult | Mapping[str, Any]],
        new_results: Sequence[StrategyResult | EvaluationResult | Mapping[str, Any]],
        *,
        asof_timestamp: datetime,
    ) -> list[tuple[str, datetime, float]]:
        """Collect normalized (strategy_id, ts, score) points."""

        points: list[tuple[str, datetime, float]] = []
        for item in [*historical_results, *new_results]:
            point = _extract_point(item)
            if point is None:
                continue
            strategy_id, ts, score = point
            if ts <= asof_timestamp:
                points.append((strategy_id, ts, score))
        points.sort(key=lambda x: (x[0], x[1], x[2]))
        return points

    def _group_scores_by_strategy(
        self,
        points: Iterable[tuple[str, datetime, float]],
    ) -> dict[str, list[float]]:
        """Group scores by strategy id while preserving temporal order."""

        grouped: dict[str, list[float]] = {}
        for strategy_id, _, score in points:
            grouped.setdefault(strategy_id, []).append(float(score))
        return grouped

    def _analyze_series(self, *, strategy_id: str, scores: Sequence[float]) -> DegradationInsight:
        """Analyze one strategy score series into degradation insight."""

        observations = len(scores)
        if observations == 0:
            return DegradationInsight(
                strategy_id=strategy_id,
                observations=0,
                baseline_score=0.0,
                recent_score=0.0,
                absolute_drop=0.0,
                relative_drop=0.0,
                trend_slope=0.0,
                degradation_score=0.0,
                severity="none",
                reason="no_observations",
            )

        recent_n = min(self.config.recent_window, observations)
        recent_slice = list(scores[-recent_n:])
        remaining = list(scores[: observations - recent_n])
        baseline_source = remaining[-self.config.baseline_window :] if remaining else list(scores)

        baseline_score = float(mean(baseline_source))
        recent_score = float(mean(recent_slice))
        absolute_drop = max(0.0, baseline_score - recent_score)
        relative_drop = absolute_drop / (abs(baseline_score) + 1e-9)
        trend_slope = _slope(recent_slice)
        trend_penalty = max(0.0, -trend_slope / (abs(baseline_score) + 1e-9))

        weight_total = self.config.drop_weight + self.config.trend_weight
        degradation_raw = (self.config.drop_weight * relative_drop + self.config.trend_weight * trend_penalty) / weight_total
        confidence = min(1.0, observations / float(self.config.min_observations))
        degradation_score = _clamp01(confidence * degradation_raw)

        severity = "none"
        if degradation_score >= self.config.critical_threshold:
            severity = "critical"
        elif degradation_score >= self.config.warn_threshold:
            severity = "warn"

        reason = (
            f"baseline={baseline_score:.4f}, recent={recent_score:.4f}, "
            f"relative_drop={relative_drop:.4f}, trend_penalty={trend_penalty:.4f}"
        )
        return DegradationInsight(
            strategy_id=strategy_id,
            observations=observations,
            baseline_score=baseline_score,
            recent_score=recent_score,
            absolute_drop=absolute_drop,
            relative_drop=relative_drop,
            trend_slope=trend_slope,
            degradation_score=degradation_score,
            severity=severity,
            explainability={
                "relative_drop": relative_drop,
                "trend_penalty": trend_penalty,
                "confidence": confidence,
            },
            reason=reason,
        )


def _extract_point(item: StrategyResult | EvaluationResult | Mapping[str, Any]) -> tuple[str, datetime, float] | None:
    """Extract normalized point from supported result payload types."""

    if isinstance(item, StrategyResult):
        return (item.strategy_id, parse_datetime(item.created_at, default_tz="UTC"), float(item.score))
    if isinstance(item, EvaluationResult):
        return (
            item.strategy_id,
            parse_datetime(item.asof_timestamp, default_tz="UTC"),
            float(item.score_card.final_score),
        )
    if isinstance(item, Mapping):
        raw_id = item.get("strategy_id") or item.get("id")
        raw_score = item.get("score", item.get("final_score"))
        raw_ts = item.get("asof_timestamp", item.get("timestamp", item.get("created_at")))
        if raw_id is None or raw_score is None or raw_ts is None:
            return None
        try:
            return (str(raw_id), parse_datetime(raw_ts, default_tz="UTC"), float(raw_score))
        except (TypeError, ValueError):
            return None
    return None


def _slope(values: Sequence[float]) -> float:
    """Compute deterministic linear slope using index as x-axis."""

    n = len(values)
    if n <= 1:
        return 0.0
    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / float(n)
    num = 0.0
    den = 0.0
    for idx, value in enumerate(values):
        dx = float(idx) - x_mean
        num += dx * (float(value) - y_mean)
        den += dx * dx
    if den == 0.0:
        return 0.0
    return num / den


def _clamp01(value: float) -> float:
    """Clamp value to [0, 1]."""

    return max(0.0, min(1.0, value))
