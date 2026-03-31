"""Adaptation-layer models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

ActiveStatus = Literal["active", "standby", "inactive"]
EvaluationCadence = Literal["daily", "weekly", "monthly"]
ContinuousDecisionAction = Literal[
    "keep active",
    "move to standby",
    "deactivate",
    "send to evolution cycle",
]


@dataclass(slots=True)
class ActivePoolRankingWeights:
    """Weighted ranking formula coefficients for active-pool assembly."""

    global_score_weight: float = 0.45
    regime_fit_weight: float = 0.35
    recent_score_weight: float = 0.15
    degradation_penalty_weight: float = 0.05

    def validate(self) -> None:
        """Validate ranking weights for deterministic scoring."""

        values = (
            self.global_score_weight,
            self.regime_fit_weight,
            self.recent_score_weight,
            self.degradation_penalty_weight,
        )
        if any(value < 0.0 for value in values):
            raise ValueError("All active-pool ranking weights must be >= 0.")
        if sum(values) <= 0.0:
            raise ValueError("At least one active-pool ranking weight must be > 0.")

    @property
    def formula(self) -> str:
        """Human-readable ranking formula."""

        return (
            "rank = "
            f"{self.global_score_weight:.3f}*global + "
            f"{self.regime_fit_weight:.3f}*regime_fit + "
            f"{self.recent_score_weight:.3f}*recent - "
            f"{self.degradation_penalty_weight:.3f}*degradation_penalty"
        )


@dataclass(slots=True)
class ActivePoolConfig:
    """Configuration for active/standby/inactive pool construction."""

    max_active: int = 5
    max_standby: int = 5
    include_survivors: bool = True
    recent_score_enabled: bool = True
    degradation_penalty_enabled: bool = True
    default_recent_score: float = 0.5
    default_degradation_penalty: float = 0.0
    weights: ActivePoolRankingWeights = field(default_factory=ActivePoolRankingWeights)

    def validate(self) -> None:
        """Validate pool assembly configuration."""

        if self.max_active <= 0:
            raise ValueError("ActivePoolConfig.max_active must be > 0.")
        if self.max_standby < 0:
            raise ValueError("ActivePoolConfig.max_standby must be >= 0.")
        if not (0.0 <= self.default_recent_score <= 1.0):
            raise ValueError("ActivePoolConfig.default_recent_score must be in [0, 1].")
        if self.default_degradation_penalty < 0.0:
            raise ValueError("ActivePoolConfig.default_degradation_penalty must be >= 0.")
        self.weights.validate()


@dataclass(slots=True)
class ActiveStrategy:
    """Strategy state in active pool with ranking explainability."""

    strategy_id: str
    weight: float
    status: ActiveStatus | str
    reason: str
    rank: int | None = None
    ranking_score: float = 0.0
    component_scores: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class StrategyRankingBreakdown:
    """Ranking breakdown for one strategy candidate."""

    strategy_id: str
    rank: int
    status: ActiveStatus | str
    global_score: float
    regime_fit: float
    recent_score: float
    degradation_penalty: float
    ranking_score: float
    contribution_global: float
    contribution_regime: float
    contribution_recent: float
    contribution_penalty: float
    reason: str


@dataclass(slots=True)
class ActivePoolResult:
    """Explainable active-pool output bundle."""

    asof_timestamp: datetime
    current_regime: str
    ranking_formula: str
    active: list[ActiveStrategy] = field(default_factory=list)
    standby: list[ActiveStrategy] = field(default_factory=list)
    inactive: list[ActiveStrategy] = field(default_factory=list)
    breakdown: list[StrategyRankingBreakdown] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def all_strategies(self) -> list[ActiveStrategy]:
        """Return all strategies in rank order."""

        return [*self.active, *self.standby, *self.inactive]


@dataclass(slots=True)
class EvaluationTriggerDecision:
    """Decision payload for periodic/event-driven continuous evaluation trigger."""

    should_evaluate: bool
    should_trigger_evolution: bool
    cadence: EvaluationCadence
    periodic_due: bool = False
    event_due: bool = False
    forced: bool = False
    trigger_type: str = "none"
    reasons: list[str] = field(default_factory=list)
    next_due_timestamp: datetime | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DegradationInsight:
    """Per-strategy degradation analysis result."""

    strategy_id: str
    observations: int
    baseline_score: float
    recent_score: float
    absolute_drop: float
    relative_drop: float
    trend_slope: float
    degradation_score: float
    severity: str
    explainability: dict[str, float] = field(default_factory=dict)
    reason: str = ""


@dataclass(slots=True)
class DegradationReport:
    """Batch degradation report for active pool strategies."""

    asof_timestamp: datetime
    records: list[DegradationInsight] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)
    recent_scores: dict[str, float] = field(default_factory=dict)
    critical_ids: list[str] = field(default_factory=list)
    warning_ids: list[str] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class StrategyDecision:
    """Explicit activation/deactivation decision for one strategy."""

    strategy_id: str
    action: ContinuousDecisionAction | str
    previous_status: ActiveStatus | str
    new_status: ActiveStatus | str
    reason: str
    ranking_score: float = 0.0
    degradation_score: float = 0.0
    regime_fit: float = 0.0
    recent_score: float = 0.0
    should_send_to_evolution: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ContinuousEvaluationResult:
    """Full output of one continuous evaluation cycle."""

    asof_timestamp: datetime
    trigger: EvaluationTriggerDecision
    pool: ActivePoolResult
    decisions: list[StrategyDecision] = field(default_factory=list)
    evolution_candidates: list[str] = field(default_factory=list)
    report: dict[str, Any] = field(default_factory=dict)
