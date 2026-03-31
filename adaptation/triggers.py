"""Periodic and event-driven trigger logic for continuous evaluation.

Supports cadences:
    - daily
    - weekly
    - monthly
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Mapping, Sequence

from app.utils import parse_datetime
from adaptation.models import EvaluationCadence, EvaluationTriggerDecision, StrategyDecision


@dataclass(slots=True)
class TriggerConfig:
    """Configuration for continuous-evaluation trigger decisions."""

    cadence: EvaluationCadence = "daily"
    degradation_event_threshold: float = 0.30
    evolution_degradation_threshold: float = 0.45
    deactivate_ratio_event_threshold: float = 0.40
    force_on_regime_change: bool = True
    min_evolution_candidates: int = 1

    def validate(self) -> None:
        """Validate trigger configuration values."""

        if not (0.0 <= self.degradation_event_threshold <= 1.0):
            raise ValueError("TriggerConfig.degradation_event_threshold must be in [0, 1].")
        if not (0.0 <= self.evolution_degradation_threshold <= 1.0):
            raise ValueError("TriggerConfig.evolution_degradation_threshold must be in [0, 1].")
        if self.evolution_degradation_threshold < self.degradation_event_threshold:
            raise ValueError("evolution_degradation_threshold cannot be below degradation_event_threshold.")
        if not (0.0 <= self.deactivate_ratio_event_threshold <= 1.0):
            raise ValueError("TriggerConfig.deactivate_ratio_event_threshold must be in [0, 1].")
        if self.min_evolution_candidates <= 0:
            raise ValueError("TriggerConfig.min_evolution_candidates must be > 0.")


@dataclass(slots=True)
class ContinuousEvaluationTrigger:
    """Decide when to run evaluation and when to trigger evolution."""

    config: TriggerConfig = field(default_factory=TriggerConfig)

    def __post_init__(self) -> None:
        """Validate trigger configuration."""

        self.config.validate()

    def decide(
        self,
        *,
        asof_timestamp: datetime,
        last_evaluation_timestamp: datetime | None,
        degradation_scores: Mapping[str, float] | None = None,
        decisions: Sequence[StrategyDecision] = (),
        previous_regime: str | None = None,
        current_regime: str | None = None,
        forced: bool = False,
        cadence: EvaluationCadence | None = None,
    ) -> EvaluationTriggerDecision:
        """Build trigger decision from periodic and event-based signals."""

        cadence_name = cadence or self.config.cadence
        delta = _cadence_delta(cadence_name)
        asof = parse_datetime(asof_timestamp, default_tz="UTC")
        last = None if last_evaluation_timestamp is None else parse_datetime(last_evaluation_timestamp, default_tz="UTC")

        periodic_due = last is None or (asof - last) >= delta
        reasons: list[str] = []
        event_due = False

        max_degradation = 0.0
        if degradation_scores:
            max_degradation = max(float(value) for value in degradation_scores.values())
            if max_degradation >= self.config.degradation_event_threshold:
                event_due = True
                reasons.append(
                    f"max_degradation={max_degradation:.3f} >= threshold={self.config.degradation_event_threshold:.3f}"
                )

        deactivate_count = sum(1 for item in decisions if item.action in {"deactivate", "send to evolution cycle"})
        if decisions:
            deactivate_ratio = deactivate_count / float(len(decisions))
            if deactivate_ratio >= self.config.deactivate_ratio_event_threshold:
                event_due = True
                reasons.append(
                    "high_deactivation_ratio="
                    f"{deactivate_ratio:.3f} >= threshold={self.config.deactivate_ratio_event_threshold:.3f}"
                )

        regime_changed = (
            self.config.force_on_regime_change
            and previous_regime is not None
            and current_regime is not None
            and previous_regime != current_regime
        )
        if regime_changed:
            event_due = True
            reasons.append(f"regime_changed:{previous_regime}->{current_regime}")

        if forced:
            reasons.append("forced_manual_trigger")

        should_evaluate = bool(forced or periodic_due or event_due)
        should_trigger_evolution = self._should_trigger_evolution(
            decisions=decisions,
            max_degradation=max_degradation,
        )

        trigger_type = "none"
        if forced:
            trigger_type = "forced"
        elif periodic_due and event_due:
            trigger_type = "periodic+event"
        elif periodic_due:
            trigger_type = "periodic"
        elif event_due:
            trigger_type = "event"

        next_due = asof + delta if periodic_due else (None if last is None else last + delta)
        if not reasons and periodic_due:
            reasons.append(f"cadence_due:{cadence_name}")

        return EvaluationTriggerDecision(
            should_evaluate=should_evaluate,
            should_trigger_evolution=should_trigger_evolution,
            cadence=cadence_name,
            periodic_due=periodic_due,
            event_due=event_due,
            forced=forced,
            trigger_type=trigger_type,
            reasons=reasons,
            next_due_timestamp=next_due,
            metadata={
                "max_degradation": max_degradation,
                "deactivate_count": deactivate_count,
                "candidate_count": len(decisions),
            },
        )

    def _should_trigger_evolution(
        self,
        *,
        decisions: Sequence[StrategyDecision],
        max_degradation: float,
    ) -> bool:
        """Check whether evolution cycle should be triggered."""

        if max_degradation >= self.config.evolution_degradation_threshold:
            return True
        requested = [item for item in decisions if item.should_send_to_evolution]
        return len(requested) >= self.config.min_evolution_candidates


def _cadence_delta(cadence: EvaluationCadence) -> timedelta:
    """Map cadence name into deterministic time delta."""

    if cadence == "daily":
        return timedelta(days=1)
    if cadence == "weekly":
        return timedelta(days=7)
    if cadence == "monthly":
        return timedelta(days=30)
    raise ValueError(f"Unsupported evaluation cadence: {cadence}")
