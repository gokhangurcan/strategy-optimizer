"""Adaptation interface contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from adaptation.models import ActivePoolResult, ActiveStrategy, ContinuousEvaluationResult, EvaluationCadence
from evaluation.models import EvaluationResult
from evolution.models import SelectionResult
from regime.models import RegimeCompatibility
from strategies.models import StrategyResult


class ActivePoolAllocator(Protocol):
    """Builds active strategy pool from selected candidates."""

    def build_active_pool(
        self,
        selection_result: SelectionResult,
        compatibility: list[RegimeCompatibility],
        asof_timestamp: datetime,
        max_active: int,
    ) -> list[ActiveStrategy]:
        """Return weighted active strategies."""


class ReEvaluationPolicy(Protocol):
    """Re-ranks active strategies as recent performance changes."""

    def reevaluate(
        self,
        pool: list[ActiveStrategy],
        latest_scores: dict[str, float],
        asof_timestamp: datetime,
    ) -> list[ActiveStrategy]:
        """Return updated active pool state."""


class ContinuousEvaluationPolicy(Protocol):
    """Runs full continuous evaluation cycle with explicit decisions."""

    def run_continuous_evaluation(
        self,
        *,
        pool: ActivePoolResult | list[ActiveStrategy],
        new_results: list[StrategyResult | EvaluationResult | dict[str, object]],
        historical_results: list[StrategyResult | EvaluationResult | dict[str, object]],
        asof_timestamp: datetime,
        cadence: EvaluationCadence | None = None,
    ) -> ContinuousEvaluationResult:
        """Return continuous evaluation output including decisions and triggers."""
