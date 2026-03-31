"""Adaptation service orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping, Sequence

from adaptation.active_pool import ActivePoolAssembler
from adaptation.continuous_evaluation import ContinuousEvaluator
from adaptation.models import (
    ActivePoolConfig,
    ActivePoolResult,
    ActiveStrategy,
    ContinuousEvaluationResult,
    EvaluationCadence,
)
from adaptation.re_ranking import PoolReRanker
from evaluation.models import EvaluationResult
from evolution.models import SelectionResult
from regime.models import CurrentRegimeSummary, RegimeCompatibility
from strategies.models import StrategyResult


@dataclass(slots=True)
class AdaptationService:
    """Manage active strategy pool and continuous re-evaluation."""

    assembler: ActivePoolAssembler = field(default_factory=ActivePoolAssembler)
    reranker: PoolReRanker = field(default_factory=PoolReRanker)
    continuous_evaluator: ContinuousEvaluator = field(default_factory=ContinuousEvaluator)

    def build_active_pool(
        self,
        selection_result: SelectionResult,
        compatibility: list[RegimeCompatibility],
        asof_timestamp: datetime,
        max_active: int = 5,
    ) -> list[ActiveStrategy]:
        """Backward-compatible API that returns only active strategies."""

        result = self.assembler.assemble(
            selection_result=selection_result,
            compatibility=compatibility,
            asof_timestamp=asof_timestamp,
            config=ActivePoolConfig(max_active=max_active, max_standby=0),
        )
        return result.active

    def build_active_pool_detailed(
        self,
        *,
        selection_result: SelectionResult,
        evaluation_history: Sequence[StrategyResult | EvaluationResult | Mapping[str, Any]] = (),
        current_regime: CurrentRegimeSummary | None = None,
        asof_timestamp: datetime,
        compatibility: list[RegimeCompatibility] | None = None,
        recent_scores: Mapping[str, float] | None = None,
        degradation_penalties: Mapping[str, float] | None = None,
        config: ActivePoolConfig | None = None,
    ) -> ActivePoolResult:
        """Extended API that returns active/standby/inactive and ranking report."""

        return self.assembler.assemble(
            selection_result=selection_result,
            evaluation_history=evaluation_history,
            current_regime=current_regime,
            asof_timestamp=asof_timestamp,
            compatibility=compatibility,
            recent_scores=recent_scores,
            degradation_penalties=degradation_penalties,
            config=config,
        )

    def reevaluate(
        self,
        pool: list[ActiveStrategy],
        latest_scores: dict[str, float],
        asof_timestamp: datetime,
    ) -> list[ActiveStrategy]:
        """Re-rank current pool using latest score map as recent-performance hook."""

        reranked = self.reranker.rerank(
            pool=pool,
            asof_timestamp=asof_timestamp,
            current_regime="range",
            global_scores={item.strategy_id: float(item.component_scores.get("global_score", 0.5)) for item in pool},
            regime_fit_scores={item.strategy_id: float(item.component_scores.get("regime_fit", 0.5)) for item in pool},
            recent_scores={key: float(value) for key, value in latest_scores.items()},
            degradation_scores={
                item.strategy_id: float(item.component_scores.get("degradation_penalty", 0.0))
                for item in pool
            },
        )
        return reranked.all_strategies

    def run_continuous_evaluation(
        self,
        *,
        pool: ActivePoolResult | list[ActiveStrategy],
        new_results: Sequence[StrategyResult | EvaluationResult | Mapping[str, Any]],
        historical_results: Sequence[StrategyResult | EvaluationResult | Mapping[str, Any]] = (),
        asof_timestamp: datetime,
        current_regime: CurrentRegimeSummary | None = None,
        last_evaluation_timestamp: datetime | None = None,
        previous_regime: str | None = None,
        cadence: EvaluationCadence | None = None,
        force: bool = False,
    ) -> ContinuousEvaluationResult:
        """Run full continuous-evaluation cycle and return explicit decisions."""

        return self.continuous_evaluator.evaluate(
            pool=pool,
            new_results=new_results,
            historical_results=historical_results,
            asof_timestamp=asof_timestamp,
            current_regime=current_regime,
            last_evaluation_timestamp=last_evaluation_timestamp,
            previous_regime=previous_regime,
            cadence=cadence,
            force=force,
        )
