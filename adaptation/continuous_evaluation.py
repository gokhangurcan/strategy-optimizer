"""Continuous evaluation cycle orchestration for adaptive strategy pools."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Mapping, Sequence

from app.utils import parse_datetime
from adaptation.degradation import DegradationAnalyzer, DegradationConfig
from adaptation.models import (
    ActivePoolResult,
    ActiveStrategy,
    ContinuousEvaluationResult,
    EvaluationCadence,
    StrategyDecision,
)
from adaptation.re_ranking import PoolReRanker, ReRankingConfig
from adaptation.triggers import ContinuousEvaluationTrigger, TriggerConfig
from evaluation.models import EvaluationResult
from regime.compatibility import RegimeCompatibilityEngine
from regime.models import CurrentRegimeSummary, RegimeLabel
from strategies.models import StrategyResult


@dataclass(slots=True)
class ContinuousEvaluationConfig:
    """Configuration for complete continuous evaluation workflow."""

    cadence: EvaluationCadence = "daily"
    send_to_evolution_threshold: float = 0.45
    force_send_on_critical_degradation: bool = True
    degradation: DegradationConfig = field(default_factory=DegradationConfig)
    reranking: ReRankingConfig = field(default_factory=ReRankingConfig)
    trigger: TriggerConfig = field(default_factory=TriggerConfig)

    def validate(self) -> None:
        """Validate workflow-level configuration."""

        if not (0.0 <= self.send_to_evolution_threshold <= 1.0):
            raise ValueError("ContinuousEvaluationConfig.send_to_evolution_threshold must be in [0, 1].")
        self.degradation.validate()
        self.reranking.validate()
        self.trigger.validate()


@dataclass(slots=True)
class ContinuousEvaluator:
    """Run recent monitoring, degradation analysis, re-ranking, and decisions."""

    config: ContinuousEvaluationConfig = field(default_factory=ContinuousEvaluationConfig)
    degradation_analyzer: DegradationAnalyzer | None = None
    reranker: PoolReRanker | None = None
    trigger_engine: ContinuousEvaluationTrigger | None = None
    compatibility_engine: RegimeCompatibilityEngine = field(default_factory=RegimeCompatibilityEngine)

    def __post_init__(self) -> None:
        """Initialize component services from config."""

        self.config.validate()
        if self.degradation_analyzer is None:
            self.degradation_analyzer = DegradationAnalyzer(config=self.config.degradation)
        if self.reranker is None:
            self.reranker = PoolReRanker(config=self.config.reranking)
        if self.trigger_engine is None:
            self.trigger_engine = ContinuousEvaluationTrigger(config=self.config.trigger)

    def evaluate(
        self,
        *,
        pool: ActivePoolResult | Sequence[ActiveStrategy],
        new_results: Sequence[StrategyResult | EvaluationResult | Mapping[str, Any]],
        historical_results: Sequence[StrategyResult | EvaluationResult | Mapping[str, Any]] = (),
        asof_timestamp: datetime,
        current_regime: CurrentRegimeSummary | None = None,
        last_evaluation_timestamp: datetime | None = None,
        previous_regime: str | None = None,
        cadence: EvaluationCadence | None = None,
        force: bool = False,
    ) -> ContinuousEvaluationResult:
        """Run one continuous evaluation cycle with explicit strategy decisions."""

        assert self.degradation_analyzer is not None
        assert self.reranker is not None
        assert self.trigger_engine is not None

        asof = parse_datetime(asof_timestamp, default_tz="UTC")
        regime_summary = current_regime or _neutral_regime(asof)
        pool_items = pool.all_strategies if isinstance(pool, ActivePoolResult) else list(pool)
        pool_items.sort(key=lambda item: ((item.rank if item.rank is not None else 10_000), item.strategy_id))
        strategy_ids = [item.strategy_id for item in pool_items]

        degradation = self.degradation_analyzer.analyze(
            strategy_ids=strategy_ids,
            new_results=new_results,
            historical_results=historical_results,
            asof_timestamp=asof,
        )

        pre_trigger = self.trigger_engine.decide(
            asof_timestamp=asof,
            last_evaluation_timestamp=last_evaluation_timestamp,
            degradation_scores=degradation.scores,
            decisions=(),
            previous_regime=previous_regime,
            current_regime=regime_summary.dominant_regime,
            forced=force,
            cadence=cadence or self.config.cadence,
        )

        if not pre_trigger.should_evaluate:
            frozen_pool = self.reranker.rerank(
                pool=pool_items,
                asof_timestamp=asof,
                current_regime=regime_summary.dominant_regime,
                global_scores={sid: item.component_scores.get("global_score", 0.5) for sid, item in _index_by_id(pool_items).items()},
                regime_fit_scores={sid: item.component_scores.get("regime_fit", 0.5) for sid, item in _index_by_id(pool_items).items()},
                recent_scores={sid: degradation.recent_scores.get(sid, 0.5) for sid in strategy_ids},
                degradation_scores=degradation.scores,
                config=ReRankingConfig(
                    max_active=len([item for item in pool_items if item.status == "active"]) or 1,
                    max_standby=len([item for item in pool_items if item.status == "standby"]),
                    weights=self.config.reranking.weights,
                ),
            )
            decisions = self._build_hold_decisions(frozen_pool.all_strategies, degradation_scores=degradation.scores)
            return ContinuousEvaluationResult(
                asof_timestamp=asof,
                trigger=pre_trigger,
                pool=frozen_pool,
                decisions=decisions,
                evolution_candidates=[],
                report={
                    "evaluated": False,
                    "reason": "trigger_not_due",
                    "degradation_summary": degradation.summary,
                },
            )

        combined_history = [*historical_results, *new_results]
        history_stats = self.compatibility_engine.build_historical_mapping(combined_history)
        global_scores = self._build_global_score_map(pool_items=pool_items, history=history_stats)
        regime_fit_scores = {
            item.strategy_id: item.score
            for item in self.compatibility_engine.score_candidates(
                strategy_ids=strategy_ids,
                current_regime=regime_summary,
                history=history_stats,
                global_scores=global_scores,
                asof_timestamp=asof,
            )
        }

        reranked_pool = self.reranker.rerank(
            pool=pool_items,
            asof_timestamp=asof,
            current_regime=regime_summary.dominant_regime,
            global_scores=global_scores,
            regime_fit_scores=regime_fit_scores,
            recent_scores=degradation.recent_scores,
            degradation_scores=degradation.scores,
        )
        decisions = self._build_decisions(
            previous_pool=pool_items,
            reranked_pool=reranked_pool.all_strategies,
            degradation_scores=degradation.scores,
            degradation_severity={item.strategy_id: item.severity for item in degradation.records},
            regime_fit_scores=regime_fit_scores,
            recent_scores=degradation.recent_scores,
        )
        evolution_candidates = [item.strategy_id for item in decisions if item.should_send_to_evolution]

        final_trigger = self.trigger_engine.decide(
            asof_timestamp=asof,
            last_evaluation_timestamp=last_evaluation_timestamp,
            degradation_scores=degradation.scores,
            decisions=decisions,
            previous_regime=previous_regime,
            current_regime=regime_summary.dominant_regime,
            forced=force,
            cadence=cadence or self.config.cadence,
        )

        return ContinuousEvaluationResult(
            asof_timestamp=asof,
            trigger=final_trigger,
            pool=reranked_pool,
            decisions=decisions,
            evolution_candidates=evolution_candidates,
            report={
                "evaluated": True,
                "strategy_count": len(strategy_ids),
                "active_count": len(reranked_pool.active),
                "standby_count": len(reranked_pool.standby),
                "inactive_count": len(reranked_pool.inactive),
                "degradation_summary": degradation.summary,
                "cycle_steps": [
                    "recent_performance_monitoring",
                    "degradation_analysis",
                    "dynamic_re_ranking",
                    "activation_deactivation_decisions",
                    "evolution_trigger_check",
                ],
            },
        )

    def _build_global_score_map(
        self,
        *,
        pool_items: Sequence[ActiveStrategy],
        history: Mapping[str, Any],
    ) -> dict[str, float]:
        """Resolve global score from pool metadata with history fallback."""

        out: dict[str, float] = {}
        for item in pool_items:
            pool_value = item.component_scores.get("global_score")
            if pool_value is not None:
                out[item.strategy_id] = float(pool_value)
                continue
            stats = history.get(item.strategy_id)
            out[item.strategy_id] = 0.5 if stats is None else float(getattr(stats, "global_score", 0.5))
        return out

    def _build_hold_decisions(
        self,
        strategies: Sequence[ActiveStrategy],
        *,
        degradation_scores: Mapping[str, float],
    ) -> list[StrategyDecision]:
        """Build no-change decisions when trigger is not due."""

        decisions: list[StrategyDecision] = []
        for item in strategies:
            if item.status == "active":
                action = "keep active"
            elif item.status == "standby":
                action = "move to standby"
            else:
                action = "deactivate"
            decisions.append(
                StrategyDecision(
                    strategy_id=item.strategy_id,
                    action=action,
                    previous_status=item.status,
                    new_status=item.status,
                    reason="trigger_not_due_status_unchanged",
                    ranking_score=item.ranking_score,
                    degradation_score=float(degradation_scores.get(item.strategy_id, 0.0)),
                    regime_fit=float(item.component_scores.get("regime_fit", 0.0)),
                    recent_score=float(item.component_scores.get("recent_score", 0.0)),
                    should_send_to_evolution=False,
                )
            )
        return decisions

    def _build_decisions(
        self,
        *,
        previous_pool: Sequence[ActiveStrategy],
        reranked_pool: Sequence[ActiveStrategy],
        degradation_scores: Mapping[str, float],
        degradation_severity: Mapping[str, str],
        regime_fit_scores: Mapping[str, float],
        recent_scores: Mapping[str, float],
    ) -> list[StrategyDecision]:
        """Create explicit action decisions by comparing previous and new pool states."""

        previous_status = {item.strategy_id: item.status for item in previous_pool}
        decisions: list[StrategyDecision] = []
        for item in reranked_pool:
            strategy_id = item.strategy_id
            prev = previous_status.get(strategy_id, "inactive")
            new = item.status
            degradation_score = float(degradation_scores.get(strategy_id, 0.0))
            severity = degradation_severity.get(strategy_id, "none")
            send_to_evolution = degradation_score >= self.config.send_to_evolution_threshold
            if self.config.force_send_on_critical_degradation and severity == "critical":
                send_to_evolution = True

            if send_to_evolution:
                action = "send to evolution cycle"
                reason = f"degradation={degradation_score:.3f}, severity={severity}"
            elif new == "active":
                action = "keep active"
                reason = "top_rank_after_re_evaluation"
            elif new == "standby":
                action = "move to standby"
                reason = "demoted_to_standby_after_re_ranking"
            else:
                action = "deactivate"
                reason = "inactive_after_re_ranking"

            decisions.append(
                StrategyDecision(
                    strategy_id=strategy_id,
                    action=action,
                    previous_status=prev,
                    new_status=new,
                    reason=reason,
                    ranking_score=item.ranking_score,
                    degradation_score=degradation_score,
                    regime_fit=float(regime_fit_scores.get(strategy_id, 0.0)),
                    recent_score=float(recent_scores.get(strategy_id, 0.0)),
                    should_send_to_evolution=send_to_evolution,
                    metadata={
                        "previous_status": prev,
                        "new_status": new,
                        "degradation_severity": severity,
                    },
                )
            )
        return decisions


def _neutral_regime(asof_timestamp: datetime) -> CurrentRegimeSummary:
    """Return neutral fallback regime summary."""

    return CurrentRegimeSummary(
        asof_timestamp=asof_timestamp,
        lookback_bars=1,
        current_label=RegimeLabel(
            timestamp=asof_timestamp,
            regime_type="range",
            confidence=0.0,
            volatility_regime="normal volatility",
            volatility_pattern="neutral",
            tags=("range", "normal volatility"),
        ),
        dominant_regime="range",
        dominant_volatility="normal volatility",
        dominant_pattern="neutral",
        confidence=0.0,
        regime_distribution={"range": 1.0},
        volatility_distribution={"normal volatility": 1.0},
        pattern_distribution={"neutral": 1.0},
        tags=("range", "normal volatility"),
    )


def _index_by_id(items: Sequence[ActiveStrategy]) -> dict[str, ActiveStrategy]:
    """Create strategy lookup map."""

    return {item.strategy_id: item for item in items}
