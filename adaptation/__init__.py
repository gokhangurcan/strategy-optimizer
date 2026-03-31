"""Adaptation-layer exports."""

from adaptation.active_pool import ActivePoolAssembler
from adaptation.continuous_evaluation import ContinuousEvaluationConfig, ContinuousEvaluator
from adaptation.degradation import DegradationAnalyzer, DegradationConfig
from adaptation.models import (
    ActivePoolConfig,
    ActivePoolRankingWeights,
    ActivePoolResult,
    ActiveStrategy,
    ContinuousEvaluationResult,
    DegradationInsight,
    DegradationReport,
    EvaluationCadence,
    EvaluationTriggerDecision,
    StrategyDecision,
    StrategyRankingBreakdown,
)
from adaptation.re_ranking import PoolReRanker, ReRankingConfig
from adaptation.service import AdaptationService
from adaptation.triggers import ContinuousEvaluationTrigger, TriggerConfig

__all__ = [
    "ActivePoolAssembler",
    "ActivePoolConfig",
    "ActivePoolRankingWeights",
    "ActivePoolResult",
    "ActiveStrategy",
    "AdaptationService",
    "ContinuousEvaluationConfig",
    "ContinuousEvaluationResult",
    "ContinuousEvaluationTrigger",
    "ContinuousEvaluator",
    "DegradationAnalyzer",
    "DegradationConfig",
    "DegradationInsight",
    "DegradationReport",
    "EvaluationCadence",
    "EvaluationTriggerDecision",
    "PoolReRanker",
    "ReRankingConfig",
    "StrategyDecision",
    "StrategyRankingBreakdown",
    "TriggerConfig",
]
