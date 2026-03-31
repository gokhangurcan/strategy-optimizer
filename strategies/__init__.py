"""Strategy templates and candidate generation."""

from strategies.generator import (
    CandidateStrategyGenerator,
    GenerationStats,
    PreFilterResult,
    RejectedConfig,
    StrategyConfigPreFilter,
    StrategyConfigGenerator,
    StrategyGenerationResult,
)
from strategies.models import (
    CandidateStrategy,
    ExitRule,
    RuleCondition,
    RuleSet,
    StrategyConfig,
    StrategyResult,
    StrategyTemplate,
)
from strategies.registry import StrategyTemplateRegistry
from strategies.signatures import (
    exact_strategy_signature,
    rule_structure_signature,
    semantic_strategy_signature,
)

__all__ = [
    "RuleCondition",
    "RuleSet",
    "ExitRule",
    "StrategyTemplate",
    "StrategyConfig",
    "CandidateStrategy",
    "StrategyResult",
    "StrategyTemplateRegistry",
    "StrategyConfigGenerator",
    "StrategyGenerationResult",
    "GenerationStats",
    "RejectedConfig",
    "PreFilterResult",
    "StrategyConfigPreFilter",
    "CandidateStrategyGenerator",
    "exact_strategy_signature",
    "semantic_strategy_signature",
    "rule_structure_signature",
]
