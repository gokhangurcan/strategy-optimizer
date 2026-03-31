"""Pytest coverage for evolution engine (mutation/crossover/population)."""

from __future__ import annotations

import random

from evolution.crossover import StrategyCrossover
from evolution.evolver import EvolutionEngine
from evolution.models import CrossoverConfig, EvolutionConfig
from evolution.mutations import StrategyMutator
from evolution.service import EvolutionService
from strategies.models import CandidateStrategy, ExitRule, RuleCondition, RuleSet, StrategyConfig


def _build_candidate(
    strategy_id: str,
    *,
    family: str = "trend_continuation",
    template_name: str = "trend_continuation_v1",
    generation: int = 0,
    ema_fast: int = 12,
    ema_slow: int = 34,
    stop_mult: float = 1.5,
    tp_rr: float = 2.0,
) -> CandidateStrategy:
    """Create deterministic candidate strategy for evolution tests."""

    config = StrategyConfig(
        id=strategy_id,
        family=family,
        template_name=template_name,
        components=("direction", "entry", "filters", "risk"),
        params={
            "ema_fast": ema_fast,
            "ema_slow": ema_slow,
            "stop_atr_mult": stop_mult,
            "tp_rr": tp_rr,
        },
        direction_rules=RuleSet(
            logic="all",
            conditions=(RuleCondition(left="ema_12", operator="gt", right="ema_34"),),
        ),
        entry_rules=RuleSet(
            logic="all",
            conditions=(RuleCondition(left="bos_bull_close_ps3", operator="eq", right=1.0),),
        ),
        filter_rules=RuleSet(
            logic="all",
            conditions=(RuleCondition(left="atr_14", operator="gt", right=0.0),),
        ),
        stop_rule=ExitRule(rule_type="atr_multiple", params={"atr_feature": "atr_14", "multiplier": stop_mult}),
        take_profit_rule=ExitRule(rule_type="risk_reward", params={"rr": tp_rr}),
        backtest_settings={"allow_short": False, "max_holding_bars": 96},
        random_state=7,
        metadata={},
    )
    return CandidateStrategy(config=config, generation=generation, lineage=[strategy_id])


def test_mutation_and_crossover_examples() -> None:
    """Mutation should tweak params; crossover should combine two parents."""

    parent_a = _build_candidate("p_a", ema_fast=10, ema_slow=34, stop_mult=1.2, tp_rr=1.8)
    parent_b = _build_candidate("p_b", ema_fast=20, ema_slow=55, stop_mult=2.0, tp_rr=2.5)

    mutator = StrategyMutator(EvolutionConfig().mutation)
    mutated = mutator.mutate_candidate(
        parent_a,
        generation=1,
        child_index=0,
        rng=random.Random(11),
        strength=1.0,
        source="mutation",
    )
    assert mutated is not None
    assert mutated.config.id != parent_a.config.id
    assert mutated.config.params != parent_a.config.params

    crossover = StrategyCrossover(CrossoverConfig(allow_cross_family=False, allow_cross_template=True))
    crossed = crossover.crossover(parent_a, parent_b, generation=1, child_index=1, rng=random.Random(13))
    assert crossed is not None
    assert crossed.config.params["ema_fast"] in {10, 20}
    assert crossed.config.params["ema_slow"] in {34, 55}


def test_population_builds_with_elite_children_novel() -> None:
    """EvolutionEngine should produce next generation from elite + children + novel."""

    elites = [
        _build_candidate("e_01", generation=3, ema_fast=12),
        _build_candidate("e_02", generation=3, ema_fast=14),
        _build_candidate("e_03", generation=3, ema_fast=16),
    ]

    result = EvolutionEngine(
        config=EvolutionConfig(
            elite_ratio=0.25,
            children_ratio=0.55,
            novel_ratio=0.20,
        )
    ).evolve(
        elite_candidates=elites,
        survivor_candidates=elites,
        population_size=12,
        generation=4,
        random_state=123,
    )

    assert len(result.population) == 12
    assert result.summary is not None
    assert result.summary.elite_kept >= 1
    assert result.summary.children_after_pruning >= 1
    assert result.summary.novel_after_pruning >= 0
    assert result.summary.final_population_size == 12
    for candidate in result.population:
        candidate.config.validate()
        assert candidate.generation == 4


def test_evolution_is_deterministic_for_seed() -> None:
    """Same input and random_state should produce identical population ids."""

    elites = [_build_candidate("det_01", generation=2), _build_candidate("det_02", generation=2, ema_fast=15)]
    engine = EvolutionEngine(config=EvolutionConfig())
    first = engine.evolve(
        elite_candidates=elites,
        survivor_candidates=elites,
        population_size=10,
        generation=3,
        random_state=999,
    )
    second = engine.evolve(
        elite_candidates=elites,
        survivor_candidates=elites,
        population_size=10,
        generation=3,
        random_state=999,
    )
    assert [item.config.id for item in first.population] == [item.config.id for item in second.population]


def test_evolution_service_backward_compatible_evolve() -> None:
    """Service should still return list on evolve(), with summary API available."""

    elites = [
        _build_candidate("svc_01", generation=5, ema_fast=11),
        _build_candidate("svc_02", generation=5, ema_fast=15),
    ]
    service = EvolutionService()

    population = service.evolve(
        elite_candidates=elites,
        population_size=8,
        generation=6,
        random_state=77,
    )
    detailed = service.evolve_with_summary(
        elite_candidates=elites,
        survivor_candidates=elites,
        population_size=8,
        generation=6,
        random_state=77,
    )

    assert len(population) == len(detailed.population)
    assert detailed.summary.final_population_size == len(detailed.population)
