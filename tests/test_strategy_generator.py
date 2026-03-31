"""Pytest coverage for strategy generator pipeline components."""

from __future__ import annotations

from strategies.generator import (
    CandidateStrategyGenerator,
    ParamGridGenerator,
    RandomSampler,
    StrategyCombinationFilter,
    StrategyConfigGenerator,
    StrategyDeduplicator,
)
from strategies.models import StrategyConfig
from strategies.registry import StrategyTemplateRegistry


def test_param_grid_generation_is_deterministic() -> None:
    """Grid generation should follow sorted key order."""

    grid = ParamGridGenerator().generate({"b": [2, 3], "a": [1]})
    assert grid == [{"a": 1, "b": 2}, {"a": 1, "b": 3}]


def test_random_sampler_is_seeded() -> None:
    """Random sampler should be deterministic for same seed."""

    sampler = RandomSampler()
    items = list(range(20))
    first = sampler.sample(items, max_samples=5, random_state=7)
    second = sampler.sample(items, max_samples=5, random_state=7)
    assert first == second


def test_combination_filter_rejects_nonsensical_fast_slow() -> None:
    """Filter should reject invalid fast/slow parameter pair."""

    template = StrategyTemplateRegistry().get("trend_continuation_v1")
    result = StrategyCombinationFilter().filter(
        template=template,
        combinations=[{"ema_fast": 50, "ema_slow": 20, "atr_len": 14, "stop_atr_mult": 1.0, "tp_rr": 2.0}],
    )
    assert len(result.accepted) == 0
    assert result.rejected[0].reason == "nonsensical_fast_slow_pair"


def test_deduplicator_removes_same_config_payload() -> None:
    """Deduplicator should remove repeated config signatures."""

    template = StrategyTemplateRegistry().get("trend_pullback_v1")
    cfg_a = StrategyConfig.from_template(
        strategy_id="a",
        template=template,
        params={"ema_fast": 9, "ema_slow": 34, "pullback_rsi_max": 45.0, "stop_atr_mult": 1.0, "tp_rr": 1.0},
    )
    cfg_b = StrategyConfig.from_template(
        strategy_id="b",
        template=template,
        params={"ema_fast": 9, "ema_slow": 34, "pullback_rsi_max": 45.0, "stop_atr_mult": 1.0, "tp_rr": 1.0},
    )
    dedup = StrategyDeduplicator().deduplicate([cfg_a, cfg_b])
    assert len(dedup.unique) == 1
    assert dedup.duplicates_removed == 1


def test_strategy_config_generator_returns_stats() -> None:
    """Pipeline generator should return config list and generation stats."""

    template = StrategyTemplateRegistry().get("trend_continuation_v1")
    result = StrategyConfigGenerator().generate(
        template=template,
        parameter_space={},
        generation=3,
        max_candidates=10,
        random_state=42,
        include_candidates=True,
    )
    assert result.stats is not None
    assert len(result.strategy_configs) == 10
    assert result.stats.final_count == 10
    assert len(result.candidate_strategies) == 10
    assert result.stats.semantic_group_count >= 1
    assert "seed" in result.stats.source_distribution


def test_strategy_generator_is_deterministic_for_seed() -> None:
    """Same template and random_state should create identical candidate ids."""

    template = StrategyTemplateRegistry().get("mean_reversion_v1")
    generator = CandidateStrategyGenerator()
    first = generator.generate(
        template=template,
        parameter_space={},
        generation=1,
        max_candidates=10,
        random_state=11,
    )
    second = generator.generate(
        template=template,
        parameter_space={},
        generation=1,
        max_candidates=10,
        random_state=11,
    )
    assert [item.config.id for item in first] == [item.config.id for item in second]


def test_candidate_generator_backward_compatibility() -> None:
    """CandidateStrategyGenerator should return a candidate list."""

    template = StrategyTemplateRegistry().get("mean_reversion_v1")
    candidates = CandidateStrategyGenerator().generate(
        template=template,
        parameter_space={},
        generation=1,
        max_candidates=5,
        random_state=11,
    )
    assert len(candidates) == 5
    assert all(item.exact_fingerprint for item in candidates)
    assert all(item.semantic_signature for item in candidates)


def test_structural_variants_increase_rule_structure_diversity() -> None:
    """Generator should emit multiple rule structures when template supports it."""

    template = StrategyTemplateRegistry().get("hybrid_v1")
    result = CandidateStrategyGenerator().generate_with_stats(
        template=template,
        parameter_space={},
        generation=2,
        max_candidates=12,
        random_state=17,
    )
    structures = {item.rule_structure_signature for item in result.candidate_strategies}
    assert len(result.candidate_strategies) == 12
    assert len(structures) >= 2
