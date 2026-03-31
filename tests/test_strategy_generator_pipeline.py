"""Unit tests for strategy generator pipeline components."""

from __future__ import annotations

import unittest

from strategies.generator import (
    CandidateStrategyGenerator,
    ParamGridGenerator,
    RandomSampler,
    StrategyCombinationFilter,
    StrategyConfigGenerator,
    StrategyDeduplicator,
)
from strategies.models import StrategyConfig, StrategyTemplate
from strategies.registry import StrategyTemplateRegistry


class StrategyGeneratorPipelineTest(unittest.TestCase):
    """Validate modular generator layer behavior."""

    def test_param_grid_generation_is_deterministic(self) -> None:
        """Grid generation should follow sorted key order."""

        grid = ParamGridGenerator().generate({"b": [2, 3], "a": [1]})
        self.assertEqual(grid, [{"a": 1, "b": 2}, {"a": 1, "b": 3}])

    def test_random_sampler_is_seeded(self) -> None:
        """Random sampler should be deterministic for same seed."""

        sampler = RandomSampler()
        items = list(range(20))
        first = sampler.sample(items, max_samples=5, random_state=7)
        second = sampler.sample(items, max_samples=5, random_state=7)
        self.assertEqual(first, second)

    def test_combination_filter_rejects_nonsensical_fast_slow(self) -> None:
        """Filter should reject invalid fast/slow parameter pair."""

        registry = StrategyTemplateRegistry()
        template = registry.get("trend_continuation_v1")
        result = StrategyCombinationFilter().filter(
            template=template,
            combinations=[{"ema_fast": 50, "ema_slow": 20, "atr_len": 14, "stop_atr_mult": 1.0, "tp_rr": 2.0}],
        )
        self.assertEqual(len(result.accepted), 0)
        self.assertEqual(result.rejected[0].reason, "nonsensical_fast_slow_pair")

    def test_deduplicator_removes_same_config_payload(self) -> None:
        """Deduplicator should remove repeated config signatures."""

        template = StrategyTemplateRegistry().get("trend_pullback_v1")
        cfg_a = StrategyConfig.from_template(
            strategy_id="a",
            template=template,
            params={"ema_fast": 9, "ema_slow": 34, "pullback_rsi_max": 50.0, "stop_atr_mult": 1.0, "tp_rr": 1.0},
        )
        cfg_b = StrategyConfig.from_template(
            strategy_id="b",
            template=template,
            params={"ema_fast": 9, "ema_slow": 34, "pullback_rsi_max": 50.0, "stop_atr_mult": 1.0, "tp_rr": 1.0},
        )
        dedup = StrategyDeduplicator().deduplicate([cfg_a, cfg_b])
        self.assertEqual(len(dedup.unique), 1)
        self.assertEqual(dedup.duplicates_removed, 1)

    def test_strategy_config_generator_returns_stats(self) -> None:
        """Pipeline generator should return config list and generation stats."""

        template = StrategyTemplateRegistry().get("trend_continuation_v1")
        generator = StrategyConfigGenerator()
        result = generator.generate(
            template=template,
            parameter_space={},
            generation=3,
            max_candidates=10,
            random_state=42,
            include_candidates=True,
        )
        self.assertIsNotNone(result.stats)
        self.assertEqual(len(result.strategy_configs), 10)
        self.assertEqual(result.stats.final_count, 10)  # type: ignore[union-attr]
        self.assertEqual(len(result.candidate_strategies), 10)
        self.assertGreaterEqual(result.stats.semantic_group_count, 1)  # type: ignore[union-attr]
        self.assertIn("seed", result.stats.source_distribution)  # type: ignore[union-attr]

    def test_candidate_generator_backward_compatibility(self) -> None:
        """CandidateStrategyGenerator should still return candidate list."""

        template = StrategyTemplateRegistry().get("mean_reversion_v1")
        candidates = CandidateStrategyGenerator().generate(
            template=template,
            parameter_space={},
            generation=1,
            max_candidates=5,
            random_state=11,
        )
        self.assertEqual(len(candidates), 5)
        self.assertTrue(all(item.exact_fingerprint for item in candidates))
        self.assertTrue(all(item.semantic_signature for item in candidates))


if __name__ == "__main__":
    unittest.main()
