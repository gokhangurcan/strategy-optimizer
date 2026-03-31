"""Unit tests for strategy domain models and template registry."""

from __future__ import annotations

import unittest

from strategies import StrategyTemplateRegistry
from strategies.generator import CandidateStrategyGenerator
from strategies.models import ExitRule, RuleCondition, RuleSet, StrategyConfig, StrategyTemplate


class StrategyDomainTest(unittest.TestCase):
    """Validate strategy config, template validation, and registry behavior."""

    def test_registry_contains_default_templates(self) -> None:
        """Default template registry should include core families."""

        registry = StrategyTemplateRegistry()
        names = set(registry.list_templates())
        expected = {
            "trend_continuation_v1",
            "trend_pullback_v1",
            "breakout_expansion_v1",
            "liquidity_reversal_v1",
            "mean_reversion_v1",
            "hybrid_v1",
        }
        self.assertEqual(names, expected)

    def test_strategy_config_validation_and_fingerprint(self) -> None:
        """StrategyConfig from template should validate and hash deterministically."""

        template = StrategyTemplate(
            family="unit_family",
            template_name="unit_template",
            components=("direction", "entry", "risk"),
            direction_rules=RuleSet(logic="all", conditions=(RuleCondition(left="ema_10", operator="gt", right="ema_20"),)),
            entry_rules=RuleSet(logic="all", conditions=(RuleCondition(left="bos_bull_close_ps3", operator="eq", right=1.0),)),
            stop_rule=ExitRule(rule_type="fixed_pct", params={"pct": 0.01}),
            take_profit_rule=ExitRule(rule_type="risk_reward", params={"rr": 2.0}),
            params={"ema_fast": [10, 20], "ema_slow": [30, 40]},
        )
        config = StrategyConfig.from_template(
            strategy_id="unit_strategy_001",
            template=template,
            params={"ema_fast": 10, "ema_slow": 30},
            random_state=7,
        )
        config.validate()
        fp_first = config.fingerprint()
        fp_second = config.fingerprint()
        self.assertEqual(fp_first, fp_second)

    def test_invalid_template_or_params_raise(self) -> None:
        """Validation should fail on invalid template definitions or param values."""

        bad_template = StrategyTemplate(
            family="bad",
            template_name="bad_template",
            components=tuple(),
            direction_rules=RuleSet(logic="all", conditions=(RuleCondition(left="a", operator="gt", right=0),)),
            entry_rules=RuleSet(logic="all", conditions=(RuleCondition(left="b", operator="gt", right=0),)),
            stop_rule=ExitRule(rule_type="fixed_pct", params={"pct": 0.01}),
            take_profit_rule=ExitRule(rule_type="risk_reward", params={"rr": 2.0}),
        )
        with self.assertRaises(ValueError):
            bad_template.validate()

        good_template = StrategyTemplate(
            family="good",
            template_name="good_template",
            components=("direction",),
            direction_rules=RuleSet(logic="all", conditions=(RuleCondition(left="a", operator="gt", right=0),)),
            entry_rules=RuleSet(logic="all", conditions=(RuleCondition(left="b", operator="gt", right=0),)),
            stop_rule=ExitRule(rule_type="fixed_pct", params={"pct": 0.01}),
            take_profit_rule=ExitRule(rule_type="risk_reward", params={"rr": 2.0}),
            params={"x": [1, 2]},
        )
        with self.assertRaises(ValueError):
            StrategyConfig.from_template(strategy_id="s1", template=good_template, params={"x": 3})

    def test_generator_works_with_registry_template(self) -> None:
        """Generator should create deterministic candidates from registry template."""

        registry = StrategyTemplateRegistry()
        template = registry.get("trend_continuation_v1")
        generator = CandidateStrategyGenerator()
        candidates = generator.generate(
            template=template,
            parameter_space={},
            generation=2,
            max_candidates=3,
            random_state=99,
        )
        ids = [item.config.id for item in candidates]
        self.assertEqual(ids, sorted(ids))
        self.assertEqual(len(candidates), 3)
        for candidate in candidates:
            self.assertTrue(candidate.exact_fingerprint)
            self.assertTrue(candidate.semantic_signature)
            self.assertTrue(candidate.rule_structure_signature)
            self.assertEqual(candidate.source_type, "seed")


if __name__ == "__main__":
    unittest.main()
