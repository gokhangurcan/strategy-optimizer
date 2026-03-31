"""Crossover operators for strategy evolution."""

from __future__ import annotations

import random
from typing import Any

from app.utils import utc_now
from evolution.models import CrossoverConfig
from strategies.models import CandidateStrategy, ExitRule, RuleCondition, RuleSet, StrategyConfig


class StrategyCrossover:
    """Create child strategies by mixing two parents."""

    def __init__(self, config: CrossoverConfig) -> None:
        self.config = config

    def crossover(
        self,
        parent_a: CandidateStrategy,
        parent_b: CandidateStrategy,
        *,
        generation: int,
        child_index: int,
        rng: random.Random,
        structural: bool = False,
        source: str = "crossover",
    ) -> CandidateStrategy | None:
        """Create crossover child candidate from two parents."""

        config_a = parent_a.config
        config_b = parent_b.config

        if not self._family_compatible(config_a, config_b):
            return None
        if not self._template_compatible(config_a, config_b):
            return None

        base = config_a if rng.random() >= 0.5 else config_b
        other = config_b if base is config_a else config_a

        params = self._merge_params(config_a.params, config_b.params, rng=rng, structural=structural)
        backtest_settings = self._merge_dict(config_a.backtest_settings, config_b.backtest_settings, rng=rng)
        metadata = self._merge_dict(config_a.metadata, config_b.metadata, rng=rng)
        mutation_distance = self._parameter_distance(params, config_a.params, config_b.params)
        metadata.update(
            {
                "evolution_source": source,
                "parent_ids": [parent_a.strategy_id, parent_b.strategy_id],
                "evolved_generation": generation,
                "mutation_strength": float(max(0.05, mutation_distance)),
                "mutation_distance": float(mutation_distance),
                "crossover_mode": "structural" if structural else "parametric",
            }
        )
        metadata.setdefault("first_seen_cycle", generation)
        metadata.setdefault("first_seen_time", utc_now().isoformat())

        direction_rules = self._merge_ruleset(
            base.direction_rules,
            other.direction_rules,
            rng=rng,
            structural=structural,
        )
        entry_rules = self._merge_ruleset(
            base.entry_rules,
            other.entry_rules,
            rng=rng,
            structural=structural,
        )
        filter_rules = self._merge_ruleset(
            base.filter_rules,
            other.filter_rules,
            rng=rng,
            structural=structural,
        )
        stop_rule = self._merge_exit_rule(base.stop_rule, other.stop_rule, rng=rng, structural=structural)
        take_profit_rule = self._merge_exit_rule(base.take_profit_rule, other.take_profit_rule, rng=rng, structural=structural)

        if structural and rng.random() < self.config.block_mix_probability:
            direction_rules, entry_rules, filter_rules = self._mix_rule_blocks(
                parent_a=base,
                parent_b=other,
                merged_direction=direction_rules,
                merged_entry=entry_rules,
                merged_filter=filter_rules,
                rng=rng,
            )

        if structural and rng.random() < self.config.entry_exit_mix_probability:
            stop_rule, take_profit_rule = self._mix_entry_exit_logic(
                stop_a=base.stop_rule,
                tp_a=base.take_profit_rule,
                stop_b=other.stop_rule,
                tp_b=other.take_profit_rule,
                merged_stop=stop_rule,
                merged_tp=take_profit_rule,
                rng=rng,
            )

        child_id = f"{base.template_name}_g{generation}_cx{child_index:05d}"
        child_config = StrategyConfig(
            id=child_id,
            family=base.family,
            template_name=base.template_name,
            components=base.components,
            params=params,
            direction_rules=direction_rules,
            entry_rules=entry_rules,
            filter_rules=filter_rules,
            stop_rule=stop_rule,
            take_profit_rule=take_profit_rule,
            backtest_settings=backtest_settings,
            random_state=base.random_state,
            metadata=metadata,
        )
        try:
            child_config.validate()
        except Exception:
            return None

        lineage = [*parent_a.lineage, parent_a.strategy_id, parent_b.strategy_id]
        return CandidateStrategy(config=child_config, generation=generation, lineage=lineage)

    def _merge_params(
        self,
        params_a: dict[str, Any],
        params_b: dict[str, Any],
        *,
        rng: random.Random,
        structural: bool = False,
    ) -> dict[str, Any]:
        """Merge parent parameters key-wise."""

        keys = sorted(set(params_a.keys()) | set(params_b.keys()))
        merged: dict[str, Any] = {}
        for key in keys:
            in_a = key in params_a
            in_b = key in params_b
            if in_a and in_b:
                left = params_a[key]
                right = params_b[key]
                if (
                    isinstance(left, (int, float))
                    and isinstance(right, (int, float))
                    and not isinstance(left, bool)
                    and not isinstance(right, bool)
                    and rng.random() < self.config.numeric_blend_probability
                ):
                    blended = (float(left) + float(right)) / 2.0
                    if structural and rng.random() < self.config.param_extrapolation_probability:
                        alpha = rng.uniform(-0.25, 1.25)
                        blended = float(left) + (float(right) - float(left)) * alpha
                    if isinstance(left, int) and isinstance(right, int):
                        merged[key] = max(1, int(round(blended)))
                    else:
                        merged[key] = blended
                else:
                    merged[key] = left if rng.random() >= 0.5 else right
            elif in_a:
                merged[key] = params_a[key]
            else:
                merged[key] = params_b[key]
        return merged

    def _merge_dict(self, a: dict[str, Any], b: dict[str, Any], *, rng: random.Random) -> dict[str, Any]:
        """Merge two dictionaries deterministically with random tie-breaks."""

        keys = sorted(set(a.keys()) | set(b.keys()))
        merged: dict[str, Any] = {}
        for key in keys:
            if key in a and key in b:
                merged[key] = a[key] if rng.random() >= 0.5 else b[key]
            elif key in a:
                merged[key] = a[key]
            else:
                merged[key] = b[key]
        return merged

    def _merge_ruleset(self, left: RuleSet, right: RuleSet, *, rng: random.Random, structural: bool = False) -> RuleSet:
        """Merge rulesets by condition-level mixing for stronger crossover diversity."""

        if not left.conditions:
            return right
        if not right.conditions:
            return left
        mix_probability = self.config.rule_structural_mix_probability if structural else self.config.rule_mix_probability
        if rng.random() >= mix_probability:
            return left if rng.random() >= 0.5 else right

        max_len = max(len(left.conditions), len(right.conditions))
        merged_conditions: list[RuleCondition] = []
        for idx in range(max_len):
            source = None
            if idx < len(left.conditions) and idx < len(right.conditions):
                source = left.conditions[idx] if rng.random() >= 0.5 else right.conditions[idx]
            elif idx < len(left.conditions):
                source = left.conditions[idx]
            elif idx < len(right.conditions):
                source = right.conditions[idx]
            if source is not None:
                merged_conditions.append(source)

        if not merged_conditions:
            merged_conditions.append(left.conditions[0])
        if structural:
            if len(merged_conditions) > 1 and rng.random() < self.config.structural_rule_drop_probability:
                merged_conditions.pop(rng.randrange(len(merged_conditions)))
            if merged_conditions and rng.random() < self.config.structural_rule_add_probability:
                donor = left.conditions if rng.random() >= 0.5 else right.conditions
                merged_conditions.append(donor[rng.randrange(len(donor))])
        logic = left.logic if rng.random() >= 0.5 else right.logic
        if structural and rng.random() < 0.35:
            logic = "any" if logic == "all" else "all"
        return RuleSet(logic=logic, conditions=tuple(merged_conditions), name=left.name or right.name)

    def _merge_exit_rule(self, left: ExitRule, right: ExitRule, *, rng: random.Random, structural: bool = False) -> ExitRule:
        """Merge exit-rule parameters while preserving valid rule type."""

        if left.rule_type != right.rule_type:
            return left if rng.random() >= 0.5 else right
        params = self._merge_params(dict(left.params), dict(right.params), rng=rng, structural=structural)
        trigger = left.trigger if rng.random() >= 0.5 else right.trigger
        return ExitRule(rule_type=left.rule_type, params=params, trigger=trigger)

    def _mix_rule_blocks(
        self,
        *,
        parent_a: StrategyConfig,
        parent_b: StrategyConfig,
        merged_direction: RuleSet,
        merged_entry: RuleSet,
        merged_filter: RuleSet,
        rng: random.Random,
    ) -> tuple[RuleSet, RuleSet, RuleSet]:
        """Mix complete direction/entry/filter rule blocks across parents."""

        direction_choices = [parent_a.direction_rules, parent_b.direction_rules, merged_direction]
        entry_choices = [parent_a.entry_rules, parent_b.entry_rules, merged_entry]
        filter_choices = [parent_a.filter_rules, parent_b.filter_rules, merged_filter]
        direction = direction_choices[rng.randrange(len(direction_choices))]
        entry = entry_choices[rng.randrange(len(entry_choices))]
        filters = filter_choices[rng.randrange(len(filter_choices))]

        if len(entry.conditions) == 0:
            entry = merged_entry if len(merged_entry.conditions) > 0 else parent_a.entry_rules
        if len(direction.conditions) == 0:
            direction = merged_direction if len(merged_direction.conditions) > 0 else parent_a.direction_rules

        if len(filters.conditions) > 0 and rng.random() < self.config.structural_rule_drop_probability:
            trimmed = tuple(filters.conditions[:-1]) if len(filters.conditions) > 1 else tuple()
            filters = RuleSet(logic=filters.logic, conditions=trimmed, name=filters.name)
        return direction, entry, filters

    def _mix_entry_exit_logic(
        self,
        *,
        stop_a: ExitRule,
        tp_a: ExitRule,
        stop_b: ExitRule,
        tp_b: ExitRule,
        merged_stop: ExitRule,
        merged_tp: ExitRule,
        rng: random.Random,
    ) -> tuple[ExitRule, ExitRule]:
        """Mix exit blocks to cross-wire entry style with alternate exits."""

        stop_choices = [stop_a, stop_b, merged_stop, tp_a, tp_b]
        tp_choices = [tp_a, tp_b, merged_tp, stop_a, stop_b]
        stop = stop_choices[rng.randrange(len(stop_choices))]
        take_profit = tp_choices[rng.randrange(len(tp_choices))]
        if stop.rule_type == take_profit.rule_type and rng.random() < 0.6:
            take_profit = merged_tp if merged_tp.rule_type != stop.rule_type else tp_b
        return stop, take_profit

    def _parameter_distance(self, merged: dict[str, Any], left: dict[str, Any], right: dict[str, Any]) -> float:
        """Estimate normalized distance of child params from parent params."""

        keys = sorted(set(merged.keys()) | set(left.keys()) | set(right.keys()))
        if not keys:
            return 0.0

        def _distance(a: Any, b: Any) -> float:
            if isinstance(a, bool) and isinstance(b, bool):
                return 0.0 if a == b else 1.0
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                denom = max(1.0, abs(float(a)), abs(float(b)))
                return abs(float(a) - float(b)) / denom
            return 0.0 if a == b else 1.0

        distances: list[float] = []
        for key in keys:
            value = merged.get(key)
            left_dist = _distance(value, left.get(key))
            right_dist = _distance(value, right.get(key))
            distances.append(min(left_dist, right_dist))
        return float(sum(distances) / len(distances))

    def _family_compatible(self, left: StrategyConfig, right: StrategyConfig) -> bool:
        """Check whether families are allowed for crossover."""

        if self.config.allow_cross_family:
            return True
        return left.family == right.family

    def _template_compatible(self, left: StrategyConfig, right: StrategyConfig) -> bool:
        """Check whether templates are allowed for crossover."""

        if self.config.allow_cross_template:
            return True
        return left.template_name == right.template_name
