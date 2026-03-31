"""Mutation operators for strategy evolution."""

from __future__ import annotations

import random
from typing import Any

from app.utils import utc_now
from evolution.models import MutationConfig
from strategies.models import CandidateStrategy, ExitRule, RuleCondition, RuleSet, StrategyConfig


class ParameterMutator:
    """Mutate parameter dictionary with small deterministic perturbations."""

    def __init__(self, config: MutationConfig) -> None:
        self.config = config

    def mutate(
        self,
        params: dict[str, Any],
        *,
        rng: random.Random,
        strength: float = 1.0,
        major: bool = False,
        edge_resample: bool = False,
        mutate_all: bool = False,
    ) -> dict[str, Any]:
        """Return mutated parameter dictionary."""

        if not params:
            return {}

        strength_scale = max(0.1, strength)
        mode_scale = 1.45 if major else 1.0
        rate = max(0.0, min(1.0, self.config.param_mutation_rate * strength_scale * mode_scale))
        base_jitter = max(0.0, self.config.numeric_jitter_pct * strength_scale * mode_scale)
        max_jitter = max(base_jitter, self.config.max_numeric_jitter_pct)
        mutated: dict[str, Any] = dict(params)
        keys = sorted(mutated.keys())
        selected_keys = list(keys) if mutate_all else [key for key in keys if rng.random() <= rate]

        min_mutated = max(1, int(self.config.min_mutated_params))
        forced_target = int(round(len(keys) * self.config.forced_mutation_ratio * max(0.5, strength_scale)))
        if major:
            forced_target = max(forced_target, int(round(len(keys) * 0.55)))
        min_target = min(len(keys), max(min_mutated, forced_target))
        while len(selected_keys) < min_target and len(selected_keys) < len(keys):
            key = keys[rng.randrange(len(keys))]
            if key not in selected_keys:
                selected_keys.append(key)

        mutated_any = False
        for key in sorted(selected_keys):
            value = mutated[key]
            force_major = major or (rng.random() <= (self.config.major_mutation_probability * max(0.5, strength_scale)))
            new_value = self._mutate_value(
                value,
                rng=rng,
                jitter=base_jitter,
                max_jitter=max_jitter,
                force_major=force_major,
                edge_resample=edge_resample,
            )
            if new_value != value:
                mutated[key] = new_value
                mutated_any = True

        if not mutated_any and keys:
            chosen_key = keys[rng.randrange(len(keys))]
            mutated[chosen_key] = self._mutate_value(
                mutated[chosen_key],
                rng=rng,
                jitter=base_jitter,
                max_jitter=max_jitter,
                force_major=True,
                edge_resample=edge_resample,
            )
        return mutated

    def _mutate_value(
        self,
        value: Any,
        *,
        rng: random.Random,
        jitter: float,
        max_jitter: float,
        force_major: bool,
        edge_resample: bool,
    ) -> Any:
        """Mutate one value based on type."""

        if isinstance(value, bool):
            if rng.random() <= self.config.bool_flip_probability:
                return not value
            return value

        if isinstance(value, int) and not isinstance(value, bool):
            if force_major and rng.random() <= self.config.parameter_jump_probability:
                return int(self._jump_numeric(value, rng=rng, is_int=True))
            if edge_resample and rng.random() <= self.config.edge_resample_probability:
                return self._edge_resample_numeric(value, rng=rng, is_int=True)
            active_jitter = max_jitter if force_major else jitter
            factor = 1.0 + rng.uniform(-active_jitter, active_jitter)
            mutated = int(round(value * factor))
            if mutated == value:
                delta = max(1, int(round(max(1.0, abs(value)) * (0.10 if force_major else 0.02))))
                mutated += delta if rng.random() >= 0.5 else -delta
            return max(1, mutated)

        if isinstance(value, float):
            if force_major and rng.random() <= self.config.parameter_jump_probability:
                return float(self._jump_numeric(value, rng=rng, is_int=False))
            if edge_resample and rng.random() <= self.config.edge_resample_probability:
                return float(self._edge_resample_numeric(value, rng=rng, is_int=False))
            active_jitter = max_jitter if force_major else jitter
            factor = 1.0 + rng.uniform(-active_jitter, active_jitter)
            mutated = float(value * factor)
            if mutated == value:
                epsilon = max(1e-6, abs(value) * (0.10 if force_major else 0.02))
                mutated += rng.uniform(-epsilon, epsilon)
            return max(1e-6, mutated)

        if isinstance(value, str):
            return value
        return value

    def _edge_resample_numeric(self, value: float, *, rng: random.Random, is_int: bool) -> float | int:
        """Push numeric parameters toward coarse edge regions for exploratory jumps."""

        magnitude = max(1.0, abs(float(value)))
        scale = rng.choice([0.55, 0.75, 1.35, 1.75, 2.25])
        candidate = float(value) * scale
        if candidate == float(value):
            candidate = float(value) + rng.choice([-1.0, 1.0]) * (magnitude * 0.35)
        if is_int:
            return max(1, int(round(candidate)))
        return float(candidate)

    def _jump_numeric(self, value: float, *, rng: random.Random, is_int: bool) -> float | int:
        """Apply stronger parameter jumps for exploratory major mutations."""

        base = float(value)
        scale = rng.choice([0.30, 0.50, 0.75, 1.60, 2.20, 3.00, 4.00])
        jumped = base * scale
        if is_int:
            if jumped == base:
                jumped = base + rng.choice([-3.0, -2.0, 2.0, 3.0])
            return max(1, int(round(jumped)))
        if jumped == base:
            jumped = base + rng.uniform(-abs(base) * 0.50, abs(base) * 0.50 if base != 0 else 1.0)
        return max(1e-6, float(jumped))


class RuleMutator:
    """Mutate rules and exit-rule parameters in small steps."""

    _OPERATOR_FLIPS: dict[str, str] = {
        "gt": "gte",
        "gte": "gt",
        "lt": "lte",
        "lte": "lt",
        "eq": "neq",
        "neq": "eq",
        "cross_above": "cross_below",
        "cross_below": "cross_above",
        "in": "not_in",
        "not_in": "in",
    }

    def __init__(self, config: MutationConfig) -> None:
        self.config = config

    def mutate_ruleset(
        self,
        ruleset: RuleSet,
        *,
        rng: random.Random,
        strength: float = 1.0,
        major: bool = False,
        structural_shift: bool = False,
        strategy_params: dict[str, Any] | None = None,
    ) -> RuleSet:
        """Return mutated ruleset with deterministic perturbations."""

        if len(ruleset.conditions) == 0:
            return ruleset

        rate_scale = 1.45 if major else 1.0
        rate = max(0.0, min(1.0, self.config.rule_mutation_rate * strength * rate_scale))
        mutated_conditions: list[RuleCondition] = []
        mutated_any = False

        for condition in ruleset.conditions:
            if rng.random() > rate:
                mutated_conditions.append(condition)
                continue
            mutated_any = True
            new_condition = self._mutate_condition(
                condition,
                rng=rng,
                strategy_params=strategy_params,
                major=major,
            )
            mutated_conditions.append(new_condition)

        if not mutated_any and mutated_conditions:
            idx = rng.randrange(len(mutated_conditions))
            mutated_conditions[idx] = self._mutate_condition(
                mutated_conditions[idx],
                rng=rng,
                strategy_params=strategy_params,
                major=major,
            )

        if major and structural_shift and rng.random() <= self.config.major_rule_rewire_probability:
            mutated_conditions = self._structural_rewire(
                mutated_conditions,
                rng=rng,
                strategy_params=strategy_params,
                major=major,
            )

        new_logic = ruleset.logic
        logic_toggle_probability = min(0.9, rate * (0.8 if major else 0.5))
        if rng.random() < logic_toggle_probability:
            new_logic = "any" if ruleset.logic == "all" else "all"

        return RuleSet(
            logic=new_logic,
            conditions=tuple(mutated_conditions),
            name=ruleset.name,
        )

    def mutate_exit_rule(
        self,
        exit_rule: ExitRule,
        *,
        rng: random.Random,
        strength: float = 1.0,
        major: bool = False,
    ) -> ExitRule:
        """Mutate exit-rule parameter values."""

        if not exit_rule.params:
            return exit_rule
        rate = max(0.0, min(1.0, self.config.rule_mutation_rate * strength * (1.35 if major else 1.0)))
        new_params: dict[str, Any] = dict(exit_rule.params)
        mutated_any = False
        for key in sorted(new_params.keys()):
            if rng.random() > rate:
                continue
            value = new_params[key]
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                jitter = self.config.numeric_jitter_pct
                if major or rng.random() <= self.config.major_mutation_probability:
                    jitter = max(jitter, self.config.max_numeric_jitter_pct)
                factor = 1.0 + rng.uniform(-jitter, jitter)
                if isinstance(value, int):
                    new_params[key] = max(1, int(round(value * factor)))
                else:
                    new_params[key] = float(value * factor)
                mutated_any = True
        if not mutated_any:
            return exit_rule
        return ExitRule(rule_type=exit_rule.rule_type, params=new_params, trigger=exit_rule.trigger)

    def _mutate_condition(
        self,
        condition: RuleCondition,
        *,
        rng: random.Random,
        strategy_params: dict[str, Any] | None,
        major: bool,
    ) -> RuleCondition:
        """Mutate one rule condition."""

        operator = condition.operator
        if rng.random() < 0.4:
            operator = self._OPERATOR_FLIPS.get(condition.operator, condition.operator)  # type: ignore[assignment]

        lookback = condition.lookback
        delta = rng.randint(-self.config.max_lookback_delta, self.config.max_lookback_delta)
        lookback = max(0, lookback + delta)

        negate = condition.negate
        if rng.random() < self.config.bool_flip_probability:
            negate = not negate

        right_value = condition.right
        if isinstance(right_value, (int, float)) and not isinstance(right_value, bool):
            factor = 1.0 + rng.uniform(-self.config.numeric_jitter_pct, self.config.numeric_jitter_pct)
            if isinstance(right_value, int):
                right_value = max(1, int(round(right_value * factor)))
            else:
                right_value = float(right_value * factor)
        elif isinstance(right_value, str) and rng.random() < self.config.indicator_swap_probability:
            right_value = self._maybe_swap_indicator_operand(
                right_value,
                params=strategy_params or {},
                rng=rng,
                major=major,
            )

        left_value = condition.left
        if isinstance(left_value, str) and rng.random() < self.config.indicator_swap_probability:
            left_value = self._maybe_swap_indicator_operand(
                left_value,
                params=strategy_params or {},
                rng=rng,
                major=major,
            )

        return RuleCondition(
            left=str(left_value),
            operator=operator,  # type: ignore[arg-type]
            right=right_value,
            lookback=lookback,
            negate=negate,
            metadata=dict(condition.metadata),
        )

    def _structural_rewire(
        self,
        conditions: list[RuleCondition],
        *,
        rng: random.Random,
        strategy_params: dict[str, Any] | None,
        major: bool,
    ) -> list[RuleCondition]:
        """Apply conservative structural rewires for major mutation mode."""

        if not conditions:
            return conditions
        out = list(conditions)
        if len(out) > 1 and rng.random() <= self.config.major_rule_rewire_probability:
            out.pop(rng.randrange(len(out)))
        if out and rng.random() <= self.config.major_rule_rewire_probability:
            base = out[rng.randrange(len(out))]
            out.append(self._mutate_condition(base, rng=rng, strategy_params=strategy_params, major=major))
        if out and rng.random() <= self.config.major_rule_rewire_probability * 0.6:
            idx = rng.randrange(len(out))
            out[idx] = self._mutate_condition(out[idx], rng=rng, strategy_params=strategy_params, major=major)
        return out or list(conditions[:1])

    def _maybe_swap_indicator_operand(
        self,
        operand: str,
        *,
        params: dict[str, Any],
        rng: random.Random,
        major: bool,
    ) -> str:
        """Swap indicator/event tokens to create stronger logic diversity."""

        text = str(operand).strip()
        candidates: set[str] = {text}

        if "{ema_fast}" in text and "ema_slow" in params:
            candidates.add(text.replace("{ema_fast}", "{ema_slow}"))
        if "{ema_slow}" in text and "ema_fast" in params:
            candidates.add(text.replace("{ema_slow}", "{ema_fast}"))

        if "rsi_{rsi_len}" in text and "atr_len" in params:
            candidates.add(text.replace("rsi_{rsi_len}", "atr_{atr_len}"))
        if "atr_{atr_len}" in text and "rsi_len" in params:
            candidates.add(text.replace("atr_{atr_len}", "rsi_{rsi_len}"))

        if "bos_bull" in text:
            candidates.add(text.replace("bos_bull", "bos_bear"))
        if "bos_bear" in text:
            candidates.add(text.replace("bos_bear", "bos_bull"))
        if "choch_bull" in text:
            candidates.add(text.replace("choch_bull", "choch_bear"))
        if "choch_bear" in text:
            candidates.add(text.replace("choch_bear", "choch_bull"))
        if "liq_sweep_low" in text:
            candidates.add(text.replace("liq_sweep_low", "liq_sweep_high"))
        if "liq_sweep_high" in text:
            candidates.add(text.replace("liq_sweep_high", "liq_sweep_low"))
        if "donchian_high" in text:
            candidates.add(text.replace("donchian_high", "donchian_low"))
        if "donchian_low" in text:
            candidates.add(text.replace("donchian_low", "donchian_high"))
        if "bb_lower_" in text:
            candidates.add(text.replace("bb_lower_", "bb_mid_"))
            if major:
                candidates.add(text.replace("bb_lower_", "bb_upper_"))
        if "bb_upper_" in text:
            candidates.add(text.replace("bb_upper_", "bb_mid_"))
            if major:
                candidates.add(text.replace("bb_upper_", "bb_lower_"))
        if "bb_mid_" in text and major:
            candidates.add(text.replace("bb_mid_", "bb_upper_"))
            candidates.add(text.replace("bb_mid_", "bb_lower_"))

        choices = [item for item in sorted(candidates) if item]
        if len(choices) <= 1:
            return text
        return choices[rng.randrange(len(choices))]


class TemplateMutator:
    """Template-level mutation hook (extensible, low-impact by default)."""

    def __init__(self, config: MutationConfig) -> None:
        self.config = config

    def mutate_backtest_settings(
        self,
        backtest_settings: dict[str, Any],
        *,
        rng: random.Random,
        strength: float = 1.0,
    ) -> dict[str, Any]:
        """Apply mild template-level mutations to backtest settings."""

        if not backtest_settings:
            return {}

        rate = max(0.0, min(1.0, self.config.template_mutation_rate * strength))
        mutated = dict(backtest_settings)
        for key in sorted(mutated.keys()):
            if rng.random() > rate:
                continue
            value = mutated[key]
            if isinstance(value, bool):
                mutated[key] = not value if rng.random() < self.config.bool_flip_probability else value
            elif isinstance(value, int) and not isinstance(value, bool):
                jitter = self.config.numeric_jitter_pct
                if rng.random() <= self.config.major_mutation_probability:
                    jitter = max(jitter, self.config.max_numeric_jitter_pct)
                factor = 1.0 + rng.uniform(-jitter, jitter)
                mutated[key] = max(1, int(round(value * factor)))
            elif isinstance(value, float):
                jitter = self.config.numeric_jitter_pct
                if rng.random() <= self.config.major_mutation_probability:
                    jitter = max(jitter, self.config.max_numeric_jitter_pct)
                factor = 1.0 + rng.uniform(-jitter, jitter)
                mutated[key] = float(value * factor)
        return mutated


class StrategyMutator:
    """Compose parameter/rule/template mutations into child strategy creation."""

    def __init__(self, config: MutationConfig) -> None:
        self.config = config
        self.param_mutator = ParameterMutator(config)
        self.rule_mutator = RuleMutator(config)
        self.template_mutator = TemplateMutator(config)

    def mutate_candidate(
        self,
        parent: CandidateStrategy,
        *,
        generation: int,
        child_index: int,
        rng: random.Random,
        strength: float = 1.0,
        source: str = "mutation",
        mode: str = "minor",
        edge_resample: bool = False,
        force_mutate_all: bool = False,
    ) -> CandidateStrategy | None:
        """Create mutated child candidate from one parent."""

        parent_config = parent.config
        mode_normalized = "major" if str(mode).lower() == "major" else "minor"
        mode_strength = self.config.major_strength if mode_normalized == "major" else self.config.minor_strength
        effective_strength = max(0.1, float(strength) * float(mode_strength))
        child_id = self._build_child_id(
            template_name=parent_config.template_name,
            generation=generation,
            child_index=child_index,
            source=source,
        )

        major_mode = mode_normalized == "major"
        params = self.param_mutator.mutate(
            parent_config.params,
            rng=rng,
            strength=effective_strength,
            major=major_mode,
            edge_resample=edge_resample or major_mode,
            mutate_all=force_mutate_all,
        )
        direction_rules = self.rule_mutator.mutate_ruleset(
            parent_config.direction_rules,
            rng=rng,
            strength=effective_strength,
            major=major_mode,
            structural_shift=major_mode,
            strategy_params=params,
        )
        entry_rules = self.rule_mutator.mutate_ruleset(
            parent_config.entry_rules,
            rng=rng,
            strength=effective_strength,
            major=major_mode,
            structural_shift=major_mode,
            strategy_params=params,
        )
        filter_rules = self.rule_mutator.mutate_ruleset(
            parent_config.filter_rules,
            rng=rng,
            strength=effective_strength,
            major=major_mode,
            structural_shift=major_mode,
            strategy_params=params,
        )
        stop_rule = self.rule_mutator.mutate_exit_rule(
            parent_config.stop_rule,
            rng=rng,
            strength=effective_strength,
            major=major_mode,
        )
        take_profit_rule = self.rule_mutator.mutate_exit_rule(
            parent_config.take_profit_rule,
            rng=rng,
            strength=effective_strength,
            major=major_mode,
        )
        if major_mode and self.config.allow_exit_mode_shift and rng.random() <= self.config.exit_mode_shift_probability:
            stop_rule, take_profit_rule = self._shift_exit_modes(
                stop_rule=stop_rule,
                take_profit_rule=take_profit_rule,
                rng=rng,
            )
        backtest_settings = self.template_mutator.mutate_backtest_settings(
            parent_config.backtest_settings,
            rng=rng,
            strength=effective_strength,
        )

        metadata = dict(parent_config.metadata)
        mutation_distance = self._parameter_distance(left=parent_config.params, right=params)
        metadata.update(
            {
                "evolution_source": source,
                "parent_id": parent.strategy_id,
                "parent_fingerprint": parent_config.fingerprint(),
                "evolved_generation": generation,
                "mutation_mode": mode_normalized,
                "mutation_strength": float(max(effective_strength * 0.5, mutation_distance)),
                "mutation_distance": float(mutation_distance),
                "edge_resample": bool(edge_resample),
                "force_mutate_all": bool(force_mutate_all),
            }
        )
        metadata.setdefault("first_seen_cycle", generation)
        metadata.setdefault("first_seen_time", utc_now().isoformat())

        child_config = StrategyConfig(
            id=child_id,
            family=parent_config.family,
            template_name=parent_config.template_name,
            components=parent_config.components,
            params=params,
            direction_rules=direction_rules,
            entry_rules=entry_rules,
            filter_rules=filter_rules,
            stop_rule=stop_rule,
            take_profit_rule=take_profit_rule,
            backtest_settings=backtest_settings,
            random_state=parent_config.random_state,
            metadata=metadata,
        )
        try:
            child_config.validate()
        except Exception:
            return None

        lineage = [*parent.lineage, parent.strategy_id]
        return CandidateStrategy(config=child_config, generation=generation, lineage=lineage)

    def _shift_exit_modes(
        self,
        *,
        stop_rule: ExitRule,
        take_profit_rule: ExitRule,
        rng: random.Random,
    ) -> tuple[ExitRule, ExitRule]:
        """Apply conservative exit-mode shift by swapping stop/take-profit roles."""

        if rng.random() < 0.5:
            return take_profit_rule, stop_rule
        return stop_rule, take_profit_rule

    def _parameter_distance(self, *, left: dict[str, Any], right: dict[str, Any]) -> float:
        """Compute normalized parameter distance in [0, +inf)."""

        keys = sorted(set(left.keys()) | set(right.keys()))
        if not keys:
            return 0.0
        deltas: list[float] = []
        for key in keys:
            lval = left.get(key)
            rval = right.get(key)
            if isinstance(lval, bool) and isinstance(rval, bool):
                deltas.append(0.0 if lval == rval else 1.0)
                continue
            if isinstance(lval, (int, float)) and isinstance(rval, (int, float)):
                denom = max(1.0, abs(float(lval)), abs(float(rval)))
                deltas.append(abs(float(lval) - float(rval)) / denom)
                continue
            deltas.append(0.0 if lval == rval else 1.0)
        return float(sum(deltas) / len(deltas))

    def _build_child_id(self, *, template_name: str, generation: int, child_index: int, source: str) -> str:
        """Build deterministic child strategy id."""

        short_source = "m" if source.startswith("mutation") else ("n" if source.startswith("novel") else "x")
        return f"{template_name}_g{generation}_{short_source}{child_index:05d}"
