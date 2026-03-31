"""Pre-filtering for generated strategy configs before expensive backtesting."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.utils import render_param_template
from strategies.models import RuleCondition, RuleSet, StrategyConfig


@dataclass(slots=True)
class RejectedConfig:
    """One rejected config with deterministic reasons."""

    config: StrategyConfig
    reasons: list[str] = field(default_factory=list)


@dataclass(slots=True)
class PreFilterResult:
    """Output of strategy pre-filtering."""

    accepted: list[StrategyConfig] = field(default_factory=list)
    rejected: list[RejectedConfig] = field(default_factory=list)

    @property
    def rejected_reason_counts(self) -> dict[str, int]:
        """Return aggregated reason counts."""

        counts: dict[str, int] = {}
        for item in self.rejected:
            for reason in item.reasons:
                counts[reason] = counts.get(reason, 0) + 1
        return counts


@dataclass(slots=True)
class StrategyConfigPreFilter:
    """Conservative strategy pre-filter for invalid/no-op/conflicting configs."""

    max_total_conditions: int = 24

    def filter(self, configs: list[StrategyConfig]) -> PreFilterResult:
        """Filter generated configs before backtest stage."""

        result = PreFilterResult()
        for config in configs:
            reasons = self._rejection_reasons(config)
            if reasons:
                result.rejected.append(RejectedConfig(config=config, reasons=reasons))
            else:
                result.accepted.append(config)
        return result

    def _rejection_reasons(self, config: StrategyConfig) -> list[str]:
        """Return deterministic rejection reasons for one config."""

        reasons: list[str] = []
        total_conditions = (
            len(config.direction_rules.conditions)
            + len(config.entry_rules.conditions)
            + len(config.filter_rules.conditions)
        )
        if total_conditions <= 0:
            reasons.append("empty_rule_structure")
        if total_conditions > self.max_total_conditions:
            reasons.append("overconstrained_rule_set")

        rulesets = (
            ("direction", config.direction_rules),
            ("entry", config.entry_rules),
            ("filter", config.filter_rules),
        )
        for name, ruleset in rulesets:
            reasons.extend(self._ruleset_reasons(name=name, ruleset=ruleset, params=config.params))

        reasons.extend(self._exit_rule_reasons(config))
        return _dedupe_keep_order(reasons)

    def _ruleset_reasons(self, *, name: str, ruleset: RuleSet, params: dict[str, Any]) -> list[str]:
        """Validate one ruleset after placeholder rendering."""

        reasons: list[str] = []
        if name in {"direction", "entry"} and len(ruleset.conditions) == 0:
            reasons.append(f"{name}_rules_empty")
            return reasons

        if self._has_eq_conflict(ruleset, params=params):
            reasons.append(f"{name}_conflicting_eq")
        if self._has_numeric_bound_conflict(ruleset, params=params):
            reasons.append(f"{name}_conflicting_threshold")

        for condition in ruleset.conditions:
            reasons.extend(self._condition_reasons(condition=condition, params=params))
        return reasons

    def _condition_reasons(self, *, condition: RuleCondition, params: dict[str, Any]) -> list[str]:
        """Validate one condition for unresolved/no-op/conflicting patterns."""

        reasons: list[str] = []
        left = _render_operand(condition.left, params)
        right = _render_operand(condition.right, params)
        if _has_unresolved_placeholder(left) or _has_unresolved_placeholder(right):
            reasons.append("unresolved_template_token")

        if _is_numeric_literal(left):
            reasons.append("left_operand_not_feature")

        if condition.operator in {"cross_above", "cross_below"} and _is_numeric_literal(right):
            reasons.append("cross_operator_requires_feature")

        if left and right and left == right and condition.operator in {"eq", "gt", "lt", "gte", "lte"}:
            reasons.append("self_comparison_rule")

        return reasons

    def _exit_rule_reasons(self, config: StrategyConfig) -> list[str]:
        """Validate stop/take-profit params for obvious invalid setups."""

        reasons: list[str] = []
        for rule in (config.stop_rule, config.take_profit_rule):
            for _, value in rule.params.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    if float(value) <= 0.0:
                        reasons.append("invalid_risk_param")
        return reasons

    def _has_eq_conflict(self, ruleset: RuleSet, *, params: dict[str, Any]) -> bool:
        """Detect hard equalities that cannot be true together under `all` logic."""

        if ruleset.logic != "all":
            return False
        equals_by_left: dict[str, set[str]] = {}
        for condition in ruleset.conditions:
            if condition.operator != "eq":
                continue
            left = _render_operand(condition.left, params)
            right = _render_operand(condition.right, params)
            if not left:
                continue
            equals_by_left.setdefault(left, set()).add(right)
        for values in equals_by_left.values():
            if len(values) <= 1:
                continue
            normalized = {item.lower() for item in values}
            bullish = {"1", "1.0", "long", "bull", "buy"}
            bearish = {"-1", "-1.0", "short", "bear", "sell"}
            if normalized & bullish and normalized & bearish:
                return True
            if len(normalized) > 1:
                return True
        return False

    def _has_numeric_bound_conflict(self, ruleset: RuleSet, *, params: dict[str, Any]) -> bool:
        """Detect contradictory numeric bounds under `all` logic."""

        if ruleset.logic != "all":
            return False

        bounds: dict[str, dict[str, float]] = {}
        for condition in ruleset.conditions:
            right = _render_operand(condition.right, params)
            if not _is_numeric_literal(right):
                continue
            left = _render_operand(condition.left, params)
            if not left:
                continue
            value = float(right)
            slot = bounds.setdefault(left, {})
            if condition.operator in {"gt", "gte"}:
                slot["lower"] = max(slot.get("lower", value), value)
            elif condition.operator in {"lt", "lte"}:
                slot["upper"] = min(slot.get("upper", value), value)

        for item in bounds.values():
            lower = item.get("lower")
            upper = item.get("upper")
            if lower is not None and upper is not None and lower >= upper:
                return True
        return False


def _render_operand(value: Any, params: dict[str, Any]) -> str:
    """Render one operand to deterministic string."""

    if isinstance(value, str):
        return render_param_template(value.strip(), params)
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, float)):
        return f"{float(value):g}"
    return str(value)


def _has_unresolved_placeholder(value: str) -> bool:
    """Return true when unresolved template token exists."""

    return "{" in value and "}" in value


def _is_numeric_literal(value: str) -> bool:
    """Return true when operand string is a number."""

    try:
        float(value)
        return True
    except (TypeError, ValueError):
        return False


def _dedupe_keep_order(values: list[str]) -> list[str]:
    """Deduplicate reason list while preserving order."""

    out: list[str] = []
    seen: set[str] = set()
    for item in values:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out

