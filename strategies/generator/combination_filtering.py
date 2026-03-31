"""Invalid combination filtering for generated strategy parameter sets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from strategies.models import RuleCondition, RuleSet, StrategyTemplate


@dataclass(slots=True)
class FilteredCombination:
    """Container for one accepted parameter combination."""

    params: dict[str, Any]


@dataclass(slots=True)
class RejectedCombination:
    """Container for one rejected parameter combination and reason."""

    params: dict[str, Any]
    reason: str


@dataclass(slots=True)
class CombinationFilterResult:
    """Filtering output with accepted/rejected combinations."""

    accepted: list[FilteredCombination] = field(default_factory=list)
    rejected: list[RejectedCombination] = field(default_factory=list)

    @property
    def rejected_reason_counts(self) -> dict[str, int]:
        """Aggregate rejected reason counts."""

        counts: dict[str, int] = {}
        for item in self.rejected:
            counts[item.reason] = counts.get(item.reason, 0) + 1
        return counts


@dataclass(slots=True)
class StrategyCombinationFilter:
    """Validate strategy template + parameter combinations and remove invalid ones."""

    max_condition_count: int = 16

    def filter(self, template: StrategyTemplate, combinations: list[dict[str, Any]]) -> CombinationFilterResult:
        """Filter parameter combinations according to template and parameter constraints."""

        template_issue = self._template_issue(template)
        result = CombinationFilterResult()
        for params in combinations:
            reason = template_issue or self._params_issue(params)
            if reason is None:
                result.accepted.append(FilteredCombination(params=dict(params)))
            else:
                result.rejected.append(RejectedCombination(params=dict(params), reason=reason))
        return result

    def _template_issue(self, template: StrategyTemplate) -> str | None:
        """Detect template-level issues that imply no sensible candidates."""

        if self._has_direction_conflict(template.direction_rules):
            return "conflicting_long_short_logic"

        total_conditions = (
            len(template.direction_rules.conditions)
            + len(template.entry_rules.conditions)
            + len(template.filter_rules.conditions)
        )
        if total_conditions > self.max_condition_count:
            return "overconstrained_rule_set"

        if self._likely_no_trade(template.entry_rules, template.filter_rules):
            return "trade_generation_too_restrictive"

        return None

    def _params_issue(self, params: dict[str, Any]) -> str | None:
        """Detect invalid or nonsensical parameter combinations."""

        numeric = {key: value for key, value in params.items() if isinstance(value, (int, float)) and not isinstance(value, bool)}

        for fast_key, slow_key in (
            ("ema_fast", "ema_slow"),
            ("fast", "slow"),
            ("short_len", "long_len"),
            ("short_window", "long_window"),
        ):
            if fast_key in numeric and slow_key in numeric and float(numeric[fast_key]) >= float(numeric[slow_key]):
                return "nonsensical_fast_slow_pair"

        for min_key, max_key in (
            ("min", "max"),
            ("min_len", "max_len"),
            ("min_threshold", "max_threshold"),
        ):
            prefixed_min = [key for key in numeric if key.endswith(min_key)]
            for min_name in prefixed_min:
                base = min_name[: -len(min_key)]
                max_name = f"{base}{max_key}"
                if max_name in numeric and float(numeric[min_name]) > float(numeric[max_name]):
                    return "broken_min_max_range"

        for key, value in numeric.items():
            low_key = key.lower()
            if any(token in low_key for token in ("stop", "tp", "rr", "risk")) and float(value) <= 0:
                return "invalid_risk_param"
            if any(token in low_key for token in ("len", "window", "period", "lookback", "pivot")) and float(value) < 1:
                return "invalid_window_param"
            if "tolerance" in low_key and float(value) > 0.25:
                return "overly_wide_tolerance"

        return None

    def _has_direction_conflict(self, direction_rules: RuleSet) -> bool:
        """Detect hard conflicts such as same signal requiring bullish and bearish simultaneously."""

        if direction_rules.logic != "all":
            # In `any` logic, bullish and bearish alternatives can coexist by design.
            return False

        equals_by_left: dict[str, set[Any]] = {}
        for condition in direction_rules.conditions:
            if condition.operator == "eq":
                equals_by_left.setdefault(condition.left, set()).add(condition.right)

        for values in equals_by_left.values():
            has_bull = any(v in (1, 1.0, "long", "bull", "buy") for v in values)
            has_bear = any(v in (-1, -1.0, "short", "bear", "sell") for v in values)
            if has_bull and has_bear:
                return True
        return False

    def _likely_no_trade(self, entry_rules: RuleSet, filter_rules: RuleSet) -> bool:
        """Heuristic for very restrictive setups likely to produce no trades."""

        if entry_rules.logic != "all":
            return False
        if len(entry_rules.conditions) < 4:
            return False

        eq_binary_count = 0
        for condition in [*entry_rules.conditions, *filter_rules.conditions]:
            if condition.operator == "eq" and condition.right in (0, 0.0, 1, 1.0):
                eq_binary_count += 1
        return eq_binary_count >= 6
