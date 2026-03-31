"""Rule representation models for strategy templates and instances."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

RuleOperator = Literal[
    "gt",
    "gte",
    "lt",
    "lte",
    "eq",
    "neq",
    "cross_above",
    "cross_below",
    "in",
    "not_in",
]
RuleLogic = Literal["all", "any"]
ExitRuleType = Literal["fixed_pct", "atr_multiple", "swing_level", "risk_reward", "time_stop", "signal"]


@dataclass(slots=True, frozen=True)
class RuleCondition:
    """Single strategy rule condition.

    Mandatory:
        - left, operator, right
    Optional:
        - lookback, negate, metadata
    """

    left: str
    operator: RuleOperator
    right: Any
    lookback: int = 0
    negate: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        """Validate condition fields."""

        if not self.left:
            raise ValueError("RuleCondition.left is mandatory.")
        if self.lookback < 0:
            raise ValueError("RuleCondition.lookback must be >= 0.")


@dataclass(slots=True, frozen=True)
class RuleSet:
    """Grouped rule conditions with deterministic logic."""

    logic: RuleLogic = "all"
    conditions: tuple[RuleCondition, ...] = field(default_factory=tuple)
    name: str | None = None

    def validate(self, *, allow_empty: bool = False) -> None:
        """Validate rule set integrity."""

        if not allow_empty and len(self.conditions) == 0:
            raise ValueError("RuleSet.conditions cannot be empty.")
        for condition in self.conditions:
            condition.validate()


@dataclass(slots=True, frozen=True)
class ExitRule:
    """Exit rule definition used for stop-loss or take-profit.

    Mandatory:
        - rule_type
    Optional:
        - params, trigger
    """

    rule_type: ExitRuleType
    params: dict[str, Any] = field(default_factory=dict)
    trigger: RuleSet | None = None

    def validate(self) -> None:
        """Validate exit rule fields."""

        if not self.rule_type:
            raise ValueError("ExitRule.rule_type is mandatory.")
        if self.trigger is not None:
            self.trigger.validate(allow_empty=False)

