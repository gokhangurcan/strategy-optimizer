"""Strategy configuration models and validation helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from app.utils import fingerprint_payload
from strategies.models.rule_models import ExitRule, RuleSet

ParameterSpace = dict[str, list[Any]]


@dataclass(slots=True)
class StrategyTemplate:
    """Template-level strategy definition.

    Mandatory fields:
        - family
        - template_name
        - components
        - direction_rules
        - entry_rules
        - stop_rule
        - take_profit_rule
    Optional fields:
        - params
        - filter_rules
        - backtest_settings
        - description
        - tags
        - version
    """

    family: str
    template_name: str
    components: tuple[str, ...]
    direction_rules: RuleSet
    entry_rules: RuleSet
    stop_rule: ExitRule
    take_profit_rule: ExitRule
    params: ParameterSpace = field(default_factory=dict)
    filter_rules: RuleSet = field(default_factory=lambda: RuleSet(logic="all", conditions=tuple()))
    backtest_settings: dict[str, Any] = field(default_factory=dict)
    description: str | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)
    version: str = "v1"

    @property
    def id(self) -> str:
        """Compatibility alias for previous template identifier."""

        return self.template_name

    def validate(self) -> None:
        """Validate template fields and parameter space."""

        if not self.family:
            raise ValueError("StrategyTemplate.family is mandatory.")
        if not self.template_name:
            raise ValueError("StrategyTemplate.template_name is mandatory.")
        if len(self.components) == 0:
            raise ValueError("StrategyTemplate.components cannot be empty.")

        self.direction_rules.validate(allow_empty=False)
        self.entry_rules.validate(allow_empty=False)
        self.filter_rules.validate(allow_empty=True)
        self.stop_rule.validate()
        self.take_profit_rule.validate()

        for name, values in self.params.items():
            if not name:
                raise ValueError("Parameter name cannot be empty.")
            if not isinstance(values, list) or len(values) == 0:
                raise ValueError(f"Parameter space for '{name}' must be a non-empty list.")

    def fingerprint(self) -> str:
        """Create deterministic fingerprint for this template."""

        payload = asdict(self)
        return fingerprint_payload(payload)


@dataclass(slots=True)
class StrategyConfig:
    """Concrete strategy instance config derived from a template."""

    id: str
    family: str
    template_name: str
    components: tuple[str, ...]
    params: dict[str, Any]
    direction_rules: RuleSet
    entry_rules: RuleSet
    filter_rules: RuleSet
    stop_rule: ExitRule
    take_profit_rule: ExitRule
    backtest_settings: dict[str, Any] = field(default_factory=dict)
    random_state: int | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def template_id(self) -> str:
        """Compatibility alias for previous config field."""

        return self.template_name

    def validate(self) -> None:
        """Validate full strategy configuration."""

        if not self.id:
            raise ValueError("StrategyConfig.id is mandatory.")
        if not self.family:
            raise ValueError("StrategyConfig.family is mandatory.")
        if not self.template_name:
            raise ValueError("StrategyConfig.template_name is mandatory.")
        if len(self.components) == 0:
            raise ValueError("StrategyConfig.components cannot be empty.")
        if not isinstance(self.params, dict):
            raise ValueError("StrategyConfig.params must be a dictionary.")

        self.direction_rules.validate(allow_empty=False)
        self.entry_rules.validate(allow_empty=False)
        self.filter_rules.validate(allow_empty=True)
        self.stop_rule.validate()
        self.take_profit_rule.validate()

    def fingerprint(self) -> str:
        """Create deterministic fingerprint for this concrete config."""

        from strategies.signatures import exact_strategy_signature

        return exact_strategy_signature(self)

    @classmethod
    def from_template(
        cls,
        *,
        strategy_id: str,
        template: StrategyTemplate,
        params: dict[str, Any],
        random_state: int | None = None,
        metadata: dict[str, Any] | None = None,
        direction_rules: RuleSet | None = None,
        entry_rules: RuleSet | None = None,
        filter_rules: RuleSet | None = None,
        stop_rule: ExitRule | None = None,
        take_profit_rule: ExitRule | None = None,
        backtest_settings: dict[str, Any] | None = None,
    ) -> "StrategyConfig":
        """Build concrete config from template and bound params."""

        template.validate()
        unknown = sorted(set(params.keys()) - set(template.params.keys()))
        if unknown:
            raise ValueError(f"Unknown params for template '{template.template_name}': {unknown}")
        for key, value in params.items():
            allowed = template.params.get(key, [])
            if allowed and value not in allowed:
                raise ValueError(f"Invalid value for param '{key}': {value!r}. Allowed: {allowed}")

        config = cls(
            id=strategy_id,
            family=template.family,
            template_name=template.template_name,
            components=template.components,
            params=dict(params),
            direction_rules=template.direction_rules if direction_rules is None else direction_rules,
            entry_rules=template.entry_rules if entry_rules is None else entry_rules,
            filter_rules=template.filter_rules if filter_rules is None else filter_rules,
            stop_rule=template.stop_rule if stop_rule is None else stop_rule,
            take_profit_rule=template.take_profit_rule if take_profit_rule is None else take_profit_rule,
            backtest_settings=dict(template.backtest_settings if backtest_settings is None else backtest_settings),
            random_state=random_state,
            metadata=dict(metadata or {}),
        )
        config.validate()
        return config
