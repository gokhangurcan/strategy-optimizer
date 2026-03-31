"""Strategy template registry and config instantiation helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from app.utils import generate_id
from strategies.models import StrategyConfig, StrategyTemplate
from strategies.templates import (
    breakout_expansion_template,
    hybrid_template,
    liquidity_reversal_template,
    mean_reversion_template,
    trend_continuation_template,
    trend_pullback_template,
)


@dataclass(slots=True)
class StrategyTemplateRegistry:
    """Registry holding strategy templates and instantiation helpers."""

    register_defaults: bool = True
    _templates: dict[str, StrategyTemplate] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Optionally register default template set."""

        if self.register_defaults:
            self._register_default_templates()

    def register(self, template: StrategyTemplate) -> None:
        """Register a validated strategy template."""

        template.validate()
        key = template.template_name.lower()
        if key in self._templates:
            raise ValueError(f"Strategy template '{key}' is already registered.")
        self._templates[key] = template

    def get(self, template_name: str) -> StrategyTemplate:
        """Fetch one template by name."""

        key = template_name.lower()
        if key not in self._templates:
            raise KeyError(f"Strategy template '{template_name}' is not registered.")
        return self._templates[key]

    def list_templates(self) -> list[str]:
        """List registered template names."""

        return sorted(self._templates.keys())

    def instantiate_config(
        self,
        *,
        template_name: str,
        params: dict[str, Any],
        strategy_id: str | None = None,
        random_state: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> StrategyConfig:
        """Create validated StrategyConfig from one template."""

        template = self.get(template_name)
        strategy_id = strategy_id or generate_id(prefix=template.template_name, random_state=random_state, length=12)
        return StrategyConfig.from_template(
            strategy_id=strategy_id,
            template=template,
            params=params,
            random_state=random_state,
            metadata=metadata,
        )

    def _register_default_templates(self) -> None:
        """Register built-in template set."""

        self.register(trend_continuation_template())
        self.register(trend_pullback_template())
        self.register(breakout_expansion_template())
        self.register(liquidity_reversal_template())
        self.register(mean_reversion_template())
        self.register(hybrid_template())

