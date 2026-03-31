"""Deduplication helpers for generated strategy configs."""

from __future__ import annotations

from dataclasses import dataclass, field

from strategies.models import StrategyConfig
from strategies.signatures import exact_strategy_signature, semantic_strategy_signature


@dataclass(slots=True)
class DeduplicationResult:
    """Result of deduplicating strategy configs."""

    unique: list[StrategyConfig] = field(default_factory=list)
    duplicates: list[StrategyConfig] = field(default_factory=list)

    @property
    def duplicates_removed(self) -> int:
        """Return number of removed duplicate configs."""

        return len(self.duplicates)


@dataclass(slots=True)
class StrategyDeduplicator:
    """Deduplicate strategy configs by configuration fingerprint."""

    def deduplicate(self, configs: list[StrategyConfig]) -> DeduplicationResult:
        """Remove duplicate strategies sharing same core configuration signature."""

        seen: set[str] = set()
        result = DeduplicationResult()
        for config in configs:
            signature = self._signature(config)
            if signature in seen:
                result.duplicates.append(config)
            else:
                seen.add(signature)
                result.unique.append(config)
        return result

    def _signature(self, config: StrategyConfig) -> str:
        """Build deterministic signature ignoring volatile fields."""

        return exact_strategy_signature(config)

    def semantic_signatures(self, configs: list[StrategyConfig]) -> dict[str, str]:
        """Return semantic signatures keyed by strategy id."""

        return {
            config.id: semantic_strategy_signature(config)
            for config in configs
        }
