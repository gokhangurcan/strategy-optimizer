"""Concrete strategy instance models used in generation and execution."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from strategies.models.strategy_config import StrategyConfig
from strategies.signatures import (
    exact_strategy_signature,
    rule_structure_signature,
    semantic_strategy_signature,
)


@dataclass(slots=True)
class StrategyInstance:
    """Runtime strategy instance with lineage and generation metadata."""

    config: StrategyConfig
    generation: int = 0
    lineage: list[str] = field(default_factory=list)
    source_type: str = "seed"
    parent_id: str | None = None
    exact_fingerprint: str = ""
    semantic_signature: str = ""
    rule_structure_signature: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        """Derive stable identity fields and propagate metadata defaults."""

        metadata = self.config.metadata
        if self.source_type == "seed":
            source = metadata.get("source_type", metadata.get("evolution_source"))
            if isinstance(source, str) and source.strip():
                self.source_type = source.strip()
        if self.parent_id is None:
            raw_parent = metadata.get("parent_id")
            if isinstance(raw_parent, str) and raw_parent.strip():
                self.parent_id = raw_parent.strip()
        if not self.exact_fingerprint:
            self.exact_fingerprint = exact_strategy_signature(self.config)
        if not self.semantic_signature:
            self.semantic_signature = semantic_strategy_signature(self.config)
        if not self.rule_structure_signature:
            self.rule_structure_signature = rule_structure_signature(self.config)

        metadata.setdefault("source_type", self.source_type)
        metadata.setdefault("evolution_source", self.source_type)
        if self.parent_id is not None and self.parent_id.strip():
            metadata.setdefault("parent_id", self.parent_id.strip())
        metadata.setdefault("fingerprint", self.exact_fingerprint)
        metadata.setdefault("semantic_signature", self.semantic_signature)
        metadata.setdefault("rule_structure_signature", self.rule_structure_signature)

    @property
    def strategy_id(self) -> str:
        """Return concrete strategy identifier."""

        return self.config.id

    def fingerprint(self) -> str:
        """Return deterministic fingerprint derived from config."""

        return self.exact_fingerprint

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate instance for diagnostics/persistence handoff."""

        return {
            "strategy_id": self.strategy_id,
            "generation": self.generation,
            "lineage": list(self.lineage),
            "source_type": self.source_type,
            "parent_id": self.parent_id,
            "exact_fingerprint": self.exact_fingerprint,
            "semantic_signature": self.semantic_signature,
            "rule_structure_signature": self.rule_structure_signature,
            "family": self.config.family,
            "template_name": self.config.template_name,
            "params": dict(self.config.params),
            "created_at": self.created_at.isoformat(),
        }


@dataclass(slots=True)
class CandidateStrategy(StrategyInstance):
    """Compatibility alias for generated candidate strategies."""
