"""Strategy-level result models for evaluation and storage handoff."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass(slots=True)
class StrategyResult:
    """Normalized strategy result payload."""

    strategy_id: str
    generation: int
    fold_id: str
    metrics: dict[str, float]
    score: float
    regime_performance: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def validate(self) -> None:
        """Validate required result fields."""

        if not self.strategy_id:
            raise ValueError("StrategyResult.strategy_id is mandatory.")
        if not self.fold_id:
            raise ValueError("StrategyResult.fold_id is mandatory.")

