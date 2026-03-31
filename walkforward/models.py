"""Walk-forward result models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass(slots=True)
class WalkForwardFoldResult:
    """Result bundle for one walk-forward fold."""

    fold_id: str
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    winner_ids: list[str] = field(default_factory=list)
    diagnostics: dict[str, float] = field(default_factory=dict)

