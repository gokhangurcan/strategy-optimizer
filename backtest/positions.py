"""Position state management primitives."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from backtest.models import Position, PositionSide


@dataclass(slots=True, frozen=True)
class PendingEntry:
    """Entry signal scheduled for deterministic later execution."""

    side: PositionSide
    signal_bar_index: int
    execute_bar_index: int
    signal_timestamp: datetime
    reason: str = "signal"


@dataclass(slots=True)
class PositionBook:
    """In-memory collection of open positions with deterministic ordering."""

    max_positions: int = 1
    _positions: list[Position] = field(default_factory=list)

    @property
    def positions(self) -> list[Position]:
        """Return open positions ordered by entry time."""

        return list(self._positions)

    def can_open(self, *, side: PositionSide, allow_hedged: bool = True) -> bool:
        """Return whether a new position can be opened."""

        if len(self._positions) >= self.max_positions:
            return False
        if allow_hedged:
            return True
        opposite = "short" if side == "long" else "long"
        return not any(position.side == opposite for position in self._positions)

    def open(self, position: Position) -> None:
        """Register newly opened position."""

        if len(self._positions) >= self.max_positions:
            raise ValueError("Cannot open new position: max_positions reached.")
        self._positions.append(position)
        self._positions.sort(key=lambda item: item.entry_bar_index)

    def close(self, position_id: str) -> Position:
        """Remove and return open position by id."""

        for idx, position in enumerate(self._positions):
            if position.position_id == position_id:
                return self._positions.pop(idx)
        raise KeyError(f"Open position not found: {position_id}")

    def has_open_positions(self) -> bool:
        """Return whether any position is currently open."""

        return len(self._positions) > 0

    def clear(self) -> None:
        """Close all positions from memory (used at final liquidation)."""

        self._positions.clear()

