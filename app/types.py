"""Common type aliases and small shared models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TypeAlias

PathLike: TypeAlias = str | Path

JSONPrimitive: TypeAlias = str | int | float | bool | None
JSONValue: TypeAlias = JSONPrimitive | dict[str, "JSONValue"] | list["JSONValue"]
JSONDict: TypeAlias = dict[str, JSONValue]

ParameterValue: TypeAlias = str | int | float | bool
ParameterDict: TypeAlias = dict[str, ParameterValue]
ScoreWeights: TypeAlias = dict[str, float]

StrategyId: TypeAlias = str
FeatureName: TypeAlias = str
EventName: TypeAlias = str
RegimeName: TypeAlias = str


@dataclass(slots=True, frozen=True)
class TimeRange:
    """Inclusive time range used by research/backtest workflows."""

    start: datetime
    end: datetime

    def validate(self) -> None:
        """Raise when range boundaries are invalid."""

        if self.start > self.end:
            raise ValueError("TimeRange.start must be <= TimeRange.end.")


@dataclass(slots=True, frozen=True)
class ExperimentRef:
    """Reference to one experiment and run pair."""

    experiment_id: str
    run_id: str
    created_at: datetime
    metadata: dict[str, Any] | None = None

