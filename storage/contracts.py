"""Storage interface contracts."""

from __future__ import annotations

from typing import Protocol

from evaluation.models import EvaluationResult
from storage.models import EvaluationRecord, GenerationRecord, StrategyRecord
from storage.models import StrategyResultRecord


class ResultStore(Protocol):
    """Persists strategy optimization outputs."""

    def save_record(self, record: StrategyResultRecord) -> None:
        """Persist one strategy result record."""

    def load_records(self, strategy_id: str | None = None) -> list[StrategyResultRecord]:
        """Load stored records, optionally filtered by strategy id."""


class StrategyRegistry(Protocol):
    """Persists and resolves strategy definitions by id/hash."""

    def get_by_strategy_id(self, strategy_id: str) -> StrategyRecord | None:
        """Load one strategy by id."""

    def get_by_hash(self, strategy_hash: str) -> StrategyRecord | None:
        """Load one strategy by deterministic hash."""


class EvaluationRegistry(Protocol):
    """Persists evaluation outputs and generation history."""

    def save_evaluation_result(self, result: EvaluationResult) -> EvaluationRecord:
        """Persist one full evaluation result."""

    def save_generation_record(self, record: GenerationRecord) -> GenerationRecord:
        """Persist one generation-history record."""
