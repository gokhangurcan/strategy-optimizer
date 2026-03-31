"""Evolution interface contracts."""

from __future__ import annotations

from typing import Protocol

from evaluation.models import EvaluationResult, ScoreCard
from evolution.models import EvolutionResult, SelectionResult
from strategies.models import CandidateStrategy


class Selector(Protocol):
    """Selects elite strategies from scored candidates."""

    def select(self, score_cards: dict[str, ScoreCard], top_n: int, generation: int) -> SelectionResult:
        """Return selected elites for one generation."""

    def select_from_evaluations(
        self,
        evaluations: list[EvaluationResult],
        *,
        generation: int,
        top_n: int,
        elite_n: int | None = None,
        candidates_by_id: dict[str, CandidateStrategy] | None = None,
        diversity_enabled: bool = True,
        max_per_family: int = 3,
        similarity_dedup_enabled: bool = True,
    ) -> SelectionResult:
        """Return selection result from full evaluation payloads."""


class Evolver(Protocol):
    """Generates a new population from selected strategies."""

    def evolve(
        self,
        elite_candidates: list[CandidateStrategy],
        population_size: int,
        generation: int,
        random_state: int,
    ) -> list[CandidateStrategy]:
        """Return evolved candidates for next generation."""

    def evolve_with_summary(
        self,
        *,
        elite_candidates: list[CandidateStrategy],
        population_size: int,
        generation: int,
        random_state: int,
        survivor_candidates: list[CandidateStrategy] | None = None,
    ) -> EvolutionResult:
        """Return evolved candidates with explainable population summary."""
