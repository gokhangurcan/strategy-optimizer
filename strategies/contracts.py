"""Strategy-generation contracts."""

from __future__ import annotations

from typing import Protocol

from strategies.models import CandidateStrategy, ParameterSpace, StrategyTemplate


class StrategyGenerator(Protocol):
    """Generates candidate strategies from template + parameter space."""

    def generate(
        self,
        template: StrategyTemplate,
        parameter_space: ParameterSpace,
        generation: int = 0,
        max_candidates: int | None = None,
        random_state: int = 0,
    ) -> list[CandidateStrategy]:
        """Return deterministic candidate list for the given seed."""

