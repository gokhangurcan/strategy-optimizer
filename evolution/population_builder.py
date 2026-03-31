"""Population composition helper: elite + children + novel."""

from __future__ import annotations

from dataclasses import dataclass

from strategies.models import CandidateStrategy


@dataclass(slots=True)
class PopulationBuildResult:
    """Output of population composition stage."""

    population: list[CandidateStrategy]
    elite_used: int
    children_used: int
    novel_used: int


class PopulationBuilder:
    """Build next-generation population with deterministic priority."""

    def build(
        self,
        *,
        elites: list[CandidateStrategy],
        children: list[CandidateStrategy],
        novel: list[CandidateStrategy],
        population_size: int,
    ) -> PopulationBuildResult:
        """Compose population in fixed order: elite -> children -> novel."""

        target = max(0, int(population_size))
        if target == 0:
            return PopulationBuildResult(population=[], elite_used=0, children_used=0, novel_used=0)

        population: list[CandidateStrategy] = []
        elite_used = self._append_with_cap(population, elites, target)
        children_used = self._append_with_cap(population, children, target)
        novel_used = self._append_with_cap(population, novel, target)
        return PopulationBuildResult(
            population=population,
            elite_used=elite_used,
            children_used=children_used,
            novel_used=novel_used,
        )

    def _append_with_cap(
        self,
        target_population: list[CandidateStrategy],
        source: list[CandidateStrategy],
        max_size: int,
    ) -> int:
        """Append candidates from source while respecting max size."""

        used = 0
        for candidate in source:
            if len(target_population) >= max_size:
                break
            target_population.append(candidate)
            used += 1
        return used

