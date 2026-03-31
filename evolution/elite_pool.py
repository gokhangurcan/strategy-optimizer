"""Survivor and elite pool builders."""

from __future__ import annotations

from dataclasses import dataclass

from evolution.models import ElitePool, SelectionCandidate, SurvivorPool


@dataclass(slots=True)
class PoolBuilder:
    """Build survivor and elite pools from ranked candidates."""

    def build_survivor_pool(self, ranked_candidates: list[SelectionCandidate], *, top_n: int) -> SurvivorPool:
        """Build survivor pool with top-N candidates."""

        limit = max(0, int(top_n))
        return SurvivorPool(candidates=list(ranked_candidates[:limit]))

    def build_elite_pool(self, survivor_pool: SurvivorPool, *, elite_n: int) -> ElitePool:
        """Build elite pool as top subset of survivors."""

        limit = max(0, int(elite_n))
        return ElitePool(candidates=list(survivor_pool.candidates[:limit]))

