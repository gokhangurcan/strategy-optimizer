"""Population pruning and validation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from evolution.models import PruningConfig
from strategies.models import CandidateStrategy


@dataclass(slots=True)
class PruningReport:
    """Pruning report for one candidate list processing step."""

    input_count: int = 0
    kept_count: int = 0
    invalid_removed: int = 0
    duplicate_removed: int = 0
    overflow_removed: int = 0


class PopulationPruner:
    """Validate and deduplicate candidate populations."""

    def __init__(self, config: PruningConfig) -> None:
        self.config = config

    def prune(
        self,
        candidates: list[CandidateStrategy],
        *,
        target_size: int | None = None,
        existing_signatures: set[str] | None = None,
    ) -> tuple[list[CandidateStrategy], PruningReport]:
        """Prune candidate list using validation and deduplication rules."""

        report = PruningReport(input_count=len(candidates))
        seen = set(existing_signatures or set())
        kept: list[CandidateStrategy] = []

        for candidate in candidates:
            if self.config.validate_children and not self._is_valid_candidate(candidate):
                report.invalid_removed += 1
                continue
            signature = self._signature(candidate)
            if self.config.deduplicate and signature in seen:
                report.duplicate_removed += 1
                continue
            seen.add(signature)
            kept.append(candidate)

        if target_size is not None and target_size >= 0 and len(kept) > target_size:
            report.overflow_removed = len(kept) - target_size
            kept = kept[:target_size]

        report.kept_count = len(kept)
        return kept, report

    def signature_set(self, candidates: list[CandidateStrategy]) -> set[str]:
        """Return set of dedup signatures for candidate list."""

        return {self._signature(candidate) for candidate in candidates}

    def _is_valid_candidate(self, candidate: CandidateStrategy) -> bool:
        """Check candidate validity for evolution pipeline."""

        try:
            candidate.config.validate()
        except Exception:
            return False

        if not candidate.config.params:
            return False

        for value in candidate.config.params.values():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                if not isfinite(float(value)):
                    return False
        return True

    def _signature(self, candidate: CandidateStrategy) -> str:
        """Build dedup signature ignoring volatile fields."""

        return candidate.fingerprint()
