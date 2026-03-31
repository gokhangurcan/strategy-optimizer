"""Survivor filtering and diversity rules."""

from __future__ import annotations

from dataclasses import dataclass

from evolution.models import SelectionCandidate, SelectionConfig


@dataclass(slots=True)
class SurvivorRuleEngine:
    """Apply hard filters, similarity dedup, and diversity constraints."""

    config: SelectionConfig

    def apply_hard_filters(
        self,
        candidates: list[SelectionCandidate],
    ) -> tuple[list[SelectionCandidate], dict[str, int]]:
        """Apply hard-pass and minimum-score rules."""

        accepted: list[SelectionCandidate] = []
        rejected_reason_counts: dict[str, int] = {}

        for candidate in candidates:
            reason = self._hard_filter_reason(candidate)
            if reason is None:
                accepted.append(candidate)
                continue
            rejected_reason_counts[reason] = rejected_reason_counts.get(reason, 0) + 1
        return accepted, rejected_reason_counts

    def apply_similarity_dedup(
        self,
        candidates: list[SelectionCandidate],
    ) -> tuple[list[SelectionCandidate], int]:
        """Keep one representative per similarity group."""

        if not self.config.similarity_dedup_enabled:
            return list(candidates), 0

        best_by_group: dict[str, SelectionCandidate] = {}
        for candidate in candidates:
            group = self._resolve_similarity_group(candidate)
            previous = best_by_group.get(group)
            if previous is None or self._is_higher_priority(candidate, previous):
                best_by_group[group] = candidate

        deduped = list(best_by_group.values())
        removed = max(0, len(candidates) - len(deduped))
        return deduped, removed

    def apply_family_diversity(
        self,
        ranked_candidates: list[SelectionCandidate],
    ) -> tuple[list[SelectionCandidate], int]:
        """Enforce per-family and per-template caps when diversity is enabled."""

        if not self.config.diversity_enabled:
            return list(ranked_candidates), 0

        max_per_family = max(1, self.config.max_per_family)
        max_per_template = max(1, self.config.max_per_template)
        selected: list[SelectionCandidate] = []
        family_counts: dict[str, int] = {}
        template_counts: dict[str, int] = {}
        removed = 0

        for candidate in ranked_candidates:
            family = candidate.family or "unknown"
            template = candidate.template_name or "unknown_template"
            count = family_counts.get(family, 0)
            if count >= max_per_family:
                removed += 1
                continue
            template_count = template_counts.get(template, 0)
            if template_count >= max_per_template:
                removed += 1
                continue
            family_counts[family] = count + 1
            template_counts[template] = template_count + 1
            selected.append(candidate)
        return selected, removed

    def family_distribution(self, candidates: list[SelectionCandidate]) -> dict[str, int]:
        """Return family distribution of given candidates."""

        counts: dict[str, int] = {}
        for candidate in candidates:
            family = candidate.family or "unknown"
            counts[family] = counts.get(family, 0) + 1
        return counts

    def _hard_filter_reason(self, candidate: SelectionCandidate) -> str | None:
        """Return rejection reason when candidate fails hard filters."""

        if self.config.require_quality_pass and not candidate.passed_quality_filters:
            return "failed_quality_filters"
        if candidate.final_score < self.config.min_final_score:
            return "below_min_final_score"
        return None

    def _resolve_similarity_group(self, candidate: SelectionCandidate) -> str:
        """Resolve similarity group key based on configured mode."""

        mode = self.config.similarity_mode
        if mode == "none":
            return candidate.strategy_id
        if mode == "family_template":
            template = candidate.template_name or "template_unknown"
            return f"{candidate.family}:{template}"
        return candidate.similarity_group

    def _is_higher_priority(self, left: SelectionCandidate, right: SelectionCandidate) -> bool:
        """Tie-break candidate priority with deterministic ordering."""

        key_left = (left.final_score, left.post_filter_score, left.pre_filter_score, left.strategy_id)
        key_right = (right.final_score, right.post_filter_score, right.pre_filter_score, right.strategy_id)
        return key_left > key_right
