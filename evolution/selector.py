"""Explainable strategy selector with diversity and dedup infrastructure."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from evaluation.models import EvaluationResult
from evolution.elite_pool import PoolBuilder
from evolution.models import (
    ElitePool,
    SelectionCandidate,
    SelectionConfig,
    SelectionReport,
    SelectionResult,
    SurvivorPool,
)
from evolution.survivor_rules import SurvivorRuleEngine
from strategies.models import CandidateStrategy


@dataclass(slots=True)
class StrategySelector:
    """Select survivors and elites from evaluation results."""

    config: SelectionConfig = field(default_factory=SelectionConfig)
    pool_builder: PoolBuilder = field(default_factory=PoolBuilder)

    def select(
        self,
        evaluations: list[EvaluationResult],
        *,
        generation: int,
        candidates_by_id: dict[str, CandidateStrategy] | None = None,
    ) -> SelectionResult:
        """Run full selection pipeline and return selection result/report."""

        normalized = self._normalize_candidates(evaluations, candidates_by_id=candidates_by_id)
        rule_engine = SurvivorRuleEngine(config=self.config)

        hard_passed, rejected_reason_counts = rule_engine.apply_hard_filters(normalized)
        deduped, dedup_removed = rule_engine.apply_similarity_dedup(hard_passed)
        ranked = self._rank_candidates(deduped)
        diversified, diversity_removed = rule_engine.apply_family_diversity(ranked)
        ranked_diversified = self._rank_candidates(diversified)

        survivor_pool = self.pool_builder.build_survivor_pool(ranked_diversified, top_n=self.config.top_n)
        elite_pool = self.pool_builder.build_elite_pool(survivor_pool, elite_n=min(self.config.elite_n, self.config.top_n))

        report = SelectionReport(
            input_count=len(normalized),
            passed_hard_filters=len(hard_passed),
            removed_by_hard_filters=len(normalized) - len(hard_passed),
            removed_by_similarity=dedup_removed,
            removed_by_diversity=diversity_removed,
            survivor_count=len(survivor_pool.candidates),
            elite_count=len(elite_pool.candidates),
            rejected_reason_counts=rejected_reason_counts,
            family_distribution_input=rule_engine.family_distribution(normalized),
            family_distribution_survivor=rule_engine.family_distribution(survivor_pool.candidates),
            config_snapshot=asdict(self.config),
        )
        return SelectionResult(
            generation=generation,
            elite_ids=elite_pool.ids,
            survivor_ids=survivor_pool.ids,
            elite_pool=elite_pool,
            survivor_pool=survivor_pool,
            report=report,
            selected_population_meta={
                "input_count": float(report.input_count),
                "survivor_count": float(report.survivor_count),
                "elite_count": float(report.elite_count),
                "removed_by_hard_filters": float(report.removed_by_hard_filters),
                "removed_by_similarity": float(report.removed_by_similarity),
                "removed_by_diversity": float(report.removed_by_diversity),
            },
        )

    def _normalize_candidates(
        self,
        evaluations: list[EvaluationResult],
        *,
        candidates_by_id: dict[str, CandidateStrategy] | None,
    ) -> list[SelectionCandidate]:
        """Convert evaluation results into normalized selection candidates."""

        normalized: list[SelectionCandidate] = []
        candidates_by_id = candidates_by_id or {}

        for evaluation in evaluations:
            strategy_id = evaluation.strategy_id
            candidate = candidates_by_id.get(strategy_id)
            family, template_name, strategy_hash, generation = self._extract_strategy_meta(
                evaluation=evaluation,
                candidate=candidate,
            )
            normalized.append(
                SelectionCandidate(
                    strategy_id=strategy_id,
                    final_score=float(evaluation.score_card.final_score),
                    pre_filter_score=float(evaluation.score_card.pre_filter_score),
                    post_filter_score=float(evaluation.score_card.post_filter_score),
                    passed_quality_filters=bool(evaluation.quality_filter.passed),
                    family=family,
                    template_name=template_name,
                    strategy_hash=strategy_hash,
                    generation=generation,
                    metrics=dict(evaluation.metrics.as_dict()),
                    component_scores=dict(evaluation.score_card.component_scores),
                    reasons=list(evaluation.quality_filter.reasons),
                    diagnostics=dict(evaluation.diagnostics),
                )
            )
        return normalized

    def _extract_strategy_meta(
        self,
        *,
        evaluation: EvaluationResult,
        candidate: CandidateStrategy | None,
    ) -> tuple[str, str | None, str | None, int | None]:
        """Resolve family/template/hash metadata from candidate or evaluation diagnostics."""

        if candidate is not None:
            config = candidate.config
            hash_override = evaluation.diagnostics.get("strategy_hash")
            resolved_hash = str(hash_override) if hash_override is not None else config.fingerprint()
            return (
                config.family,
                config.template_name,
                resolved_hash,
                candidate.generation,
            )

        diagnostics = evaluation.diagnostics
        family = str(
            diagnostics.get("family")
            or diagnostics.get("template_family")
            or diagnostics.get("strategy_family")
            or "unknown"
        )
        template_name_raw = diagnostics.get("template_name") or diagnostics.get("template_id")
        template_name = str(template_name_raw) if template_name_raw is not None else None
        hash_raw = diagnostics.get("strategy_hash") or diagnostics.get("fingerprint")
        strategy_hash = str(hash_raw) if hash_raw is not None else None
        generation_raw = diagnostics.get("generation")
        generation = int(generation_raw) if isinstance(generation_raw, int) else None
        return family, template_name, strategy_hash, generation

    def _rank_candidates(self, candidates: list[SelectionCandidate]) -> list[SelectionCandidate]:
        """Return deterministic descending ranking."""

        return sorted(
            candidates,
            key=lambda item: (
                item.final_score,
                item.post_filter_score,
                item.pre_filter_score,
                item.strategy_id,
            ),
            reverse=True,
        )
