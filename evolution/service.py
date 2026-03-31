"""Selection/evolution service stubs."""

from __future__ import annotations

from dataclasses import dataclass, field

from evaluation.models import EvaluationResult, ScoreCard
from evolution.evolver import EvolutionEngine
from evolution.models import EvolutionResult, SelectionConfig, SelectionResult
from evolution.selector import StrategySelector
from strategies.models import CandidateStrategy


@dataclass(slots=True)
class EvolutionService:
    """Handles strategy selection and population evolution."""

    selector: StrategySelector = field(default_factory=StrategySelector)
    evolver: EvolutionEngine = field(default_factory=EvolutionEngine)

    def select(self, score_cards: dict[str, ScoreCard], top_n: int, generation: int) -> SelectionResult:
        """Backward-compatible selection from score cards only."""

        ranked = sorted(score_cards.items(), key=lambda item: (item[1].final_score, item[0]), reverse=True)
        survivors = [strategy_id for strategy_id, card in ranked if card.passed_quality_filters][: max(0, top_n)]
        return SelectionResult(
            generation=generation,
            elite_ids=list(survivors),
            survivor_ids=list(survivors),
            selected_population_meta={
                "input_count": float(len(score_cards)),
                "survivor_count": float(len(survivors)),
                "elite_count": float(len(survivors)),
            },
        )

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
        max_per_template: int = 2,
        similarity_dedup_enabled: bool = True,
    ) -> SelectionResult:
        """Selection API integrated with evaluation results."""

        config = SelectionConfig(
            top_n=max(0, top_n),
            elite_n=max(0, elite_n if elite_n is not None else min(5, max(0, top_n))),
            diversity_enabled=diversity_enabled,
            max_per_family=max_per_family,
            max_per_template=max_per_template,
            similarity_dedup_enabled=similarity_dedup_enabled,
            min_final_score=self.selector.config.min_final_score,
            require_quality_pass=self.selector.config.require_quality_pass,
            similarity_mode=self.selector.config.similarity_mode,
        )
        selector = StrategySelector(config=config, pool_builder=self.selector.pool_builder)
        return selector.select(
            evaluations=evaluations,
            generation=generation,
            candidates_by_id=candidates_by_id,
        )

    def evolve(
        self,
        elite_candidates: list[CandidateStrategy],
        population_size: int,
        generation: int,
        random_state: int,
    ) -> list[CandidateStrategy]:
        """Backward-compatible evolve API returning only candidate list."""

        result = self.evolve_with_summary(
            elite_candidates=elite_candidates,
            population_size=population_size,
            generation=generation,
            random_state=random_state,
            survivor_candidates=None,
        )
        return result.population

    def evolve_with_summary(
        self,
        *,
        elite_candidates: list[CandidateStrategy],
        population_size: int,
        generation: int,
        random_state: int,
        survivor_candidates: list[CandidateStrategy] | None = None,
    ) -> EvolutionResult:
        """Evolve next generation and return full evolution report."""

        return self.evolver.evolve(
            elite_candidates=elite_candidates,
            population_size=population_size,
            generation=generation,
            random_state=random_state,
            survivor_candidates=survivor_candidates,
        )
