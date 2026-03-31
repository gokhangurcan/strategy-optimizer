"""Evolution engine orchestrating mutation/crossover/novelty pipeline."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from evolution.crossover import StrategyCrossover
from evolution.models import EvolutionConfig, EvolutionResult, PopulationSummary
from evolution.mutations import StrategyMutator
from evolution.novelty import NoveltyInjector
from evolution.population_builder import PopulationBuilder
from evolution.pruning import PopulationPruner
from strategies.models import CandidateStrategy, StrategyConfig


@dataclass(slots=True)
class EvolutionEngine:
    """Create generation N+1 population from selected strategies."""

    config: EvolutionConfig = field(default_factory=EvolutionConfig)
    strategy_mutator: StrategyMutator = field(init=False)
    crossover_engine: StrategyCrossover = field(init=False)
    novelty_injector: NoveltyInjector = field(init=False)
    pruner: PopulationPruner = field(init=False)
    population_builder: PopulationBuilder = field(default_factory=PopulationBuilder)

    def __post_init__(self) -> None:
        """Initialize operator modules from config."""

        self.strategy_mutator = StrategyMutator(self.config.mutation)
        self.crossover_engine = StrategyCrossover(self.config.crossover)
        self.novelty_injector = NoveltyInjector(self.config.novelty, self.config.mutation)
        self.pruner = PopulationPruner(self.config.pruning)

    def evolve(
        self,
        *,
        elite_candidates: list[CandidateStrategy],
        population_size: int,
        generation: int,
        random_state: int,
        survivor_candidates: list[CandidateStrategy] | None = None,
    ) -> EvolutionResult:
        """Build next generation population using elite + children + novel."""

        requested_size = max(0, int(population_size))
        parents = self._build_parent_pool(elite_candidates, survivor_candidates)
        summary = PopulationSummary(
            generation=generation,
            requested_population_size=requested_size,
            input_elite_count=len(elite_candidates),
            input_parent_count=len(parents),
        )

        if requested_size == 0:
            summary.notes.append("requested_population_size_is_zero")
            return EvolutionResult(generation=generation, population=[], summary=summary)
        if not elite_candidates:
            summary.notes.append("no_elite_candidates_provided")
            return EvolutionResult(generation=generation, population=[], summary=summary)
        if not parents:
            summary.notes.append("no_parent_candidates_available")
            return EvolutionResult(generation=generation, population=[], summary=summary)

        rng = random.Random(random_state)
        elite_target = self._elite_target(len(elite_candidates), requested_size)
        children_target, novel_target = self._children_novel_targets(requested_size=requested_size, elite_target=elite_target)

        carried_elites = self._carry_elites(elite_candidates[:elite_target], generation=generation)
        summary.elite_kept = len(carried_elites)

        children_raw, crossover_count, mutation_count, next_child_index = self._generate_children(
            parents=parents,
            target_count=children_target,
            generation=generation,
            rng=rng,
            start_child_index=0,
        )
        summary.children_generated = len(children_raw)
        summary.crossover_children = crossover_count
        summary.mutation_children = mutation_count

        elite_signatures = self.pruner.signature_set(carried_elites)
        children, children_report = self.pruner.prune(
            children_raw,
            target_size=children_target,
            existing_signatures=elite_signatures,
        )
        summary.children_after_pruning = len(children)
        summary.pruned_invalid += children_report.invalid_removed
        summary.pruned_duplicates += children_report.duplicate_removed
        summary.pruned_overflow += children_report.overflow_removed

        novel_raw = self.novelty_injector.inject(
            parents=parents,
            target_count=novel_target,
            generation=generation,
            start_child_index=next_child_index,
            rng=rng,
        )
        summary.novel_generated = len(novel_raw)
        combined_signatures = elite_signatures | self.pruner.signature_set(children)
        novel, novel_report = self.pruner.prune(
            novel_raw,
            target_size=novel_target,
            existing_signatures=combined_signatures,
        )
        summary.novel_after_pruning = len(novel)
        summary.pruned_invalid += novel_report.invalid_removed
        summary.pruned_duplicates += novel_report.duplicate_removed
        summary.pruned_overflow += novel_report.overflow_removed

        build = self.population_builder.build(
            elites=carried_elites,
            children=children,
            novel=novel,
            population_size=requested_size,
        )
        final_population, final_report = self.pruner.prune(build.population, target_size=requested_size)
        summary.pruned_invalid += final_report.invalid_removed
        summary.pruned_duplicates += final_report.duplicate_removed
        summary.pruned_overflow += final_report.overflow_removed

        if len(final_population) < requested_size:
            fill_population, fill_report = self._fill_with_novelty(
                base_population=final_population,
                parents=parents,
                target_size=requested_size,
                generation=generation,
                rng=rng,
                start_child_index=next_child_index + len(novel_raw),
            )
            final_population = fill_population
            summary.novel_generated += fill_report["generated"]
            summary.novel_after_pruning += fill_report["kept"]
            summary.pruned_invalid += fill_report["invalid_removed"]
            summary.pruned_duplicates += fill_report["duplicate_removed"]
            summary.pruned_overflow += fill_report["overflow_removed"]

        summary.final_population_size = len(final_population)
        summary.family_distribution = self._family_distribution(final_population)
        distance_mean, distance_p90, strength_mean, source_distribution = self._child_telemetry(
            children=[*children_raw, *novel_raw],
        )
        summary.parent_child_distance_mean = distance_mean
        summary.parent_child_distance_p90 = distance_p90
        summary.mutation_strength_mean = strength_mean
        summary.source_distribution = source_distribution
        if summary.final_population_size < requested_size:
            summary.notes.append("population_underfilled_after_pruning")

        return EvolutionResult(
            generation=generation,
            population=final_population,
            summary=summary,
        )

    def _build_parent_pool(
        self,
        elites: list[CandidateStrategy],
        survivors: list[CandidateStrategy] | None,
    ) -> list[CandidateStrategy]:
        """Build deterministic parent pool from elites and optional survivors."""

        combined: list[CandidateStrategy] = list(elites)
        if survivors:
            existing_ids = {item.strategy_id for item in combined}
            for survivor in survivors:
                if survivor.strategy_id in existing_ids:
                    continue
                combined.append(survivor)
                existing_ids.add(survivor.strategy_id)
        return combined

    def _elite_target(self, elite_count: int, requested_size: int) -> int:
        """Resolve number of elites to carry into next generation."""

        raw = int(round(requested_size * self.config.elite_ratio))
        target = max(self.config.min_elite_keep, raw)
        target = min(target, elite_count, requested_size)
        return max(0, target)

    def _children_novel_targets(self, *, requested_size: int, elite_target: int) -> tuple[int, int]:
        """Resolve child and novel target counts."""

        remaining = max(0, requested_size - elite_target)
        if remaining == 0:
            return 0, 0

        children_target = int(round(requested_size * self.config.children_ratio))
        children_target = min(children_target, remaining)
        novel_target = remaining - children_target

        if self.config.novelty.enabled:
            novel_target = max(novel_target, self.config.novelty.min_novel_count)
            novel_target = min(novel_target, self.config.novelty.max_novel_count, remaining)
            children_target = max(0, remaining - novel_target)
        else:
            novel_target = 0
            children_target = remaining
        return children_target, novel_target

    def _carry_elites(self, elites: list[CandidateStrategy], *, generation: int) -> list[CandidateStrategy]:
        """Carry elites into next generation as-is (elitism)."""

        carried: list[CandidateStrategy] = []
        for elite in elites:
            config_copy = self._clone_config(elite.config, metadata_updates={"evolution_source": "elite"})
            carried.append(CandidateStrategy(config=config_copy, generation=generation, lineage=list(elite.lineage)))
        return carried

    def _generate_children(
        self,
        *,
        parents: list[CandidateStrategy],
        target_count: int,
        generation: int,
        rng: random.Random,
        start_child_index: int,
    ) -> tuple[list[CandidateStrategy], int, int, int]:
        """Generate child candidates using mutation and crossover."""

        children: list[CandidateStrategy] = []
        crossover_count = 0
        mutation_count = 0
        child_index = start_child_index
        attempts = 0
        max_attempts = max(50, target_count * max(1, self.config.max_attempts_factor))

        while len(children) < target_count and attempts < max_attempts:
            attempts += 1
            child: CandidateStrategy | None = None
            use_crossover = (
                self.config.crossover.enabled
                and len(parents) >= 2
                and rng.random() < self.config.crossover.crossover_rate
            )
            if use_crossover:
                idx_a = rng.randrange(len(parents))
                idx_b = rng.randrange(len(parents))
                if idx_a != idx_b:
                    parent_a = parents[idx_a]
                    parent_b = parents[idx_b]
                    structural_crossover = (
                        rng.random() < self.config.crossover.structural_crossover_probability
                        or parent_a.config.template_name != parent_b.config.template_name
                        or parent_a.config.family != parent_b.config.family
                    )
                    child = self.crossover_engine.crossover(
                        parent_a,
                        parent_b,
                        generation=generation,
                        child_index=child_index,
                        rng=rng,
                        structural=structural_crossover,
                        source="crossover_structural" if structural_crossover else "crossover_parametric",
                    )
                    if child is not None:
                        crossover_count += 1
            if child is None:
                parent = parents[rng.randrange(len(parents))]
                major_mode = rng.random() < self.config.mutation.major_mode_probability
                mutation_mode = "major" if major_mode else "minor"
                child = self.strategy_mutator.mutate_candidate(
                    parent,
                    generation=generation,
                    child_index=child_index,
                    rng=rng,
                    strength=1.0,
                    source="mutation_major" if major_mode else "mutation_minor",
                    mode=mutation_mode,
                    edge_resample=major_mode and rng.random() < self.config.mutation.edge_resample_probability,
                    force_mutate_all=major_mode and rng.random() < self.config.mutation.force_all_params_probability,
                )
                if child is not None:
                    mutation_count += 1

            child_index += 1
            if child is not None:
                children.append(child)
        return children, crossover_count, mutation_count, child_index

    def _fill_with_novelty(
        self,
        *,
        base_population: list[CandidateStrategy],
        parents: list[CandidateStrategy],
        target_size: int,
        generation: int,
        rng: random.Random,
        start_child_index: int,
    ) -> tuple[list[CandidateStrategy], dict[str, int]]:
        """Try filling missing population slots via novelty injection."""

        population = list(base_population)
        stats = {
            "generated": 0,
            "kept": 0,
            "invalid_removed": 0,
            "duplicate_removed": 0,
            "overflow_removed": 0,
        }
        child_index = start_child_index
        while len(population) < target_size:
            deficit = target_size - len(population)
            novel_batch = self.novelty_injector.inject(
                parents=parents,
                target_count=deficit,
                generation=generation,
                start_child_index=child_index,
                rng=rng,
            )
            if not novel_batch:
                break
            stats["generated"] += len(novel_batch)
            child_index += len(novel_batch)

            existing_signatures = self.pruner.signature_set(population)
            kept, report = self.pruner.prune(
                novel_batch,
                target_size=deficit,
                existing_signatures=existing_signatures,
            )
            stats["kept"] += len(kept)
            stats["invalid_removed"] += report.invalid_removed
            stats["duplicate_removed"] += report.duplicate_removed
            stats["overflow_removed"] += report.overflow_removed

            if not kept:
                break
            population.extend(kept)
        return population, stats

    def _clone_config(
        self,
        config: StrategyConfig,
        *,
        metadata_updates: dict[str, object] | None = None,
    ) -> StrategyConfig:
        """Clone strategy config with optional metadata updates."""

        metadata = dict(config.metadata)
        if metadata_updates:
            metadata.update(metadata_updates)
        clone = StrategyConfig(
            id=config.id,
            family=config.family,
            template_name=config.template_name,
            components=config.components,
            params=dict(config.params),
            direction_rules=config.direction_rules,
            entry_rules=config.entry_rules,
            filter_rules=config.filter_rules,
            stop_rule=config.stop_rule,
            take_profit_rule=config.take_profit_rule,
            backtest_settings=dict(config.backtest_settings),
            random_state=config.random_state,
            metadata=metadata,
        )
        clone.validate()
        return clone

    def _family_distribution(self, candidates: list[CandidateStrategy]) -> dict[str, int]:
        """Build family distribution summary from candidate population."""

        distribution: dict[str, int] = {}
        for candidate in candidates:
            family = candidate.config.family
            distribution[family] = distribution.get(family, 0) + 1
        return distribution

    def _child_telemetry(
        self,
        *,
        children: list[CandidateStrategy],
    ) -> tuple[float, float, float, dict[str, int]]:
        """Summarize child mutation/crossover telemetry from metadata."""

        if not children:
            return 0.0, 0.0, 0.0, {}
        distances: list[float] = []
        strengths: list[float] = []
        source_counts: dict[str, int] = {}
        for child in children:
            metadata = child.config.metadata or {}
            source = str(metadata.get("evolution_source", child.source_type or "unknown"))
            source_counts[source] = source_counts.get(source, 0) + 1
            distance = metadata.get("mutation_distance")
            strength = metadata.get("mutation_strength")
            if isinstance(distance, (int, float)):
                distances.append(float(distance))
            if isinstance(strength, (int, float)):
                strengths.append(float(strength))
        if not distances:
            distances = [0.0]
        if not strengths:
            strengths = [0.0]
        ordered = sorted(distances)
        idx = int(round((len(ordered) - 1) * 0.90))
        p90 = float(ordered[max(0, min(len(ordered) - 1, idx))])
        return (
            float(sum(ordered) / len(ordered)),
            p90,
            float(sum(strengths) / len(strengths)),
            dict(sorted(source_counts.items(), key=lambda item: item[0])),
        )
