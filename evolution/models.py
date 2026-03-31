"""Evolution-layer models."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from strategies.models import CandidateStrategy

SimilarityMode = Literal["hash", "family_template", "none"]


@dataclass(slots=True)
class SelectionConfig:
    """Selection behavior configuration."""

    top_n: int = 20
    elite_n: int = 5
    min_final_score: float = 0.0
    require_quality_pass: bool = True
    diversity_enabled: bool = True
    max_per_family: int = 3
    max_per_template: int = 9999
    similarity_dedup_enabled: bool = True
    similarity_mode: SimilarityMode = "hash"


@dataclass(slots=True)
class SelectionCandidate:
    """Normalized candidate used by selection pipeline."""

    strategy_id: str
    final_score: float
    pre_filter_score: float
    post_filter_score: float
    passed_quality_filters: bool
    family: str = "unknown"
    template_name: str | None = None
    strategy_hash: str | None = None
    generation: int | None = None
    metrics: dict[str, float | int | None] = field(default_factory=dict)
    component_scores: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def similarity_group(self) -> str:
        """Best-effort similarity group key."""

        if self.strategy_hash:
            return self.strategy_hash
        if self.template_name:
            return f"{self.family}:{self.template_name}"
        return self.strategy_id


@dataclass(slots=True)
class SurvivorPool:
    """Survivor pool selected for next generation operations."""

    candidates: list[SelectionCandidate] = field(default_factory=list)

    @property
    def ids(self) -> list[str]:
        """Return survivor strategy ids in rank order."""

        return [item.strategy_id for item in self.candidates]


@dataclass(slots=True)
class ElitePool:
    """Elite pool (top subset of survivor pool)."""

    candidates: list[SelectionCandidate] = field(default_factory=list)

    @property
    def ids(self) -> list[str]:
        """Return elite strategy ids in rank order."""

        return [item.strategy_id for item in self.candidates]


@dataclass(slots=True)
class SelectionReport:
    """Explainable selection report with filtering/diversity decisions."""

    input_count: int = 0
    passed_hard_filters: int = 0
    removed_by_hard_filters: int = 0
    removed_by_similarity: int = 0
    removed_by_diversity: int = 0
    survivor_count: int = 0
    elite_count: int = 0
    rejected_reason_counts: dict[str, int] = field(default_factory=dict)
    family_distribution_input: dict[str, int] = field(default_factory=dict)
    family_distribution_survivor: dict[str, int] = field(default_factory=dict)
    config_snapshot: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SelectionResult:
    """Selection output for one generation."""

    generation: int
    elite_ids: list[str] = field(default_factory=list)
    survivor_ids: list[str] = field(default_factory=list)
    elite_pool: ElitePool = field(default_factory=ElitePool)
    survivor_pool: SurvivorPool = field(default_factory=SurvivorPool)
    report: SelectionReport | None = None
    selected_population_meta: dict[str, float] = field(default_factory=dict)
    selected_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass(slots=True)
class MutationConfig:
    """Mutation behavior configuration."""

    param_mutation_rate: float = 0.75
    rule_mutation_rate: float = 0.22
    template_mutation_rate: float = 0.08
    numeric_jitter_pct: float = 0.28
    max_numeric_jitter_pct: float = 0.75
    major_mutation_probability: float = 0.22
    forced_mutation_ratio: float = 0.35
    min_mutated_params: int = 1
    bool_flip_probability: float = 0.25
    max_lookback_delta: int = 4
    minor_strength: float = 0.90
    major_strength: float = 1.85
    major_mode_probability: float = 0.35
    major_rule_rewire_probability: float = 0.30
    edge_resample_probability: float = 0.25
    force_all_params_probability: float = 0.15
    parameter_jump_probability: float = 0.32
    indicator_swap_probability: float = 0.22
    allow_exit_mode_shift: bool = False
    exit_mode_shift_probability: float = 0.10


@dataclass(slots=True)
class CrossoverConfig:
    """Crossover behavior configuration."""

    enabled: bool = True
    crossover_rate: float = 0.40
    allow_cross_family: bool = False
    allow_cross_template: bool = True
    rule_mix_probability: float = 0.65
    numeric_blend_probability: float = 0.60
    structural_crossover_probability: float = 0.35
    param_extrapolation_probability: float = 0.28
    rule_structural_mix_probability: float = 0.55
    structural_rule_add_probability: float = 0.35
    structural_rule_drop_probability: float = 0.25
    block_mix_probability: float = 0.45
    entry_exit_mix_probability: float = 0.40


@dataclass(slots=True)
class PruningConfig:
    """Population pruning behavior configuration."""

    deduplicate: bool = True
    validate_children: bool = True
    max_population: int | None = None


@dataclass(slots=True)
class NoveltyConfig:
    """Novelty/random candidate injection configuration."""

    enabled: bool = True
    ratio: float = 0.15
    min_novel_count: int = 0
    max_novel_count: int = 50
    mutation_strength: float = 1.75
    minor_mutation_share: float = 0.30
    major_mutation_share: float = 0.30
    template_hop_share: float = 0.18
    family_hop_share: float = 0.08
    edge_resample_share: float = 0.08
    random_injection_share: float = 0.06
    minor_mutation_strength: float = 1.35
    major_mutation_strength: float = 2.25
    template_hop_strength: float = 2.10
    family_hop_strength: float = 2.45
    edge_resample_strength: float = 2.30
    random_injection_strength: float = 2.65


@dataclass(slots=True)
class EvolutionConfig:
    """Generation N+1 population build configuration."""

    elite_ratio: float = 0.20
    children_ratio: float = 0.65
    novel_ratio: float = 0.15
    min_elite_keep: int = 1
    max_attempts_factor: int = 25
    mutation: MutationConfig = field(default_factory=MutationConfig)
    crossover: CrossoverConfig = field(default_factory=CrossoverConfig)
    pruning: PruningConfig = field(default_factory=PruningConfig)
    novelty: NoveltyConfig = field(default_factory=NoveltyConfig)


@dataclass(slots=True)
class PopulationSummary:
    """Explainable population composition summary."""

    generation: int
    requested_population_size: int
    input_elite_count: int
    input_parent_count: int
    elite_kept: int = 0
    children_generated: int = 0
    children_after_pruning: int = 0
    novel_generated: int = 0
    novel_after_pruning: int = 0
    pruned_invalid: int = 0
    pruned_duplicates: int = 0
    pruned_overflow: int = 0
    crossover_children: int = 0
    mutation_children: int = 0
    parent_child_distance_mean: float = 0.0
    parent_child_distance_p90: float = 0.0
    mutation_strength_mean: float = 0.0
    source_distribution: dict[str, int] = field(default_factory=dict)
    final_population_size: int = 0
    family_distribution: dict[str, int] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


@dataclass(slots=True)
class EvolutionResult:
    """Evolution output for one generation transition."""

    generation: int
    population: list["CandidateStrategy"] = field(default_factory=list)
    summary: PopulationSummary | None = None
