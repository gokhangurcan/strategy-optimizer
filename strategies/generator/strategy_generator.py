"""High-level strategy generation pipeline."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from statistics import mean, pstdev
from typing import Any

from app.utils import utc_now
from strategies.generator.combination_filtering import StrategyCombinationFilter
from strategies.generator.deduplication import StrategyDeduplicator
from strategies.generator.param_grid import ParamGridGenerator
from strategies.generator.pre_filtering import StrategyConfigPreFilter
from strategies.generator.random_sampler import RandomSampler
from strategies.models import (
    CandidateStrategy,
    ExitRule,
    ParameterSpace,
    RuleSet,
    StrategyConfig,
    StrategyTemplate,
)
from strategies.signatures import exact_strategy_signature, rule_structure_signature, semantic_strategy_signature


@dataclass(slots=True)
class GenerationStats:
    """Generation pipeline statistics for observability and testing."""

    template_name: str
    generation: int
    total_grid: int = 0
    accepted_after_filtering: int = 0
    rejected_after_filtering: int = 0
    sampled_count: int = 0
    structural_variants_used: int = 0
    prefilter_rejected: int = 0
    duplicates_removed: int = 0
    semantic_group_count: int = 0
    semantic_duplicates_identified: int = 0
    final_count: int = 0
    rejection_reason_counts: dict[str, int] = field(default_factory=dict)
    family_distribution: dict[str, int] = field(default_factory=dict)
    template_distribution: dict[str, int] = field(default_factory=dict)
    source_distribution: dict[str, int] = field(default_factory=dict)
    structural_variant_distribution: dict[str, int] = field(default_factory=dict)
    parameter_spread: dict[str, dict[str, Any]] = field(default_factory=dict)
    diversity_report: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class StrategyGenerationResult:
    """Generated strategy configs/candidates plus metadata and stats."""

    strategy_configs: list[StrategyConfig] = field(default_factory=list)
    candidate_strategies: list[CandidateStrategy] = field(default_factory=list)
    stats: GenerationStats | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class StrategyConfigGenerator:
    """Template + parameter-space driven strategy generator pipeline."""

    param_grid_generator: ParamGridGenerator = field(default_factory=ParamGridGenerator)
    random_sampler: RandomSampler = field(default_factory=RandomSampler)
    combination_filter: StrategyCombinationFilter = field(default_factory=StrategyCombinationFilter)
    deduplicator: StrategyDeduplicator = field(default_factory=StrategyDeduplicator)
    pre_filter: StrategyConfigPreFilter = field(default_factory=StrategyConfigPreFilter)
    enable_structural_variants: bool = True
    max_structural_variants: int = 8
    max_semantic_per_group: int = 2

    def generate(
        self,
        template: StrategyTemplate,
        parameter_space: ParameterSpace | None = None,
        *,
        generation: int = 0,
        max_candidates: int | None = None,
        random_state: int = 0,
        include_candidates: bool = True,
    ) -> StrategyGenerationResult:
        """Run full generation pipeline and return configs + stats."""

        template.validate()
        resolved_space = parameter_space if parameter_space else template.params

        raw_grid = self.param_grid_generator.generate(resolved_space)
        filtered = self.combination_filter.filter(template=template, combinations=raw_grid)
        accepted_params = [item.params for item in filtered.accepted]

        sampled_params = self.random_sampler.sample(
            accepted_params,
            max_samples=max_candidates,
            random_state=random_state,
        )
        configs = self._to_strategy_configs(
            template=template,
            params_list=sampled_params,
            generation=generation,
            random_state=random_state,
        )
        prefiltered = self.pre_filter.filter(configs)
        valid_configs = prefiltered.accepted

        deduped = self.deduplicator.deduplicate(valid_configs)
        unique_configs = deduped.unique
        semantic_signatures = self.deduplicator.semantic_signatures(unique_configs)
        unique_configs, semantic_duplicates_identified = self._limit_semantic_duplicates(
            configs=unique_configs,
            semantic_signatures=semantic_signatures,
            target_count=len(sampled_params),
        )
        semantic_signatures = self.deduplicator.semantic_signatures(unique_configs)
        semantic_group_count = len(set(semantic_signatures.values()))
        candidates = self._to_candidates(
            unique_configs,
            generation=generation,
            semantic_signatures=semantic_signatures,
        ) if include_candidates else []

        rejection_reason_counts = dict(filtered.rejected_reason_counts)
        for reason, count in prefiltered.rejected_reason_counts.items():
            rejection_reason_counts[reason] = rejection_reason_counts.get(reason, 0) + int(count)
        source_distribution = self._distribution_by_source(candidates)
        family_distribution = self._distribution_by_family(candidates)
        template_distribution = self._distribution_by_template(candidates)
        structural_variant_distribution = self._distribution_by_variant(unique_configs)
        parameter_spread = self._parameter_spread(unique_configs)
        diversity_report = self._build_diversity_report(
            configs=unique_configs,
            candidates=candidates,
            semantic_group_count=semantic_group_count,
            family_distribution=family_distribution,
            parameter_spread=parameter_spread,
        )

        stats = GenerationStats(
            template_name=template.template_name,
            generation=generation,
            total_grid=len(raw_grid),
            accepted_after_filtering=len(accepted_params),
            rejected_after_filtering=len(filtered.rejected),
            sampled_count=len(sampled_params),
            structural_variants_used=min(self.max_structural_variants, len(self._build_template_variants(template))),
            prefilter_rejected=len(prefiltered.rejected),
            duplicates_removed=deduped.duplicates_removed,
            semantic_group_count=semantic_group_count,
            semantic_duplicates_identified=semantic_duplicates_identified,
            final_count=len(unique_configs),
            rejection_reason_counts=rejection_reason_counts,
            family_distribution=family_distribution,
            template_distribution=template_distribution,
            source_distribution=source_distribution,
            structural_variant_distribution=structural_variant_distribution,
            parameter_spread=parameter_spread,
            diversity_report=diversity_report,
        )
        metadata = {
            "template_fingerprint": template.fingerprint(),
            "random_state": random_state,
            "max_candidates": max_candidates,
            "semantic_group_count": semantic_group_count,
            "semantic_duplicates_identified": semantic_duplicates_identified,
            "diversity_report": diversity_report,
        }
        return StrategyGenerationResult(
            strategy_configs=unique_configs,
            candidate_strategies=candidates,
            stats=stats,
            metadata=metadata,
        )

    def generate_configs(
        self,
        template: StrategyTemplate,
        parameter_space: ParameterSpace | None = None,
        *,
        generation: int = 0,
        max_candidates: int | None = None,
        random_state: int = 0,
    ) -> list[StrategyConfig]:
        """Convenience helper returning StrategyConfig list only."""

        result = self.generate(
            template=template,
            parameter_space=parameter_space,
            generation=generation,
            max_candidates=max_candidates,
            random_state=random_state,
            include_candidates=False,
        )
        return result.strategy_configs

    def _to_strategy_configs(
        self,
        *,
        template: StrategyTemplate,
        params_list: list[dict[str, Any]],
        generation: int,
        random_state: int,
    ) -> list[StrategyConfig]:
        """Instantiate concrete StrategyConfig objects from sampled params."""

        variants = self._build_template_variants(template)
        if not variants:
            variants = [TemplateVariant(name="base", direction_rules=template.direction_rules, entry_rules=template.entry_rules, filter_rules=template.filter_rules, stop_rule=template.stop_rule, take_profit_rule=template.take_profit_rule, backtest_settings=dict(template.backtest_settings))]

        rng = random.Random(int(random_state) + (max(0, int(generation)) * 3571))
        order = list(range(len(variants)))
        rng.shuffle(order)
        configs: list[StrategyConfig] = []
        for idx, params in enumerate(params_list):
            variant = variants[order[idx % len(order)]]
            strategy_id = f"{template.id}_g{generation}_c{idx:04d}"
            created_at_iso = utc_now().isoformat()
            config = StrategyConfig.from_template(
                strategy_id=strategy_id,
                template=template,
                params=params,
                random_state=random_state,
                metadata={
                    "generation": generation,
                    "template_name": template.template_name,
                    "template_family": template.family,
                    "candidate_index": idx,
                    "first_seen_cycle": generation,
                    "first_seen_time": created_at_iso,
                    "evolution_source": "seed",
                    "source_type": "seed",
                    "template_variant": variant.name,
                },
                direction_rules=variant.direction_rules,
                entry_rules=variant.entry_rules,
                filter_rules=variant.filter_rules,
                stop_rule=variant.stop_rule,
                take_profit_rule=variant.take_profit_rule,
                backtest_settings=variant.backtest_settings,
            )
            config.metadata["exact_fingerprint"] = exact_strategy_signature(config)
            config.metadata["semantic_signature"] = semantic_strategy_signature(config)
            config.metadata["rule_structure_signature"] = rule_structure_signature(config)
            configs.append(config)
        return configs

    def _to_candidates(
        self,
        configs: list[StrategyConfig],
        *,
        generation: int,
        semantic_signatures: dict[str, str] | None = None,
    ) -> list[CandidateStrategy]:
        """Convert configs into candidate strategy wrappers."""

        out: list[CandidateStrategy] = []
        semantic_signatures = semantic_signatures or {}
        for config in configs:
            source_type = str(config.metadata.get("source_type", config.metadata.get("evolution_source", "seed")) or "seed")
            parent_id = config.metadata.get("parent_id")
            candidate = CandidateStrategy(
                config=config,
                generation=generation,
                lineage=[config.template_name],
                source_type=source_type,
                parent_id=None if parent_id in (None, "", "None") else str(parent_id),
                exact_fingerprint=str(config.metadata.get("exact_fingerprint", "")),
                semantic_signature=str(config.metadata.get("semantic_signature", semantic_signatures.get(config.id, ""))),
                rule_structure_signature=str(config.metadata.get("rule_structure_signature", "")),
            )
            out.append(candidate)
        return out

    def _build_template_variants(self, template: StrategyTemplate) -> list["TemplateVariant"]:
        """Build conservative structural variants for generation-time diversity."""

        base = TemplateVariant(
            name="base",
            direction_rules=template.direction_rules,
            entry_rules=template.entry_rules,
            filter_rules=template.filter_rules,
            stop_rule=template.stop_rule,
            take_profit_rule=template.take_profit_rule,
            backtest_settings=dict(template.backtest_settings),
        )
        variants: list[TemplateVariant] = [base]
        if not self.enable_structural_variants:
            return variants

        if len(template.entry_rules.conditions) > 1:
            variants.append(
                TemplateVariant(
                    name=f"entry_logic_{'any' if template.entry_rules.logic == 'all' else 'all'}",
                    direction_rules=template.direction_rules,
                    entry_rules=RuleSet(
                        logic="any" if template.entry_rules.logic == "all" else "all",
                        conditions=template.entry_rules.conditions,
                        name=template.entry_rules.name,
                    ),
                    filter_rules=template.filter_rules,
                    stop_rule=template.stop_rule,
                    take_profit_rule=template.take_profit_rule,
                    backtest_settings=dict(template.backtest_settings),
                )
            )

        if len(template.direction_rules.conditions) > 1:
            variants.append(
                TemplateVariant(
                    name=f"direction_logic_{'any' if template.direction_rules.logic == 'all' else 'all'}",
                    direction_rules=RuleSet(
                        logic="any" if template.direction_rules.logic == "all" else "all",
                        conditions=template.direction_rules.conditions,
                        name=template.direction_rules.name,
                    ),
                    entry_rules=template.entry_rules,
                    filter_rules=template.filter_rules,
                    stop_rule=template.stop_rule,
                    take_profit_rule=template.take_profit_rule,
                    backtest_settings=dict(template.backtest_settings),
                )
            )

        if len(template.filter_rules.conditions) > 1:
            relaxed_filter = template.filter_rules.conditions[:-1]
            variants.append(
                TemplateVariant(
                    name="filter_relaxed",
                    direction_rules=template.direction_rules,
                    entry_rules=template.entry_rules,
                    filter_rules=RuleSet(
                        logic=template.filter_rules.logic,
                        conditions=tuple(relaxed_filter),
                        name=template.filter_rules.name,
                    ),
                    stop_rule=template.stop_rule,
                    take_profit_rule=template.take_profit_rule,
                    backtest_settings=dict(template.backtest_settings),
                )
            )

        if len(template.filter_rules.conditions) > 0:
            variants.append(
                TemplateVariant(
                    name="filter_off",
                    direction_rules=template.direction_rules,
                    entry_rules=template.entry_rules,
                    filter_rules=RuleSet(logic="all", conditions=tuple(), name=template.filter_rules.name),
                    stop_rule=template.stop_rule,
                    take_profit_rule=template.take_profit_rule,
                    backtest_settings=dict(template.backtest_settings),
                )
            )

        variants.extend(self._optional_subset_variants(template=template, target="direction"))
        variants.extend(self._optional_subset_variants(template=template, target="entry"))
        variants.extend(self._optional_subset_variants(template=template, target="filter"))

        unique: list[TemplateVariant] = []
        seen: set[tuple[Any, ...]] = set()
        for variant in variants:
            signature = self._variant_signature(variant)
            if signature in seen and variant.name != "base":
                continue
            seen.add(signature)
            unique.append(variant)
            if len(unique) >= max(1, int(self.max_structural_variants)):
                break
        return unique

    def _optional_subset_variants(self, *, template: StrategyTemplate, target: str) -> list["TemplateVariant"]:
        """Build optional-condition subset variants for one rule block."""

        if target == "direction":
            ruleset = template.direction_rules
            min_keep = 1
        elif target == "entry":
            ruleset = template.entry_rules
            min_keep = 1
        else:
            ruleset = template.filter_rules
            min_keep = 0

        total = len(ruleset.conditions)
        if total <= 1:
            return []

        windows = self._subset_windows(total=total, min_keep=min_keep)
        out: list[TemplateVariant] = []
        for suffix, indices in windows:
            subset_conditions = tuple(ruleset.conditions[idx] for idx in indices)
            subset_ruleset = RuleSet(logic=ruleset.logic, conditions=subset_conditions, name=ruleset.name)
            name = f"{target}_subset_{suffix}"
            if target == "direction":
                out.append(
                    TemplateVariant(
                        name=name,
                        direction_rules=subset_ruleset,
                        entry_rules=template.entry_rules,
                        filter_rules=template.filter_rules,
                        stop_rule=template.stop_rule,
                        take_profit_rule=template.take_profit_rule,
                        backtest_settings=dict(template.backtest_settings),
                    )
                )
            elif target == "entry":
                out.append(
                    TemplateVariant(
                        name=name,
                        direction_rules=template.direction_rules,
                        entry_rules=subset_ruleset,
                        filter_rules=template.filter_rules,
                        stop_rule=template.stop_rule,
                        take_profit_rule=template.take_profit_rule,
                        backtest_settings=dict(template.backtest_settings),
                    )
                )
            else:
                out.append(
                    TemplateVariant(
                        name=name,
                        direction_rules=template.direction_rules,
                        entry_rules=template.entry_rules,
                        filter_rules=subset_ruleset,
                        stop_rule=template.stop_rule,
                        take_profit_rule=template.take_profit_rule,
                        backtest_settings=dict(template.backtest_settings),
                    )
                )
        return out

    def _subset_windows(self, *, total: int, min_keep: int) -> list[tuple[str, tuple[int, ...]]]:
        """Return deterministic subset windows for optional rule combinations."""

        windows: list[tuple[str, tuple[int, ...]]] = []
        if total <= min_keep:
            return windows

        all_indices = tuple(range(total))
        if len(all_indices) - 1 >= min_keep:
            windows.append(("drop_first", all_indices[1:]))
            windows.append(("drop_last", all_indices[:-1]))

        half = max(min_keep, total // 2)
        windows.append(("first_half", tuple(range(half))))
        windows.append(("last_half", tuple(range(total - half, total))))

        dedup: list[tuple[str, tuple[int, ...]]] = []
        seen: set[tuple[int, ...]] = set()
        for name, indices in windows:
            if len(indices) < min_keep:
                continue
            if indices in seen:
                continue
            seen.add(indices)
            dedup.append((name, indices))
        return dedup[:3]

    def _variant_signature(self, variant: "TemplateVariant") -> tuple[Any, ...]:
        """Build stable structural signature to remove duplicate variants."""

        return (
            self._ruleset_signature(variant.direction_rules),
            self._ruleset_signature(variant.entry_rules),
            self._ruleset_signature(variant.filter_rules),
            variant.stop_rule.rule_type,
            tuple(sorted((str(key), str(value)) for key, value in variant.stop_rule.params.items())),
            variant.take_profit_rule.rule_type,
            tuple(sorted((str(key), str(value)) for key, value in variant.take_profit_rule.params.items())),
        )

    def _ruleset_signature(self, ruleset: RuleSet) -> tuple[Any, ...]:
        """Return stable ruleset signature for variant deduplication."""

        conditions = tuple(
            (
                condition.left,
                condition.operator,
                str(condition.right),
                int(condition.lookback),
                bool(condition.negate),
            )
            for condition in ruleset.conditions
        )
        return (ruleset.logic, conditions)

    def _distribution_by_source(self, candidates: list[CandidateStrategy]) -> dict[str, int]:
        """Return source-type distribution for generated candidates."""

        counts: dict[str, int] = {}
        for candidate in candidates:
            key = str(candidate.source_type or "seed")
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items(), key=lambda item: item[0]))

    def _distribution_by_family(self, candidates: list[CandidateStrategy]) -> dict[str, int]:
        """Return family distribution for generated candidates."""

        counts: dict[str, int] = {}
        for candidate in candidates:
            key = str(candidate.config.family)
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items(), key=lambda item: item[0]))

    def _distribution_by_template(self, candidates: list[CandidateStrategy]) -> dict[str, int]:
        """Return template distribution for generated candidates."""

        counts: dict[str, int] = {}
        for candidate in candidates:
            key = str(candidate.config.template_name)
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items(), key=lambda item: item[0]))

    def _distribution_by_variant(self, configs: list[StrategyConfig]) -> dict[str, int]:
        """Return structural variant distribution for generated configs."""

        counts: dict[str, int] = {}
        for config in configs:
            key = str(config.metadata.get("template_variant", "base"))
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items(), key=lambda item: item[0]))

    def _parameter_spread(self, configs: list[StrategyConfig]) -> dict[str, dict[str, Any]]:
        """Return parameter spread metrics per parameter key."""

        values_by_param: dict[str, list[Any]] = {}
        for config in configs:
            for key, value in config.params.items():
                values_by_param.setdefault(str(key), []).append(value)

        out: dict[str, dict[str, Any]] = {}
        total = max(1, len(configs))
        for key in sorted(values_by_param.keys()):
            values = values_by_param[key]
            unique_values = sorted({str(item) for item in values})
            entry: dict[str, Any] = {
                "count": len(values),
                "unique_count": len(unique_values),
                "unique_ratio": float(len(unique_values) / max(1, len(values))),
                "coverage_ratio": float(len(unique_values) / total),
                "sample_values": unique_values[:8],
            }
            numeric_values = [float(item) for item in values if isinstance(item, (int, float)) and not isinstance(item, bool)]
            if numeric_values and len(numeric_values) == len(values):
                entry["min"] = min(numeric_values)
                entry["max"] = max(numeric_values)
                entry["mean"] = mean(numeric_values)
                entry["std"] = pstdev(numeric_values) if len(numeric_values) > 1 else 0.0
            out[key] = entry
        return out

    def _build_diversity_report(
        self,
        *,
        configs: list[StrategyConfig],
        candidates: list[CandidateStrategy],
        semantic_group_count: int,
        family_distribution: dict[str, int],
        parameter_spread: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        """Build compact diversity report for observability."""

        total = len(configs)
        if total <= 0:
            return {
                "total_candidates": 0,
                "unique_fingerprints": 0,
                "semantic_groups": 0,
                "unique_rule_structures": 0,
                "family_distribution": {},
                "parameter_spread": {},
            }

        unique_fingerprints = len({config.fingerprint() for config in configs})
        unique_rule_structures = len({candidate.rule_structure_signature for candidate in candidates})
        max_family_share = 0.0
        if family_distribution:
            max_family_share = max(float(count / total) for count in family_distribution.values())
        avg_parameter_uniqueness = mean(
            float(item.get("unique_ratio", 0.0))
            for item in parameter_spread.values()
        ) if parameter_spread else 0.0
        return {
            "total_candidates": total,
            "unique_fingerprints": unique_fingerprints,
            "semantic_groups": int(semantic_group_count),
            "unique_rule_structures": int(unique_rule_structures),
            "family_distribution": dict(family_distribution),
            "max_family_share": float(max_family_share),
            "avg_parameter_uniqueness": float(avg_parameter_uniqueness),
            "parameter_spread": dict(parameter_spread),
        }

    def _limit_semantic_duplicates(
        self,
        *,
        configs: list[StrategyConfig],
        semantic_signatures: dict[str, str],
        target_count: int,
    ) -> tuple[list[StrategyConfig], int]:
        """Conservatively cap semantic clones while preserving candidate budget."""

        cap = max(0, int(self.max_semantic_per_group))
        if cap <= 0 or not configs:
            return list(configs), 0

        grouped: dict[str, list[StrategyConfig]] = {}
        for config in configs:
            signature = semantic_signatures.get(config.id) or semantic_strategy_signature(config)
            grouped.setdefault(signature, []).append(config)

        kept: list[StrategyConfig] = []
        overflow: list[StrategyConfig] = []
        for signature in sorted(grouped.keys()):
            items = sorted(grouped[signature], key=lambda item: item.id)
            kept.extend(items[:cap])
            overflow.extend(items[cap:])

        identified = len(overflow)
        if len(kept) < target_count and overflow:
            refill_needed = min(target_count - len(kept), len(overflow))
            kept.extend(sorted(overflow, key=lambda item: item.id)[:refill_needed])
        kept = sorted(kept, key=lambda item: item.id)
        return kept, identified


@dataclass(slots=True, frozen=True)
class TemplateVariant:
    """One structural variant derived from a base strategy template."""

    name: str
    direction_rules: RuleSet
    entry_rules: RuleSet
    filter_rules: RuleSet
    stop_rule: ExitRule
    take_profit_rule: ExitRule
    backtest_settings: dict[str, Any]


@dataclass(slots=True)
class CandidateStrategyGenerator:
    """Backward-compatible wrapper returning candidate strategy list."""

    pipeline: StrategyConfigGenerator = field(default_factory=StrategyConfigGenerator)

    def generate(
        self,
        template: StrategyTemplate,
        parameter_space: ParameterSpace,
        generation: int = 0,
        max_candidates: int | None = None,
        random_state: int = 0,
    ) -> list[CandidateStrategy]:
        """Generate candidate strategies from template and parameter space."""

        result = self.pipeline.generate(
            template=template,
            parameter_space=parameter_space,
            generation=generation,
            max_candidates=max_candidates,
            random_state=random_state,
            include_candidates=True,
        )
        return result.candidate_strategies

    def generate_with_stats(
        self,
        template: StrategyTemplate,
        parameter_space: ParameterSpace,
        generation: int = 0,
        max_candidates: int | None = None,
        random_state: int = 0,
    ) -> StrategyGenerationResult:
        """Generate candidate strategies with statistics and metadata."""

        return self.pipeline.generate(
            template=template,
            parameter_space=parameter_space,
            generation=generation,
            max_candidates=max_candidates,
            random_state=random_state,
            include_candidates=True,
        )
