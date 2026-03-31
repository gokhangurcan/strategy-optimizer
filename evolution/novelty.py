"""Novelty candidate injection for evolution diversity."""

from __future__ import annotations

import random

from evolution.models import MutationConfig, NoveltyConfig
from evolution.mutations import StrategyMutator
from strategies.models import CandidateStrategy


class NoveltyInjector:
    """Inject random/mutated novel candidates into next generation."""

    def __init__(self, config: NoveltyConfig, mutation_config: MutationConfig) -> None:
        self.config = config
        self.mutator = StrategyMutator(mutation_config)

    def inject(
        self,
        *,
        parents: list[CandidateStrategy],
        target_count: int,
        generation: int,
        start_child_index: int,
        rng: random.Random,
    ) -> list[CandidateStrategy]:
        """Generate novel candidates using multiple exploratory modes."""

        if not self.config.enabled:
            return []
        if target_count <= 0:
            return []
        if not parents:
            return []

        mode_weights = self._mode_weights(parents)
        accepted: list[CandidateStrategy] = []
        child_index = start_child_index
        attempts = 0
        max_attempts = max(10, target_count * 20)

        while len(accepted) < target_count and attempts < max_attempts:
            attempts += 1
            mode = self._sample_mode(mode_weights=mode_weights, rng=rng)
            child = self._build_novel_candidate(
                mode=mode,
                parents=parents,
                generation=generation,
                child_index=child_index,
                rng=rng,
            )
            child_index += 1
            if child is None:
                continue
            accepted.append(child)
        return accepted

    def _mode_weights(self, parents: list[CandidateStrategy]) -> dict[str, float]:
        """Build normalized novelty-mode weights with availability guards."""

        templates = {candidate.config.template_name for candidate in parents}
        families = {candidate.config.family for candidate in parents}
        weights = {
            "novelty_mutation_minor": max(0.0, float(self.config.minor_mutation_share)),
            "novelty_mutation_major": max(0.0, float(self.config.major_mutation_share)),
            "novelty_template_hop": (
                max(0.0, float(self.config.template_hop_share))
                if len(templates) > 1
                else 0.0
            ),
            "novelty_family_hop": (
                max(0.0, float(self.config.family_hop_share))
                if len(families) > 1
                else 0.0
            ),
            "novelty_edge_resample": max(0.0, float(self.config.edge_resample_share)),
            "novelty_random_injection": max(0.0, float(self.config.random_injection_share) * 0.50),
            "novelty_extreme_config": max(0.0, float(self.config.random_injection_share) * 0.30),
            "novelty_rare_combo": max(0.0, float(self.config.random_injection_share) * 0.20),
        }
        total = sum(weights.values())
        if total <= 0.0:
            return {"novelty_mutation_major": 1.0}
        return {key: value / total for key, value in weights.items()}

    def _sample_mode(self, *, mode_weights: dict[str, float], rng: random.Random) -> str:
        """Sample novelty mode deterministically from normalized weights."""

        threshold = rng.random()
        cumulative = 0.0
        for mode, weight in mode_weights.items():
            cumulative += weight
            if threshold <= cumulative:
                return mode
        return next(iter(mode_weights.keys()))

    def _build_novel_candidate(
        self,
        *,
        mode: str,
        parents: list[CandidateStrategy],
        generation: int,
        child_index: int,
        rng: random.Random,
    ) -> CandidateStrategy | None:
        """Create one novelty candidate for selected mode."""

        if mode == "novelty_template_hop":
            anchor = parents[rng.randrange(len(parents))]
            donor = self._pick_parent_with_different_template(anchor=anchor, parents=parents, rng=rng)
            if donor is None:
                mode = "novelty_mutation_major"
            else:
                child = self.mutator.mutate_candidate(
                    donor,
                    generation=generation,
                    child_index=child_index,
                    rng=rng,
                    strength=self.config.template_hop_strength,
                    source="novelty_template_hop",
                    mode="major",
                    edge_resample=True,
                )
                if child is not None:
                    child.config.metadata["hop_anchor_template"] = anchor.config.template_name
                    child.config.metadata["hop_anchor_family"] = anchor.config.family
                return child

        if mode == "novelty_family_hop":
            anchor = parents[rng.randrange(len(parents))]
            donor = self._pick_parent_with_different_family(anchor=anchor, parents=parents, rng=rng)
            if donor is None:
                mode = "novelty_mutation_major"
            else:
                child = self.mutator.mutate_candidate(
                    donor,
                    generation=generation,
                    child_index=child_index,
                    rng=rng,
                    strength=self.config.family_hop_strength,
                    source="novelty_family_hop",
                    mode="major",
                    edge_resample=True,
                    force_mutate_all=True,
                )
                if child is not None:
                    child.config.metadata["hop_anchor_template"] = anchor.config.template_name
                    child.config.metadata["hop_anchor_family"] = anchor.config.family
                return child

        if mode == "novelty_edge_resample":
            parent = parents[rng.randrange(len(parents))]
            return self.mutator.mutate_candidate(
                parent,
                generation=generation,
                child_index=child_index,
                rng=rng,
                strength=self.config.edge_resample_strength,
                source="novelty_edge_resample",
                mode="major",
                edge_resample=True,
            )

        if mode == "novelty_random_injection":
            parent = parents[rng.randrange(len(parents))]
            return self.mutator.mutate_candidate(
                parent,
                generation=generation,
                child_index=child_index,
                rng=rng,
                strength=self.config.random_injection_strength,
                source="novelty_random_injection",
                mode="major",
                edge_resample=True,
                force_mutate_all=True,
            )

        if mode == "novelty_extreme_config":
            parent = parents[rng.randrange(len(parents))]
            child = self.mutator.mutate_candidate(
                parent,
                generation=generation,
                child_index=child_index,
                rng=rng,
                strength=self.config.random_injection_strength * 1.25,
                source="novelty_extreme_config",
                mode="major",
                edge_resample=True,
                force_mutate_all=True,
            )
            if child is not None:
                self._extremize_child(child=child, rng=rng, rare_combo=False)
            return child

        if mode == "novelty_rare_combo":
            parent = parents[rng.randrange(len(parents))]
            child = self.mutator.mutate_candidate(
                parent,
                generation=generation,
                child_index=child_index,
                rng=rng,
                strength=self.config.random_injection_strength * 1.35,
                source="novelty_rare_combo",
                mode="major",
                edge_resample=True,
                force_mutate_all=True,
            )
            if child is not None:
                self._extremize_child(child=child, rng=rng, rare_combo=True)
            return child

        if mode == "novelty_mutation_minor":
            parent = parents[rng.randrange(len(parents))]
            return self.mutator.mutate_candidate(
                parent,
                generation=generation,
                child_index=child_index,
                rng=rng,
                strength=self.config.minor_mutation_strength,
                source="novelty_mutation_minor",
                mode="minor",
            )

        parent = parents[rng.randrange(len(parents))]
        return self.mutator.mutate_candidate(
            parent,
            generation=generation,
            child_index=child_index,
            rng=rng,
            strength=self.config.major_mutation_strength,
            source="novelty_mutation_major",
            mode="major",
            edge_resample=True,
        )

    def _extremize_child(
        self,
        *,
        child: CandidateStrategy,
        rng: random.Random,
        rare_combo: bool,
    ) -> None:
        """Push child parameters toward extreme/rare regions."""

        params = dict(child.config.params)
        for key in sorted(params.keys()):
            value = params[key]
            if isinstance(value, bool):
                if rng.random() < 0.55:
                    params[key] = not value
                continue
            if isinstance(value, int) and not isinstance(value, bool):
                scale = rng.choice([0.25, 0.50, 2.0, 3.0, 4.0])
                jumped = int(round(float(value) * scale))
                if rare_combo and rng.random() < 0.40:
                    jumped += rng.choice([-7, -5, 5, 7])
                params[key] = max(1, jumped)
                continue
            if isinstance(value, float):
                scale = rng.choice([0.20, 0.40, 1.80, 2.50, 4.00])
                jumped = float(value) * scale
                if rare_combo and rng.random() < 0.45:
                    jumped *= rng.choice([0.15, 5.00])
                params[key] = max(1e-6, float(jumped))
                continue
        child.config.params = params
        child.config.metadata["novelty_profile"] = "rare_combo" if rare_combo else "extreme_config"

    def _pick_parent_with_different_template(
        self,
        *,
        anchor: CandidateStrategy,
        parents: list[CandidateStrategy],
        rng: random.Random,
    ) -> CandidateStrategy | None:
        """Pick random parent from a different template when available."""

        pool = [item for item in parents if item.config.template_name != anchor.config.template_name]
        if not pool:
            return None
        return pool[rng.randrange(len(pool))]

    def _pick_parent_with_different_family(
        self,
        *,
        anchor: CandidateStrategy,
        parents: list[CandidateStrategy],
        rng: random.Random,
    ) -> CandidateStrategy | None:
        """Pick random parent from a different family when available."""

        pool = [item for item in parents if item.config.family != anchor.config.family]
        if not pool:
            return None
        return pool[rng.randrange(len(pool))]
