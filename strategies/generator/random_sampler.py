"""Deterministic random sampling utilities for strategy combinations."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import TypeVar

T = TypeVar("T")


@dataclass(slots=True)
class RandomSampler:
    """Deterministically sample candidate combinations using provided seed."""

    structured_ratio: float = 0.60

    def sample(self, items: list[T], max_samples: int | None, random_state: int) -> list[T]:
        """Return sampled list using mixed structured + random selection."""

        if max_samples is None or max_samples >= len(items):
            return list(items)
        if max_samples <= 0:
            return []

        if items and all(isinstance(item, dict) for item in items):
            return self._sample_structured_dicts(items=items, max_samples=max_samples, random_state=random_state)

        rng = random.Random(random_state)
        return rng.sample(items, k=max_samples)

    def _sample_structured_dicts(self, *, items: list[T], max_samples: int, random_state: int) -> list[T]:
        """Diversify dictionary-like parameter sets with farthest-point coverage."""

        if max_samples >= len(items):
            return list(items)
        rng = random.Random(random_state)
        item_count = len(items)

        structured_target = int(round(max_samples * self.structured_ratio))
        structured_target = max(1, min(max_samples, structured_target))

        indices = list(range(item_count))
        rng.shuffle(indices)
        selected: list[int] = [indices[0]]
        remaining = set(indices[1:])
        while len(selected) < structured_target and remaining:
            best_idx = None
            best_score = -1.0
            for idx in sorted(remaining):
                distance = self._min_distance_to_selected(items=items, candidate_idx=idx, selected_indices=selected)
                if distance > best_score:
                    best_score = distance
                    best_idx = idx
            if best_idx is None:
                break
            selected.append(best_idx)
            remaining.remove(best_idx)

        if len(selected) < max_samples and remaining:
            fill = rng.sample(sorted(remaining), k=min(max_samples - len(selected), len(remaining)))
            selected.extend(fill)
        selected = selected[:max_samples]
        return [items[idx] for idx in selected]

    def _min_distance_to_selected(self, *, items: list[T], candidate_idx: int, selected_indices: list[int]) -> float:
        """Compute minimum normalized parameter distance to current selected set."""

        candidate = items[candidate_idx]
        if not isinstance(candidate, dict):
            return 0.0
        min_distance = 1.0
        for idx in selected_indices:
            other = items[idx]
            if not isinstance(other, dict):
                return 0.0
            distance = self._dict_distance(candidate, other)
            if distance < min_distance:
                min_distance = distance
        return min_distance

    def _dict_distance(self, left: dict[str, object], right: dict[str, object]) -> float:
        """Return normalized mismatch distance across union of keys."""

        keys = sorted(set(left.keys()) | set(right.keys()))
        if not keys:
            return 0.0
        mismatches = 0
        for key in keys:
            if left.get(key) != right.get(key):
                mismatches += 1
        return float(mismatches / len(keys))
