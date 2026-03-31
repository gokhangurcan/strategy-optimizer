"""Deterministic parameter grid generation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Any

from strategies.models import ParameterSpace


@dataclass(slots=True)
class ParamGridGenerator:
    """Build deterministic parameter combinations from parameter space."""

    def generate(self, parameter_space: ParameterSpace) -> list[dict[str, Any]]:
        """Generate cartesian product combinations sorted by key name."""

        self._validate_space(parameter_space)
        if not parameter_space:
            return [{}]

        keys = sorted(parameter_space.keys())
        values = [parameter_space[key] for key in keys]
        combos: list[dict[str, Any]] = []
        for combo in product(*values):
            combos.append(dict(zip(keys, combo, strict=True)))
        return combos

    def _validate_space(self, parameter_space: ParameterSpace) -> None:
        """Validate parameter space structure before cartesian generation."""

        if not isinstance(parameter_space, dict):
            raise ValueError("parameter_space must be a dictionary.")
        for key, values in parameter_space.items():
            if not key:
                raise ValueError("Parameter names cannot be empty.")
            if not isinstance(values, list):
                raise ValueError(f"Parameter '{key}' values must be a list.")
            if len(values) == 0:
                raise ValueError(f"Parameter '{key}' values cannot be empty.")

