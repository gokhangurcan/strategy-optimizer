"""Regime and robustness-oriented metric computation."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp
from statistics import mean, pstdev
from typing import Any

from backtest.models import BacktestResult


@dataclass(slots=True)
class RegimeMetricsCalculator:
    """Compute regime robustness and parameter-sensitivity proxies."""

    neutral_robustness: float = 0.5
    neutral_parameter_stability: float = 0.5

    def compute(self, result: BacktestResult) -> dict[str, float | None]:
        """Return regime/robustness metrics and sensitivity infrastructure fields."""

        metadata = dict(result.metadata)
        regime_performance = self._extract_regime_performance(metadata)
        regime_robustness = self._regime_robustness(regime_performance)

        sensitivity_raw = metadata.get("parameter_sensitivity")
        parameter_sensitivity = self._to_optional_float(sensitivity_raw)
        if parameter_sensitivity is None:
            parameter_stability = self.neutral_parameter_stability
        else:
            parameter_stability = 1.0 - self._clamp01(abs(parameter_sensitivity))

        robustness_proxy = 0.5 * regime_robustness + 0.5 * parameter_stability
        return {
            "regime_robustness": float(regime_robustness),
            "parameter_sensitivity": parameter_sensitivity,
            "parameter_stability": float(parameter_stability),
            "robustness_proxy": float(robustness_proxy),
        }

    def _extract_regime_performance(self, metadata: dict[str, Any]) -> dict[str, float]:
        """Extract optional regime-performance mapping from backtest metadata."""

        value = metadata.get("regime_performance")
        if not isinstance(value, dict):
            return {}
        clean: dict[str, float] = {}
        for key, raw in value.items():
            casted = self._to_optional_float(raw)
            if casted is None:
                continue
            clean[str(key)] = casted
        return clean

    def _regime_robustness(self, regime_performance: dict[str, float]) -> float:
        """Map regime cross-section stability to [0, 1]."""

        values = list(regime_performance.values())
        if len(values) < 2:
            return self.neutral_robustness
        avg = mean(values)
        dispersion = pstdev(values)
        cv = dispersion / (abs(avg) + 1e-9)
        return max(0.0, min(1.0, exp(-cv)))

    def _clamp01(self, value: float) -> float:
        """Clamp numeric value into [0, 1]."""

        return max(0.0, min(1.0, value))

    def _to_optional_float(self, value: Any) -> float | None:
        """Safely convert scalar-like values into float."""

        try:
            if value is None:
                return None
            return float(value)
        except (TypeError, ValueError):
            return None

