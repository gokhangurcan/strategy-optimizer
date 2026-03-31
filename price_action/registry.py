"""Registry for price action event detectors and defaults."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from app.pandas_compat import pd
from price_action.bias import StructureBiasDetector
from price_action.contracts import EventDetector
from price_action.fvg import FairValueGapDetector
from price_action.liquidity import LiquiditySweepDetector
from price_action.models import PriceActionEventSpec, PriceActionInputError
from price_action.structure import StructureDetector
from price_action.swings import SwingDetector


@dataclass(slots=True)
class PriceActionRegistry:
    """Named registry of price-action event detectors."""

    register_defaults: bool = True
    _detectors: dict[str, EventDetector] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Optionally register built-in event detectors."""

        if self.register_defaults:
            self._register_builtin_detectors()

    def register(self, name: str, detector: EventDetector) -> None:
        """Register one detector implementation."""

        key = name.lower()
        if key in self._detectors:
            raise PriceActionInputError(f"Price action detector '{key}' is already registered.")
        self._detectors[key] = detector

    def get(self, name: str) -> EventDetector:
        """Fetch one detector by name."""

        key = name.lower()
        if key not in self._detectors:
            raise PriceActionInputError(f"Price action detector '{key}' is not registered.")
        return self._detectors[key]

    def compute(self, spec: PriceActionEventSpec, frame: pd.DataFrame, asof_timestamp: datetime) -> pd.DataFrame:
        """Compute one event table using event spec."""

        detector = self.get(spec.name)
        return detector.detect(frame=frame, asof_timestamp=asof_timestamp, **spec.params)

    def list_names(self) -> list[str]:
        """Return registered detector names in sorted order."""

        return sorted(self._detectors.keys())

    def _register_builtin_detectors(self) -> None:
        """Register all built-in detectors."""

        self._detectors.clear()
        swings = SwingDetector()
        structure = StructureDetector()
        liquidity = LiquiditySweepDetector()
        fvg = FairValueGapDetector()
        bias = StructureBiasDetector()

        self.register("swings", swings)
        self.register("swing_points", swings)
        self.register("structure", structure)
        self.register("market_structure", structure)
        self.register("liquidity", liquidity)
        self.register("liquidity_sweep", liquidity)
        self.register("fvg", fvg)
        self.register("fair_value_gap", fvg)
        self.register("bias", bias)
        self.register("structure_bias", bias)

