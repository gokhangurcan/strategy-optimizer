"""Price action orchestration service."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Sequence

from app.pandas_compat import pd
from price_action.models import PriceActionEventSpec, PriceActionInputError, normalize_specs
from price_action.registry import PriceActionRegistry


@dataclass(slots=True)
class PriceActionService:
    """Runs selected price-action event detectors."""

    registry: PriceActionRegistry

    def detect_many(
        self,
        names: Sequence[str | PriceActionEventSpec],
        frame: pd.DataFrame,
        asof_timestamp: datetime,
    ) -> pd.DataFrame:
        """Detect multiple event groups and return merged table.

        Example:
            service.detect_many(
                names=[
                    "swings",
                    PriceActionEventSpec(name="structure", params={"pivot_strength": 3, "break_mode": "close"}),
                ],
                frame=ohlcv,
                asof_timestamp=asof_ts,
            )
        """

        specs = normalize_specs(names)
        if len(specs) == 0:
            return pd.DataFrame(index=getattr(frame, "index", None))

        frames: list[pd.DataFrame] = []
        for spec in specs:
            frames.append(self.registry.compute(spec=spec, frame=frame, asof_timestamp=asof_timestamp))

        merged = pd.concat(frames, axis=1)
        duplicate_columns = merged.columns[merged.columns.duplicated()].tolist()
        if duplicate_columns:
            raise PriceActionInputError(
                f"Price action computation created duplicate columns: {sorted(set(duplicate_columns))}"
            )
        return merged

