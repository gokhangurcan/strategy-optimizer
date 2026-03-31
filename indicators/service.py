"""Indicator computation orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Sequence

from app.pandas_compat import pd
from indicators.models import IndicatorInputError, IndicatorSpec, normalize_specs
from indicators.registry import IndicatorRegistry


@dataclass(slots=True)
class IndicatorService:
    """Runs selected indicators through the registry."""

    registry: IndicatorRegistry

    def compute_many(
        self,
        names: Sequence[str | IndicatorSpec],
        frame: pd.DataFrame,
        asof_timestamp: datetime,
    ) -> pd.DataFrame:
        """Compute multiple indicators and return merged table.

        Example:
            service.compute_many(
                names=["ema", IndicatorSpec(name="rsi", params={"lengths": [14, 21]})],
                frame=ohlcv,
                asof_timestamp=asof_ts,
            )
        """

        specs = normalize_specs(names)
        if len(specs) == 0:
            return pd.DataFrame(index=getattr(frame, "index", None))

        frames: list[pd.DataFrame] = []
        for spec in specs:
            calculated = self.registry.compute(spec=spec, frame=frame, asof_timestamp=asof_timestamp)
            frames.append(calculated)

        merged = pd.concat(frames, axis=1)
        duplicate_columns = merged.columns[merged.columns.duplicated()].tolist()
        if duplicate_columns:
            raise IndicatorInputError(
                f"Indicator computation created duplicate columns: {sorted(set(duplicate_columns))}"
            )
        return merged

