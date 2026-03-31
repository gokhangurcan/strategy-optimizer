"""Liquidity sweep event detection.

Output column examples:
    - liq_sweep_high_ps3_tol_0p001
    - liq_sweep_low_ps3_tol_0p001
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable

from app.pandas_compat import pd
from price_action.models import (
    align_to_frame_index,
    frame_until_asof,
    make_column_name,
    parse_non_negative_float,
    parse_positive_int,
    require_columns,
)
from price_action.swings import SwingDetector


@dataclass(slots=True)
class LiquiditySweepDetector:
    """Detect buy-side/sell-side liquidity sweeps around confirmed swings."""

    timestamp_column: str = "timestamp"
    high_column: str = "high"
    low_column: str = "low"
    close_column: str = "close"
    default_pivot_strength: int = 3
    default_tolerance: float = 0.001
    swing_detector: SwingDetector = field(default_factory=SwingDetector)

    def detect(self, frame: pd.DataFrame, asof_timestamp: datetime, **kwargs: object) -> pd.DataFrame:
        """Detect liquidity sweep events for one or many pivot strengths."""

        require_columns(frame, [self.timestamp_column, self.high_column, self.low_column, self.close_column])
        sliced = frame_until_asof(
            frame,
            asof_timestamp=asof_timestamp,
            timestamp_column=self.timestamp_column,
        )
        strengths = self._parse_strengths(kwargs)
        tolerance = parse_non_negative_float("tolerance", kwargs.get("tolerance", self.default_tolerance))
        out = pd.DataFrame(index=sliced.index)

        for strength in strengths:
            swings = self.swing_detector.detect(
                frame=sliced,
                asof_timestamp=asof_timestamp,
                pivot_strength=strength,
            )
            out = pd.concat(
                [
                    out,
                    self._sweeps_for_strength(
                        sliced=sliced,
                        swings=swings,
                        strength=strength,
                        tolerance=tolerance,
                    ),
                ],
                axis=1,
            )

        return align_to_frame_index(frame, out)

    def _sweeps_for_strength(
        self,
        *,
        sliced: pd.DataFrame,
        swings: pd.DataFrame,
        strength: int,
        tolerance: float,
    ) -> pd.DataFrame:
        """Build sweep columns for one pivot strength."""

        suffix = f"ps{strength}"
        sh_col = make_column_name("swing", "high", suffix)
        sl_col = make_column_name("swing", "low", suffix)
        sh_level_col = make_column_name("swing", "high", "level", suffix)
        sl_level_col = make_column_name("swing", "low", "level", suffix)

        high_sweep = pd.Series(0.0, index=sliced.index, dtype=float)
        low_sweep = pd.Series(0.0, index=sliced.index, dtype=float)
        high_level_series = pd.Series(float("nan"), index=sliced.index, dtype=float)
        low_level_series = pd.Series(float("nan"), index=sliced.index, dtype=float)

        last_high_level: float | None = None
        last_low_level: float | None = None
        high_level_swept = False
        low_level_swept = False

        for idx in sliced.index:
            if swings.loc[idx, sh_col] == 1.0 and not pd.isna(swings.loc[idx, sh_level_col]):
                last_high_level = float(swings.loc[idx, sh_level_col])
                high_level_swept = False
            if swings.loc[idx, sl_col] == 1.0 and not pd.isna(swings.loc[idx, sl_level_col]):
                last_low_level = float(swings.loc[idx, sl_level_col])
                low_level_swept = False

            high = float(sliced.loc[idx, self.high_column])
            low = float(sliced.loc[idx, self.low_column])
            close = float(sliced.loc[idx, self.close_column])

            if last_high_level is not None and not high_level_swept:
                if high > last_high_level * (1.0 + tolerance) and close < last_high_level:
                    high_sweep.loc[idx] = 1.0
                    high_level_series.loc[idx] = last_high_level
                    high_level_swept = True

            if last_low_level is not None and not low_level_swept:
                if low < last_low_level * (1.0 - tolerance) and close > last_low_level:
                    low_sweep.loc[idx] = 1.0
                    low_level_series.loc[idx] = last_low_level
                    low_level_swept = True

        return pd.DataFrame(
            {
                make_column_name("liq", "sweep", "high", suffix, "tol", tolerance): high_sweep,
                make_column_name("liq", "sweep", "low", suffix, "tol", tolerance): low_sweep,
                make_column_name("liq", "sweep", "high", "level", suffix): high_level_series,
                make_column_name("liq", "sweep", "low", "level", suffix): low_level_series,
            },
            index=sliced.index,
        )

    def _parse_strengths(self, kwargs: dict[str, object]) -> list[int]:
        """Parse pivot strength / pivot sensitivity parameters."""

        raw_many = kwargs.get("pivot_strengths")
        raw_single = kwargs.get("pivot_strength")
        raw_sensitivity = kwargs.get("pivot_sensitivity")
        values: list[int] = []

        if raw_many is not None:
            values.extend(_coerce_int_sequence(raw_many, key="pivot_strengths"))
        if raw_single is not None:
            values.append(parse_positive_int("pivot_strength", raw_single))
        elif raw_sensitivity is not None:
            values.append(parse_positive_int("pivot_sensitivity", raw_sensitivity))
        elif not values:
            values.append(self.default_pivot_strength)
        return sorted(set(values))


def _coerce_int_sequence(value: object, *, key: str) -> list[int]:
    """Convert value to list of positive integers."""

    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        return [parse_positive_int(key, item) for item in value]
    return [parse_positive_int(key, value)]

