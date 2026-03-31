"""Structure bias extraction from market structure events.

Output column examples:
    - structure_bias_close_ps3
    - structure_bias_change_close_ps3
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable

from app.pandas_compat import pd
from price_action.models import (
    PriceActionParameterError,
    align_to_frame_index,
    frame_until_asof,
    make_column_name,
    parse_non_negative_float,
    parse_positive_int,
    require_columns,
)
from price_action.structure import StructureDetector


@dataclass(slots=True)
class StructureBiasDetector:
    """Derive market bias from HH/HL/LH/LL and BOS/CHoCH events."""

    timestamp_column: str = "timestamp"
    default_pivot_strength: int = 3
    default_break_mode: str = "close"
    default_break_tolerance: float = 0.0
    structure_detector: StructureDetector = field(default_factory=StructureDetector)

    def detect(self, frame: pd.DataFrame, asof_timestamp: datetime, **kwargs: object) -> pd.DataFrame:
        """Compute bias state series for one or more pivot strengths."""

        require_columns(frame, [self.timestamp_column])
        sliced = frame_until_asof(
            frame,
            asof_timestamp=asof_timestamp,
            timestamp_column=self.timestamp_column,
        )
        strengths = self._parse_strengths(kwargs)
        break_mode = self._parse_break_mode(kwargs.get("break_mode", self.default_break_mode))
        break_tolerance = parse_non_negative_float(
            "break_tolerance",
            kwargs.get("break_tolerance", self.default_break_tolerance),
        )

        out = pd.DataFrame(index=sliced.index)
        for strength in strengths:
            structure = self.structure_detector.detect(
                frame=sliced,
                asof_timestamp=asof_timestamp,
                pivot_strength=strength,
                break_mode=break_mode,
                break_tolerance=break_tolerance,
            )
            out = pd.concat(
                [
                    out,
                    self._bias_for_strength(
                        structure=structure,
                        strength=strength,
                        break_mode=break_mode,
                    ),
                ],
                axis=1,
            )

        return align_to_frame_index(frame, out)

    def _bias_for_strength(self, *, structure: pd.DataFrame, strength: int, break_mode: str) -> pd.DataFrame:
        """Build bias and change columns from structure events."""

        suffix = f"ps{strength}"
        mode = break_mode.lower()

        hh_col = make_column_name("hh", suffix)
        hl_col = make_column_name("hl", suffix)
        lh_col = make_column_name("lh", suffix)
        ll_col = make_column_name("ll", suffix)
        bos_bull_col = make_column_name("bos", "bull", mode, suffix)
        bos_bear_col = make_column_name("bos", "bear", mode, suffix)
        choch_bull_col = make_column_name("choch", "bull", mode, suffix)
        choch_bear_col = make_column_name("choch", "bear", mode, suffix)

        bias = pd.Series(0.0, index=structure.index, dtype=float)
        change = pd.Series(0.0, index=structure.index, dtype=float)
        current_bias = 0.0

        for idx in structure.index:
            next_bias = current_bias
            if structure.loc[idx, choch_bull_col] == 1.0 or structure.loc[idx, bos_bull_col] == 1.0:
                next_bias = 1.0
            elif structure.loc[idx, choch_bear_col] == 1.0 or structure.loc[idx, bos_bear_col] == 1.0:
                next_bias = -1.0
            elif structure.loc[idx, hh_col] == 1.0 or structure.loc[idx, hl_col] == 1.0:
                next_bias = 1.0
            elif structure.loc[idx, lh_col] == 1.0 or structure.loc[idx, ll_col] == 1.0:
                next_bias = -1.0

            if next_bias != current_bias:
                change.loc[idx] = 1.0
            current_bias = next_bias
            bias.loc[idx] = current_bias

        return pd.DataFrame(
            {
                make_column_name("structure", "bias", mode, suffix): bias,
                make_column_name("structure", "bias", "change", mode, suffix): change,
            },
            index=structure.index,
        )

    def _parse_strengths(self, kwargs: dict[str, object]) -> list[int]:
        """Parse one or many pivot strengths."""

        raw_many = kwargs.get("pivot_strengths")
        raw_single = kwargs.get("pivot_strength")
        raw_lookback = kwargs.get("lookback")
        values: list[int] = []

        if raw_many is not None:
            values.extend(_coerce_int_sequence(raw_many, key="pivot_strengths"))
        if raw_single is not None:
            values.append(parse_positive_int("pivot_strength", raw_single))
        elif raw_lookback is not None:
            values.append(parse_positive_int("lookback", raw_lookback))
        elif not values:
            values.append(self.default_pivot_strength)
        return sorted(set(values))

    def _parse_break_mode(self, value: object) -> str:
        """Validate break mode."""

        if not isinstance(value, str):
            raise PriceActionParameterError("Parameter 'break_mode' must be a string.")
        mode = value.lower().strip()
        if mode not in {"close", "wick"}:
            raise PriceActionParameterError("Parameter 'break_mode' must be either 'close' or 'wick'.")
        return mode


def _coerce_int_sequence(value: object, *, key: str) -> list[int]:
    """Convert value into list of positive integers."""

    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        return [parse_positive_int(key, item) for item in value]
    return [parse_positive_int(key, value)]

