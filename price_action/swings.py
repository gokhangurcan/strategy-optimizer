"""Swing high / swing low detection with confirmation-based signaling.

Output column examples:
    - swing_high_ps3
    - swing_low_ps3
    - swing_high_level_ps3
    - swing_low_level_ps3
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

from app.pandas_compat import pd
from price_action.models import (
    align_to_frame_index,
    frame_until_asof,
    make_column_name,
    parse_positive_int,
    require_columns,
)


@dataclass(slots=True)
class SwingDetector:
    """Detect confirmed swing highs/lows using pivot strength.

    A swing at index `i` is confirmed at index `i + pivot_strength`.
    This confirmation shift prevents lookahead bias.
    """

    timestamp_column: str = "timestamp"
    high_column: str = "high"
    low_column: str = "low"
    default_pivot_strength: int = 3

    def detect(self, frame: pd.DataFrame, asof_timestamp: datetime, **kwargs: object) -> pd.DataFrame:
        """Detect swing events for one or many pivot strengths."""

        require_columns(frame, [self.timestamp_column, self.high_column, self.low_column])
        sliced = frame_until_asof(
            frame,
            asof_timestamp=asof_timestamp,
            timestamp_column=self.timestamp_column,
        )
        strengths = self._parse_strengths(kwargs)
        out = pd.DataFrame(index=sliced.index)

        high_values = sliced[self.high_column].to_numpy(dtype=float)
        low_values = sliced[self.low_column].to_numpy(dtype=float)
        size = len(sliced)

        for strength in strengths:
            high_event = pd.Series(0.0, index=sliced.index, dtype=float)
            low_event = pd.Series(0.0, index=sliced.index, dtype=float)
            high_level = pd.Series(float("nan"), index=sliced.index, dtype=float)
            low_level = pd.Series(float("nan"), index=sliced.index, dtype=float)
            high_pivot_idx = pd.Series(float("nan"), index=sliced.index, dtype=float)
            low_pivot_idx = pd.Series(float("nan"), index=sliced.index, dtype=float)

            for pivot_idx in range(strength, size - strength):
                left_high = high_values[pivot_idx - strength : pivot_idx]
                right_high = high_values[pivot_idx + 1 : pivot_idx + strength + 1]
                left_low = low_values[pivot_idx - strength : pivot_idx]
                right_low = low_values[pivot_idx + 1 : pivot_idx + strength + 1]

                current_high = high_values[pivot_idx]
                current_low = low_values[pivot_idx]
                confirm_idx = pivot_idx + strength
                confirm_label = sliced.index[confirm_idx]

                if current_high > left_high.max() and current_high > right_high.max():
                    high_event.loc[confirm_label] = 1.0
                    high_level.loc[confirm_label] = current_high
                    high_pivot_idx.loc[confirm_label] = float(pivot_idx)

                if current_low < left_low.min() and current_low < right_low.min():
                    low_event.loc[confirm_label] = 1.0
                    low_level.loc[confirm_label] = current_low
                    low_pivot_idx.loc[confirm_label] = float(pivot_idx)

            suffix = f"ps{strength}"
            out[make_column_name("swing", "high", suffix)] = high_event
            out[make_column_name("swing", "low", suffix)] = low_event
            out[make_column_name("swing", "high", "level", suffix)] = high_level
            out[make_column_name("swing", "low", "level", suffix)] = low_level
            out[make_column_name("swing", "high", "pivot_idx", suffix)] = high_pivot_idx
            out[make_column_name("swing", "low", "pivot_idx", suffix)] = low_pivot_idx

        return align_to_frame_index(frame, out)

    def _parse_strengths(self, kwargs: dict[str, object]) -> list[int]:
        """Parse pivot strength parameters supporting aliases and multiple values."""

        raw_many = kwargs.get("pivot_strengths")
        raw_single = kwargs.get("pivot_strength")
        raw_lookback = kwargs.get("lookback")

        values: list[int] = []
        if raw_many is not None:
            values.extend(_coerce_int_sequence(raw_many, key="pivot_strengths"))

        if raw_single is not None:
            values.append(parse_positive_int("pivot_strength", raw_single, minimum=1))
        elif raw_lookback is not None:
            values.append(parse_positive_int("lookback", raw_lookback, minimum=1))
        elif not values:
            values.append(self.default_pivot_strength)

        return sorted(set(values))


def _coerce_int_sequence(value: object, *, key: str) -> list[int]:
    """Convert an object to list of validated positive integers."""

    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        return [parse_positive_int(key, item, minimum=1) for item in value]
    return [parse_positive_int(key, value, minimum=1)]

