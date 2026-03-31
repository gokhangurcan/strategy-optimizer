"""Donchian Channel indicator.

Output column example:
    - donchian_high_20
    - donchian_low_20
    - donchian_mid_20
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from app.pandas_compat import pd
from indicators.models import (
    IndicatorParameterError,
    align_to_frame_index,
    frame_until_asof,
    make_column_name,
    parse_int_params,
    require_columns,
)


@dataclass(slots=True)
class DonchianChannelIndicator:
    """Compute Donchian channel upper/lower/mid bands."""

    timestamp_column: str = "timestamp"
    high_column: str = "high"
    low_column: str = "low"
    default_length: int = 20

    def compute(self, frame: pd.DataFrame, asof_timestamp: datetime, **kwargs: object) -> pd.DataFrame:
        """Compute Donchian channel columns for one or many lengths."""

        require_columns(frame, [self.timestamp_column, self.high_column, self.low_column])
        sliced = frame_until_asof(
            frame,
            asof_timestamp=asof_timestamp,
            timestamp_column=self.timestamp_column,
        )
        lengths = parse_int_params(
            key="length",
            single=_as_int_or_none(kwargs.get("length")),
            many=_as_int_list_or_none(kwargs.get("lengths")),
            default=self.default_length,
        )

        out = pd.DataFrame(index=sliced.index)
        high = sliced[self.high_column]
        low = sliced[self.low_column]

        for length in lengths:
            upper = high.rolling(window=length, min_periods=length).max()
            lower = low.rolling(window=length, min_periods=length).min()
            mid = (upper + lower) / 2.0
            out[make_column_name("donchian", "high", length)] = upper
            out[make_column_name("donchian", "low", length)] = lower
            out[make_column_name("donchian", "mid", length)] = mid

        return align_to_frame_index(frame, out)


def _as_int_or_none(value: object) -> int | None:
    """Cast optional integer-like value."""

    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise IndicatorParameterError("Parameter 'length' must be an integer.") from exc


def _as_int_list_or_none(value: object) -> list[int] | None:
    """Cast optional list-like integer values."""

    if value is None:
        return None
    if isinstance(value, (list, tuple, set)):
        try:
            return [int(item) for item in value]
        except (TypeError, ValueError) as exc:
            raise IndicatorParameterError("Parameter 'lengths' must be a sequence of integers.") from exc
    try:
        return [int(value)]
    except (TypeError, ValueError) as exc:
        raise IndicatorParameterError("Parameter 'lengths' must be a sequence of integers.") from exc
