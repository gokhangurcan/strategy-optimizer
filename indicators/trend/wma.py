"""Weighted Moving Average (WMA) indicator.

Output column example:
    - wma_20
    - wma_50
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
class WMAIndicator:
    """Compute linearly weighted moving averages."""

    timestamp_column: str = "timestamp"
    price_column: str = "close"
    default_length: int = 20

    def compute(self, frame: pd.DataFrame, asof_timestamp: datetime, **kwargs: object) -> pd.DataFrame:
        """Compute WMA table with deterministic naming."""

        require_columns(frame, [self.timestamp_column, self.price_column])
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
        series = sliced[self.price_column]
        for length in lengths:
            column = make_column_name("wma", length)
            weights = pd.Series(range(1, length + 1), dtype="float64")
            denominator = float(weights.sum())
            out[column] = series.rolling(window=length, min_periods=length).apply(
                lambda values: float((values * weights.values).sum() / denominator),
                raw=True,
            )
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
