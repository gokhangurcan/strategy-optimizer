"""Relative Strength Index (RSI) indicator.

Output column example:
    - rsi_14
    - rsi_21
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
class RSIIndicator:
    """Compute RSI with Wilder-style smoothing."""

    timestamp_column: str = "timestamp"
    price_column: str = "close"
    default_length: int = 14

    def compute(self, frame: pd.DataFrame, asof_timestamp: datetime, **kwargs: object) -> pd.DataFrame:
        """Compute RSI columns for one or many lengths."""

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

        close = sliced[self.price_column]
        delta = close.diff()
        gains = delta.clip(lower=0.0)
        losses = -delta.clip(upper=0.0)

        out = pd.DataFrame(index=sliced.index)
        for length in lengths:
            avg_gain = gains.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
            avg_loss = losses.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
            rs = avg_gain / avg_loss.replace(0.0, pd.NA)
            rsi = 100.0 - (100.0 / (1.0 + rs))
            rsi = rsi.where(avg_loss != 0.0, 100.0)
            rsi = rsi.where(~((avg_gain == 0.0) & (avg_loss == 0.0)), 50.0)
            out[make_column_name("rsi", length)] = rsi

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
