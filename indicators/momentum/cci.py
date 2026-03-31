"""Commodity Channel Index (CCI) indicator.

Output column example:
    - cci_20
    - cci_50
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
class CCIIndicator:
    """Compute CCI for one or many window lengths."""

    timestamp_column: str = "timestamp"
    high_column: str = "high"
    low_column: str = "low"
    close_column: str = "close"
    default_length: int = 20
    scaling_constant: float = 0.015

    def compute(self, frame: pd.DataFrame, asof_timestamp: datetime, **kwargs: object) -> pd.DataFrame:
        """Compute CCI columns with deterministic naming."""

        require_columns(frame, [self.timestamp_column, self.high_column, self.low_column, self.close_column])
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

        high = sliced[self.high_column]
        low = sliced[self.low_column]
        close = sliced[self.close_column]
        typical_price = (high + low + close) / 3.0

        out = pd.DataFrame(index=sliced.index)
        for length in lengths:
            sma = typical_price.rolling(window=length, min_periods=length).mean()
            # CCI uses mean absolute deviation around the current-window mean.
            mean_abs_dev = typical_price.rolling(window=length, min_periods=length).apply(
                _mean_abs_deviation,
                raw=True,
            )
            cci = (typical_price - sma) / (self.scaling_constant * mean_abs_dev.replace(0.0, pd.NA))
            out[make_column_name("cci", length)] = cci

        return align_to_frame_index(frame, out)


def _mean_abs_deviation(values: object) -> float:
    """Return mean absolute deviation for a rolling numeric window."""

    window = pd.Series(values, dtype="float64")
    center = float(window.mean())
    return float((window - center).abs().mean())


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
