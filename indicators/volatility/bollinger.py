"""Bollinger Bands indicator.

Output column example:
    - bb_mid_20_2
    - bb_upper_20_2
    - bb_lower_20_2
    - bb_width_20_2
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

from app.pandas_compat import pd
from indicators.models import (
    IndicatorParameterError,
    align_to_frame_index,
    frame_until_asof,
    make_column_name,
    parse_int_params,
    require_columns,
    validate_positive_float,
)


@dataclass(slots=True)
class BollingerBandsIndicator:
    """Compute Bollinger band components for one or many parameter sets."""

    timestamp_column: str = "timestamp"
    price_column: str = "close"
    default_length: int = 20
    default_std_mult: float = 2.0

    def compute(self, frame: pd.DataFrame, asof_timestamp: datetime, **kwargs: object) -> pd.DataFrame:
        """Compute Bollinger bands with deterministic naming."""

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
        std_multipliers = _parse_std_list(
            many=kwargs.get("std_multipliers"),
            single=kwargs.get("std_mult"),
            default=self.default_std_mult,
        )
        parameter_sets = sorted(set((length, std_mult) for length in lengths for std_mult in std_multipliers))

        series = sliced[self.price_column]
        out = pd.DataFrame(index=sliced.index)
        for length, std_mult in parameter_sets:
            mid = series.rolling(window=length, min_periods=length).mean()
            std = series.rolling(window=length, min_periods=length).std(ddof=0)
            upper = mid + std_mult * std
            lower = mid - std_mult * std
            width = (upper - lower) / mid.abs().replace(0.0, pd.NA)

            out[make_column_name("bb", "mid", length, std_mult)] = mid
            out[make_column_name("bb", "upper", length, std_mult)] = upper
            out[make_column_name("bb", "lower", length, std_mult)] = lower
            out[make_column_name("bb", "width", length, std_mult)] = width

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


def _parse_std_list(*, many: object, single: object, default: float) -> list[float]:
    """Parse scalar or sequence standard deviation multiplier values."""

    values: list[float]
    if many is not None:
        if isinstance(many, Iterable) and not isinstance(many, (str, bytes)):
            try:
                values = [validate_positive_float("std_multipliers", float(item), strict=True) for item in many]
            except (TypeError, ValueError) as exc:
                raise IndicatorParameterError("Parameter 'std_multipliers' must be numeric.") from exc
        else:
            try:
                values = [validate_positive_float("std_multipliers", float(many), strict=True)]
            except (TypeError, ValueError) as exc:
                raise IndicatorParameterError("Parameter 'std_multipliers' must be numeric.") from exc
    elif single is not None:
        try:
            values = [validate_positive_float("std_mult", float(single), strict=True)]
        except (TypeError, ValueError) as exc:
            raise IndicatorParameterError("Parameter 'std_mult' must be numeric.") from exc
    else:
        values = [validate_positive_float("std_mult", default, strict=True)]

    return sorted(set(values))
