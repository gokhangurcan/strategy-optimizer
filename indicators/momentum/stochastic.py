"""Stochastic Oscillator indicator.

Output column example:
    - stoch_k_14_3_3
    - stoch_d_14_3_3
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
    require_columns,
)


@dataclass(slots=True)
class StochasticIndicator:
    """Compute stochastic %K and %D lines for one or many parameter sets."""

    timestamp_column: str = "timestamp"
    high_column: str = "high"
    low_column: str = "low"
    close_column: str = "close"
    default_k_period: int = 14
    default_d_period: int = 3
    default_smooth_k: int = 3

    def compute(self, frame: pd.DataFrame, asof_timestamp: datetime, **kwargs: object) -> pd.DataFrame:
        """Compute stochastic columns with deterministic naming."""

        require_columns(frame, [self.timestamp_column, self.high_column, self.low_column, self.close_column])
        sliced = frame_until_asof(
            frame,
            asof_timestamp=asof_timestamp,
            timestamp_column=self.timestamp_column,
        )
        parameter_sets = self._parameter_sets(kwargs)
        high = sliced[self.high_column]
        low = sliced[self.low_column]
        close = sliced[self.close_column]

        out = pd.DataFrame(index=sliced.index)
        for k_period, d_period, smooth_k in parameter_sets:
            lowest_low = low.rolling(window=k_period, min_periods=k_period).min()
            highest_high = high.rolling(window=k_period, min_periods=k_period).max()
            denominator = (highest_high - lowest_low).replace(0.0, pd.NA)
            raw_k = 100.0 * (close - lowest_low) / denominator
            k_line = raw_k.rolling(window=smooth_k, min_periods=smooth_k).mean()
            d_line = k_line.rolling(window=d_period, min_periods=d_period).mean()

            out[make_column_name("stoch", "k", k_period, d_period, smooth_k)] = k_line
            out[make_column_name("stoch", "d", k_period, d_period, smooth_k)] = d_line

        return align_to_frame_index(frame, out)

    def _parameter_sets(self, kwargs: dict[str, object]) -> list[tuple[int, int, int]]:
        """Build validated stochastic parameter combinations."""

        explicit_sets = kwargs.get("param_sets")
        sets: list[tuple[int, int, int]] = []

        if explicit_sets is not None:
            if not isinstance(explicit_sets, Iterable):
                raise IndicatorParameterError("Parameter 'param_sets' must be iterable.")
            for item in explicit_sets:
                if not isinstance(item, dict):
                    raise IndicatorParameterError("Each item in 'param_sets' must be a dict.")
                k_period = _safe_int(item.get("k_period", self.default_k_period), key="k_period")
                d_period = _safe_int(item.get("d_period", self.default_d_period), key="d_period")
                smooth_k = _safe_int(item.get("smooth_k", self.default_smooth_k), key="smooth_k")
                self._validate_triplet(k_period, d_period, smooth_k)
                sets.append((k_period, d_period, smooth_k))
        else:
            k_periods = _parse_int_list(kwargs.get("k_periods"), kwargs.get("k_period"), self.default_k_period)
            d_periods = _parse_int_list(kwargs.get("d_periods"), kwargs.get("d_period"), self.default_d_period)
            smooth_values = _parse_int_list(kwargs.get("smooth_ks"), kwargs.get("smooth_k"), self.default_smooth_k)
            for k_period in k_periods:
                for d_period in d_periods:
                    for smooth_k in smooth_values:
                        self._validate_triplet(k_period, d_period, smooth_k)
                        sets.append((k_period, d_period, smooth_k))

        unique = sorted(set(sets))
        if not unique:
            raise IndicatorParameterError("At least one stochastic parameter set is required.")
        return unique

    @staticmethod
    def _validate_triplet(k_period: int, d_period: int, smooth_k: int) -> None:
        """Validate one stochastic parameter set."""

        if k_period <= 0 or d_period <= 0 or smooth_k <= 0:
            raise IndicatorParameterError("Stochastic parameters k_period/d_period/smooth_k must be > 0.")


def _parse_int_list(many: object, single: object, default: int) -> list[int]:
    """Parse scalar or sequence integer parameter."""

    if many is not None:
        if isinstance(many, (list, tuple, set)):
            values = [_safe_int(item, key="period") for item in many]
        else:
            values = [_safe_int(many, key="period")]
    elif single is not None:
        values = [_safe_int(single, key="period")]
    else:
        values = [default]
    unique = sorted(set(values))
    for value in unique:
        if value <= 0:
            raise IndicatorParameterError("Stochastic parameters must be > 0.")
    return unique


def _safe_int(value: object, *, key: str) -> int:
    """Convert integer-like values and raise domain-specific error on failure."""

    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise IndicatorParameterError(f"Parameter '{key}' must be an integer.") from exc
