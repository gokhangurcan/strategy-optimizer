"""Moving Average Convergence Divergence (MACD) indicator.

Output column example:
    - macd_line_12_26_9
    - macd_signal_12_26_9
    - macd_hist_12_26_9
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
class MACDIndicator:
    """Compute MACD line/signal/histogram for one or many parameter sets."""

    timestamp_column: str = "timestamp"
    price_column: str = "close"
    default_fast: int = 12
    default_slow: int = 26
    default_signal: int = 9

    def compute(self, frame: pd.DataFrame, asof_timestamp: datetime, **kwargs: object) -> pd.DataFrame:
        """Compute MACD outputs with deterministic column naming."""

        require_columns(frame, [self.timestamp_column, self.price_column])
        sliced = frame_until_asof(
            frame,
            asof_timestamp=asof_timestamp,
            timestamp_column=self.timestamp_column,
        )
        parameter_sets = self._parameter_sets(kwargs)
        series = sliced[self.price_column]
        out = pd.DataFrame(index=sliced.index)

        for fast, slow, signal in parameter_sets:
            fast_ema = series.ewm(span=fast, adjust=False, min_periods=fast).mean()
            slow_ema = series.ewm(span=slow, adjust=False, min_periods=slow).mean()
            macd_line = fast_ema - slow_ema
            signal_line = macd_line.ewm(span=signal, adjust=False, min_periods=signal).mean()
            histogram = macd_line - signal_line

            out[make_column_name("macd", "line", fast, slow, signal)] = macd_line
            out[make_column_name("macd", "signal", fast, slow, signal)] = signal_line
            out[make_column_name("macd", "hist", fast, slow, signal)] = histogram

        return align_to_frame_index(frame, out)

    def _parameter_sets(self, kwargs: dict[str, object]) -> list[tuple[int, int, int]]:
        """Build validated MACD parameter combinations."""

        explicit_sets = kwargs.get("param_sets")
        sets: list[tuple[int, int, int]] = []

        if explicit_sets is not None:
            if not isinstance(explicit_sets, Iterable):
                raise IndicatorParameterError("Parameter 'param_sets' must be iterable.")
            for item in explicit_sets:
                if not isinstance(item, dict):
                    raise IndicatorParameterError("Each item in 'param_sets' must be a dict.")
                fast = _safe_int(item.get("fast", self.default_fast), key="fast")
                slow = _safe_int(item.get("slow", self.default_slow), key="slow")
                signal = _safe_int(item.get("signal", self.default_signal), key="signal")
                self._validate_triplet(fast, slow, signal)
                sets.append((fast, slow, signal))
        else:
            fasts = _parse_int_list(kwargs.get("fasts"), kwargs.get("fast"), self.default_fast)
            slows = _parse_int_list(kwargs.get("slows"), kwargs.get("slow"), self.default_slow)
            signals = _parse_int_list(kwargs.get("signals"), kwargs.get("signal"), self.default_signal)
            for fast in fasts:
                for slow in slows:
                    for signal in signals:
                        self._validate_triplet(fast, slow, signal)
                        sets.append((fast, slow, signal))

        unique = sorted(set(sets))
        if not unique:
            raise IndicatorParameterError("At least one MACD parameter set is required.")
        return unique

    @staticmethod
    def _validate_triplet(fast: int, slow: int, signal: int) -> None:
        """Validate one MACD parameter set."""

        if fast <= 0 or slow <= 0 or signal <= 0:
            raise IndicatorParameterError("MACD parameters fast/slow/signal must be > 0.")
        if fast >= slow:
            raise IndicatorParameterError("MACD requires fast < slow.")


def _parse_int_list(many: object, single: object, default: int) -> list[int]:
    """Parse scalar or sequence integer parameter."""

    if many is not None:
        if isinstance(many, (list, tuple, set)):
            values = [_safe_int(item, key="macd") for item in many]
        else:
            values = [_safe_int(many, key="macd")]
    elif single is not None:
        values = [_safe_int(single, key="macd")]
    else:
        values = [default]
    unique = sorted(set(values))
    for value in unique:
        if value <= 0:
            raise IndicatorParameterError("MACD parameters must be > 0.")
    return unique


def _safe_int(value: object, *, key: str) -> int:
    """Convert integer-like values and raise domain-specific error on failure."""

    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise IndicatorParameterError(f"Parameter '{key}' must be an integer.") from exc
