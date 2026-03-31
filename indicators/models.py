"""Indicator-layer shared models, exceptions, and utility helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable, Sequence

from app.constants import DEFAULT_TIMEZONE
from app.exceptions import FeatureLayerError
from app.pandas_compat import pd
from app.utils import parse_datetime


class IndicatorError(FeatureLayerError):
    """Base error for indicator-layer failures."""


class IndicatorParameterError(IndicatorError):
    """Raised when indicator parameters are invalid."""


class IndicatorInputError(IndicatorError):
    """Raised when input frame does not satisfy indicator requirements."""


@dataclass(slots=True)
class IndicatorSpec:
    """Configuration for one indicator computation request."""

    name: str
    params: dict[str, Any] = field(default_factory=dict)


def normalize_specs(requests: Sequence[str | IndicatorSpec]) -> list[IndicatorSpec]:
    """Normalize mixed indicator request list into IndicatorSpec objects."""

    specs: list[IndicatorSpec] = []
    for item in requests:
        if isinstance(item, IndicatorSpec):
            specs.append(item)
        else:
            specs.append(IndicatorSpec(name=item))
    return specs


def require_columns(frame: pd.DataFrame, columns: Iterable[str]) -> None:
    """Validate required columns existence."""

    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise IndicatorInputError(f"Missing required indicator input columns: {missing}")


def frame_until_asof(
    frame: pd.DataFrame,
    *,
    asof_timestamp: datetime,
    timestamp_column: str = "timestamp",
    default_tz: str = DEFAULT_TIMEZONE,
) -> pd.DataFrame:
    """Return frame slice up to and including `asof_timestamp` (no lookahead)."""

    require_columns(frame, [timestamp_column])
    ts = pd.to_datetime(frame[timestamp_column], errors="raise", utc=True)
    asof = parse_datetime(asof_timestamp, default_tz=default_tz)
    asof_utc = pd.Timestamp(asof).tz_convert("UTC")
    mask = ts <= asof_utc
    sliced = frame.loc[mask].copy()
    sliced[timestamp_column] = ts.loc[mask]
    return sliced


def align_to_frame_index(frame: pd.DataFrame, computed: pd.DataFrame) -> pd.DataFrame:
    """Align computed indicator table to original frame index with future rows as NaN."""

    out = pd.DataFrame(index=frame.index, columns=list(computed.columns), dtype=float)
    if len(computed) > 0:
        out.loc[computed.index, computed.columns] = computed.astype(float)
    return out


def parse_int_params(
    *,
    key: str,
    single: int | None,
    many: Sequence[int] | None,
    default: int,
    minimum: int = 1,
) -> list[int]:
    """Parse one-or-many positive integer parameters into deterministic list."""

    values: list[int] = []
    if many is not None:
        values.extend(_validate_int(value=value, key=key, minimum=minimum) for value in many)
        if single is not None:
            values.append(_validate_int(value=single, key=key, minimum=minimum))
    else:
        base = default if single is None else single
        values.append(_validate_int(value=base, key=key, minimum=minimum))
    return sorted(set(values))


def validate_positive_float(key: str, value: float, minimum: float = 0.0, strict: bool = True) -> float:
    """Validate positive float parameter."""

    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise IndicatorParameterError(f"Parameter '{key}' must be a number.")
    casted = float(value)
    if strict and casted <= minimum:
        raise IndicatorParameterError(f"Parameter '{key}' must be > {minimum}.")
    if not strict and casted < minimum:
        raise IndicatorParameterError(f"Parameter '{key}' must be >= {minimum}.")
    return casted


def make_column_name(indicator: str, *tokens: int | float | str) -> str:
    """Build deterministic indicator column name.

    Convention:
        <indicator>_<component(optional)>_<param1>_<param2>...
    """

    parts = [indicator.lower()]
    for token in tokens:
        parts.append(_tokenize(token))
    return "_".join(parts)


def _validate_int(*, value: int, key: str, minimum: int) -> int:
    """Validate one integer parameter."""

    if not isinstance(value, int) or isinstance(value, bool):
        raise IndicatorParameterError(f"Parameter '{key}' must be an integer.")
    if value < minimum:
        raise IndicatorParameterError(f"Parameter '{key}' must be >= {minimum}.")
    return value


def _tokenize(value: int | float | str) -> str:
    """Convert parameter token to a column-safe representation."""

    if isinstance(value, str):
        return value.lower()
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:g}".replace(".", "p").replace("-", "m")
    return str(value)

