"""Price action shared models, exceptions, and utility helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable, Sequence

from app.constants import DEFAULT_TIMEZONE
from app.exceptions import FeatureLayerError
from app.pandas_compat import pd
from app.utils import parse_datetime


class PriceActionError(FeatureLayerError):
    """Base error for price action layer."""


class PriceActionParameterError(PriceActionError):
    """Raised when price action parameters are invalid."""


class PriceActionInputError(PriceActionError):
    """Raised when input frame is invalid for price action detection."""


@dataclass(slots=True)
class PriceActionEventSpec:
    """Configuration for one price action event detector."""

    name: str
    params: dict[str, Any] = field(default_factory=dict)


def normalize_specs(requests: Sequence[str | PriceActionEventSpec]) -> list[PriceActionEventSpec]:
    """Normalize mixed request list into PriceActionEventSpec objects."""

    specs: list[PriceActionEventSpec] = []
    for item in requests:
        if isinstance(item, PriceActionEventSpec):
            specs.append(item)
        else:
            specs.append(PriceActionEventSpec(name=item))
    return specs


def require_columns(frame: pd.DataFrame, columns: Iterable[str]) -> None:
    """Ensure required columns are present."""

    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise PriceActionInputError(f"Missing required price action columns: {missing}")


def frame_until_asof(
    frame: pd.DataFrame,
    *,
    asof_timestamp: datetime,
    timestamp_column: str = "timestamp",
    default_tz: str = DEFAULT_TIMEZONE,
) -> pd.DataFrame:
    """Slice frame up to and including asof timestamp."""

    require_columns(frame, [timestamp_column])
    ts = pd.to_datetime(frame[timestamp_column], errors="raise", utc=True)
    asof = parse_datetime(asof_timestamp, default_tz=default_tz)
    asof_utc = pd.Timestamp(asof).tz_convert("UTC")
    mask = ts <= asof_utc
    sliced = frame.loc[mask].copy()
    sliced[timestamp_column] = ts.loc[mask]
    return sliced


def align_to_frame_index(frame: pd.DataFrame, computed: pd.DataFrame) -> pd.DataFrame:
    """Align computed event table to original frame index."""

    out = pd.DataFrame(index=frame.index, columns=list(computed.columns), dtype=float)
    if len(computed) > 0:
        out.loc[computed.index, computed.columns] = computed
    return out


def make_column_name(prefix: str, *tokens: int | float | str) -> str:
    """Build deterministic snake_case column names."""

    parts = [prefix.lower()]
    for token in tokens:
        parts.append(_tokenize(token))
    return "_".join(parts)


def parse_positive_int(name: str, value: object, minimum: int = 1) -> int:
    """Parse and validate one positive integer parameter."""

    try:
        casted = int(value)
    except (TypeError, ValueError) as exc:
        raise PriceActionParameterError(f"Parameter '{name}' must be an integer.") from exc
    if casted < minimum:
        raise PriceActionParameterError(f"Parameter '{name}' must be >= {minimum}.")
    return casted


def parse_non_negative_float(name: str, value: object) -> float:
    """Parse and validate one non-negative float parameter."""

    try:
        casted = float(value)
    except (TypeError, ValueError) as exc:
        raise PriceActionParameterError(f"Parameter '{name}' must be numeric.") from exc
    if casted < 0.0:
        raise PriceActionParameterError(f"Parameter '{name}' must be >= 0.")
    return casted


def _tokenize(value: int | float | str) -> str:
    """Convert token to a safe deterministic string."""

    if isinstance(value, str):
        return value.lower()
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:g}".replace(".", "p").replace("-", "m")
    return str(value)

