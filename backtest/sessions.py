"""Session parsing and bar-level filtering helpers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time
from zoneinfo import ZoneInfo

from app.pandas_compat import pd


@dataclass(slots=True, frozen=True)
class SessionWindow:
    """One daily tradable time window."""

    start: time
    end: time


@dataclass(slots=True, frozen=True)
class SessionSpec:
    """Parsed session definition with timezone context."""

    windows: tuple[SessionWindow, ...]
    timezone: str = "UTC"


def parse_session_spec(session: str | None, *, timezone: str = "UTC") -> SessionSpec | None:
    """Parse textual session expression into deterministic windows.

    Supported formats:
        - ``None`` or ``"all"``: no filtering
        - ``"09:30-16:00"``
        - ``"09:30-12:00,13:00-16:00"``
    """

    if session is None:
        return None
    raw = session.strip().lower()
    if raw in {"", "all", "24/7", "always"}:
        return None

    windows: list[SessionWindow] = []
    for token in raw.split(","):
        part = token.strip()
        if "-" not in part:
            raise ValueError(f"Invalid session token: {token!r}")
        start_str, end_str = [item.strip() for item in part.split("-", maxsplit=1)]
        start = _parse_hhmm(start_str)
        end = _parse_hhmm(end_str)
        windows.append(SessionWindow(start=start, end=end))

    if not windows:
        return None
    return SessionSpec(windows=tuple(windows), timezone=timezone)


def is_timestamp_in_session(timestamp: datetime, session_spec: SessionSpec | None) -> bool:
    """Return ``True`` when timestamp is tradable according to session spec."""

    if session_spec is None:
        return True

    localized = _ensure_tz(timestamp).astimezone(ZoneInfo(session_spec.timezone))
    current = localized.time()
    for window in session_spec.windows:
        if window.start <= window.end:
            if window.start <= current <= window.end:
                return True
        else:
            if current >= window.start or current <= window.end:
                return True
    return False


def build_session_mask(
    timestamps: pd.Series,
    *,
    session_spec: SessionSpec | None,
) -> pd.Series:
    """Build boolean session mask aligned with timestamp series."""

    if session_spec is None:
        return pd.Series([True] * len(timestamps), index=timestamps.index)

    values = [is_timestamp_in_session(ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts, session_spec) for ts in timestamps]
    return pd.Series(values, index=timestamps.index)


def _parse_hhmm(value: str) -> time:
    """Parse ``HH:MM`` formatted token into ``time`` object."""

    try:
        parsed = datetime.strptime(value, "%H:%M")
    except ValueError as exc:
        raise ValueError(f"Invalid session time format: {value!r}. Expected HH:MM.") from exc
    return parsed.time()


def _ensure_tz(timestamp: datetime) -> datetime:
    """Ensure timestamp is timezone-aware."""

    if timestamp.tzinfo is not None:
        return timestamp
    return timestamp.replace(tzinfo=ZoneInfo("UTC"))

