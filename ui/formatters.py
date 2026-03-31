"""Formatting helpers for Streamlit dashboard presentation."""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

from app.pandas_compat import pd
from app.models import StrategyTableRow


def format_float(value: float | int | None, precision: int = 4) -> str:
    """Format numeric value with deterministic fallback."""

    if value is None:
        return "-"
    return f"{float(value):.{precision}f}"


def format_percent(value: float | int | None, precision: int = 2) -> str:
    """Format ratio as percentage text."""

    if value is None:
        return "-"
    return f"{float(value) * 100:.{precision}f}%"


def format_datetime(value: datetime | None) -> str:
    """Format datetime values as UTC-like ISO text."""

    if value is None:
        return "-"
    if value.tzinfo is None:
        return value.isoformat()
    return value.astimezone(timezone.utc).isoformat()


def format_elapsed(start: datetime | None, end: datetime | None = None) -> str:
    """Return elapsed duration string."""

    if start is None:
        return "-"
    finish = end or datetime.now(timezone.utc)
    delta = finish - start
    total = int(max(0, delta.total_seconds()))
    hours, rem = divmod(total, 3600)
    minutes, seconds = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def strategy_rows_to_dataframe(rows: list[StrategyTableRow]) -> pd.DataFrame:
    """Convert strategy table rows to pandas dataframe."""

    payload = []
    for row in rows:
        item = asdict(row)
        item["last_updated"] = format_datetime(row.last_updated)
        payload.append(item)
    if hasattr(pd, "DataFrame"):
        return pd.DataFrame(payload)
    return payload  # type: ignore[return-value]


def dict_to_records(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert dictionary to list-of-records table representation."""

    return [
        {"field": str(key), "value": value}
        for key, value in sorted(payload.items(), key=lambda item: item[0])
    ]
