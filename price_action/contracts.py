"""Price action interface contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from app.pandas_compat import pd


class EventDetector(Protocol):
    """Detects one price-action event table."""

    def detect(self, frame: pd.DataFrame, asof_timestamp: datetime, **kwargs: object) -> pd.DataFrame:
        """Return event columns aligned with input frame index."""
