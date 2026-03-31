"""Indicator interface contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Protocol

from app.pandas_compat import pd


class IndicatorCalculator(Protocol):
    """Computes one indicator table (single or multi-parameter columns)."""

    def compute(self, frame: pd.DataFrame, asof_timestamp: datetime, **kwargs: object) -> pd.DataFrame:
        """Return indicator values aligned with input frame index."""
