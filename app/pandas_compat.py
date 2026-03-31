"""Compatibility helpers for optional pandas imports."""

from __future__ import annotations

from typing import Any

try:  # pragma: no cover - exercised implicitly when pandas is installed.
    import pandas as pd  # type: ignore
except Exception:  # pragma: no cover - fallback for lightweight environments.
    class _PandasFallback:
        """Fallback container to keep type hints import-safe."""

        DataFrame = Any
        Series = Any
        Timestamp = Any

    pd = _PandasFallback()  # type: ignore[assignment]

