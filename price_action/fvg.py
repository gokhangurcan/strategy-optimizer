"""Fair Value Gap (FVG) detection.

Output column examples:
    - fvg_bull_mg_0_mr_0
    - fvg_bear_mg_0_mr_0
    - fvg_bull_gap_mg_0_mr_0
    - fvg_bear_gap_mg_0_mr_0
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from app.pandas_compat import pd
from price_action.models import (
    align_to_frame_index,
    frame_until_asof,
    make_column_name,
    parse_non_negative_float,
    require_columns,
)


@dataclass(slots=True)
class FairValueGapDetector:
    """Detect bullish and bearish three-candle fair value gaps."""

    timestamp_column: str = "timestamp"
    high_column: str = "high"
    low_column: str = "low"
    close_column: str = "close"
    default_min_gap: float = 0.0
    default_min_gap_ratio: float = 0.0

    def detect(self, frame: pd.DataFrame, asof_timestamp: datetime, **kwargs: object) -> pd.DataFrame:
        """Detect FVG events with configurable minimum gap filters."""

        require_columns(frame, [self.timestamp_column, self.high_column, self.low_column, self.close_column])
        sliced = frame_until_asof(
            frame,
            asof_timestamp=asof_timestamp,
            timestamp_column=self.timestamp_column,
        )
        min_gap = parse_non_negative_float("min_gap", kwargs.get("min_gap", self.default_min_gap))
        min_gap_ratio = parse_non_negative_float(
            "min_gap_ratio",
            kwargs.get("min_gap_ratio", self.default_min_gap_ratio),
        )

        high = sliced[self.high_column]
        low = sliced[self.low_column]
        close = sliced[self.close_column].abs().replace(0.0, pd.NA)

        bull_gap_size = (low - high.shift(2)).where(low > high.shift(2))
        bear_gap_size = (low.shift(2) - high).where(high < low.shift(2))

        bull_ratio = bull_gap_size / close
        bear_ratio = bear_gap_size / close

        bull_event = ((bull_gap_size >= min_gap) & (bull_ratio >= min_gap_ratio)).astype(float)
        bear_event = ((bear_gap_size >= min_gap) & (bear_ratio >= min_gap_ratio)).astype(float)

        bull_bottom = high.shift(2).where(bull_event == 1.0)
        bull_top = low.where(bull_event == 1.0)
        bear_top = low.shift(2).where(bear_event == 1.0)
        bear_bottom = high.where(bear_event == 1.0)

        suffix = ("mg", min_gap, "mr", min_gap_ratio)
        out = pd.DataFrame(
            {
                make_column_name("fvg", "bull", *suffix): bull_event,
                make_column_name("fvg", "bear", *suffix): bear_event,
                make_column_name("fvg", "bull", "gap", *suffix): bull_gap_size,
                make_column_name("fvg", "bear", "gap", *suffix): bear_gap_size,
                make_column_name("fvg", "bull", "top", *suffix): bull_top,
                make_column_name("fvg", "bull", "bottom", *suffix): bull_bottom,
                make_column_name("fvg", "bear", "top", *suffix): bear_top,
                make_column_name("fvg", "bear", "bottom", *suffix): bear_bottom,
            },
            index=sliced.index,
        )
        return align_to_frame_index(frame, out)

