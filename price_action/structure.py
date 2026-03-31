"""Market structure labeling: HH/HL/LH/LL, BOS, and CHoCH.

Output column examples:
    - hh_ps3, hl_ps3, lh_ps3, ll_ps3
    - bos_bull_close_ps3, bos_bear_close_ps3
    - choch_bull_close_ps3, choch_bear_close_ps3
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable

from app.pandas_compat import pd
from price_action.models import (
    PriceActionParameterError,
    align_to_frame_index,
    frame_until_asof,
    make_column_name,
    parse_non_negative_float,
    parse_positive_int,
    require_columns,
)
from price_action.swings import SwingDetector


@dataclass(slots=True)
class StructureDetector:
    """Detect structural labels and break events from confirmed swings."""

    timestamp_column: str = "timestamp"
    high_column: str = "high"
    low_column: str = "low"
    close_column: str = "close"
    default_pivot_strength: int = 3
    default_break_mode: str = "close"
    default_break_tolerance: float = 0.0
    swing_detector: SwingDetector = field(default_factory=SwingDetector)

    def detect(self, frame: pd.DataFrame, asof_timestamp: datetime, **kwargs: object) -> pd.DataFrame:
        """Detect structure events for one or many pivot strengths."""

        require_columns(frame, [self.timestamp_column, self.high_column, self.low_column, self.close_column])
        sliced = frame_until_asof(
            frame,
            asof_timestamp=asof_timestamp,
            timestamp_column=self.timestamp_column,
        )
        strengths = self._parse_strengths(kwargs)
        break_mode = self._parse_break_mode(kwargs.get("break_mode", self.default_break_mode))
        break_tolerance = parse_non_negative_float(
            "break_tolerance",
            kwargs.get("break_tolerance", self.default_break_tolerance),
        )

        out = pd.DataFrame(index=sliced.index)
        for strength in strengths:
            swings = self.swing_detector.detect(
                frame=sliced,
                asof_timestamp=asof_timestamp,
                pivot_strength=strength,
            )
            out = pd.concat(
                [
                    out,
                    self._structure_for_strength(
                        sliced=sliced,
                        swings=swings,
                        strength=strength,
                        break_mode=break_mode,
                        break_tolerance=break_tolerance,
                    ),
                ],
                axis=1,
            )

        return align_to_frame_index(frame, out)

    def _structure_for_strength(
        self,
        *,
        sliced: pd.DataFrame,
        swings: pd.DataFrame,
        strength: int,
        break_mode: str,
        break_tolerance: float,
    ) -> pd.DataFrame:
        """Build structure columns for one pivot strength."""

        suffix = f"ps{strength}"
        sh_col = make_column_name("swing", "high", suffix)
        sl_col = make_column_name("swing", "low", suffix)
        sh_level_col = make_column_name("swing", "high", "level", suffix)
        sl_level_col = make_column_name("swing", "low", "level", suffix)

        hh = pd.Series(0.0, index=sliced.index, dtype=float)
        hl = pd.Series(0.0, index=sliced.index, dtype=float)
        lh = pd.Series(0.0, index=sliced.index, dtype=float)
        ll = pd.Series(0.0, index=sliced.index, dtype=float)

        bos_bull = pd.Series(0.0, index=sliced.index, dtype=float)
        bos_bear = pd.Series(0.0, index=sliced.index, dtype=float)
        choch_bull = pd.Series(0.0, index=sliced.index, dtype=float)
        choch_bear = pd.Series(0.0, index=sliced.index, dtype=float)

        ref_high_series = pd.Series(float("nan"), index=sliced.index, dtype=float)
        ref_low_series = pd.Series(float("nan"), index=sliced.index, dtype=float)

        last_swing_high: float | None = None
        last_swing_low: float | None = None
        high_broken = False
        low_broken = False
        trend_state = 0  # -1 bearish, 0 neutral, 1 bullish

        for idx in sliced.index:
            if swings.loc[idx, sh_col] == 1.0 and not pd.isna(swings.loc[idx, sh_level_col]):
                current_high = float(swings.loc[idx, sh_level_col])
                if last_swing_high is not None:
                    if current_high > last_swing_high:
                        hh.loc[idx] = 1.0
                        if trend_state == 0:
                            trend_state = 1
                    elif current_high < last_swing_high:
                        lh.loc[idx] = 1.0
                        if trend_state == 0:
                            trend_state = -1
                last_swing_high = current_high
                high_broken = False

            if swings.loc[idx, sl_col] == 1.0 and not pd.isna(swings.loc[idx, sl_level_col]):
                current_low = float(swings.loc[idx, sl_level_col])
                if last_swing_low is not None:
                    if current_low > last_swing_low:
                        hl.loc[idx] = 1.0
                        if trend_state == 0:
                            trend_state = 1
                    elif current_low < last_swing_low:
                        ll.loc[idx] = 1.0
                        if trend_state == 0:
                            trend_state = -1
                last_swing_low = current_low
                low_broken = False

            if last_swing_high is not None:
                ref_high_series.loc[idx] = last_swing_high
            if last_swing_low is not None:
                ref_low_series.loc[idx] = last_swing_low

            if break_mode == "close":
                bull_break_price = float(sliced.loc[idx, self.close_column])
                bear_break_price = float(sliced.loc[idx, self.close_column])
            else:  # wick
                bull_break_price = float(sliced.loc[idx, self.high_column])
                bear_break_price = float(sliced.loc[idx, self.low_column])

            if last_swing_high is not None and not high_broken:
                if bull_break_price > last_swing_high * (1.0 + break_tolerance):
                    if trend_state == -1:
                        choch_bull.loc[idx] = 1.0
                    else:
                        bos_bull.loc[idx] = 1.0
                    trend_state = 1
                    high_broken = True

            if last_swing_low is not None and not low_broken:
                if bear_break_price < last_swing_low * (1.0 - break_tolerance):
                    if trend_state == 1:
                        choch_bear.loc[idx] = 1.0
                    else:
                        bos_bear.loc[idx] = 1.0
                    trend_state = -1
                    low_broken = True

        mode_token = break_mode.lower()
        return pd.DataFrame(
            {
                make_column_name("hh", suffix): hh,
                make_column_name("hl", suffix): hl,
                make_column_name("lh", suffix): lh,
                make_column_name("ll", suffix): ll,
                make_column_name("bos", "bull", mode_token, suffix): bos_bull,
                make_column_name("bos", "bear", mode_token, suffix): bos_bear,
                make_column_name("choch", "bull", mode_token, suffix): choch_bull,
                make_column_name("choch", "bear", mode_token, suffix): choch_bear,
                make_column_name("structure", "ref", "high", suffix): ref_high_series,
                make_column_name("structure", "ref", "low", suffix): ref_low_series,
            },
            index=sliced.index,
        )

    def _parse_strengths(self, kwargs: dict[str, object]) -> list[int]:
        """Parse pivot strengths with aliases."""

        many = kwargs.get("pivot_strengths")
        single = kwargs.get("pivot_strength")
        lookback = kwargs.get("lookback")
        values: list[int] = []

        if many is not None:
            values.extend(_coerce_int_sequence(many, key="pivot_strengths"))
        if single is not None:
            values.append(parse_positive_int("pivot_strength", single))
        elif lookback is not None:
            values.append(parse_positive_int("lookback", lookback))
        elif not values:
            values.append(self.default_pivot_strength)
        return sorted(set(values))

    def _parse_break_mode(self, value: object) -> str:
        """Validate break mode option."""

        if not isinstance(value, str):
            raise PriceActionParameterError("Parameter 'break_mode' must be a string.")
        mode = value.lower().strip()
        if mode not in {"close", "wick"}:
            raise PriceActionParameterError("Parameter 'break_mode' must be either 'close' or 'wick'.")
        return mode


def _coerce_int_sequence(value: object, *, key: str) -> list[int]:
    """Convert value into list of positive integers."""

    if isinstance(value, Iterable) and not isinstance(value, (str, bytes)):
        return [parse_positive_int(key, item) for item in value]
    return [parse_positive_int(key, value)]
