"""Market-state feature extraction for regime detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from app.pandas_compat import pd
from app.utils import parse_datetime
from regime.models import RegimeDetectionConfig


@dataclass(slots=True)
class MarketStateBuilder:
    """Build normalized market-state frame from unified feature table."""

    config: RegimeDetectionConfig = field(default_factory=RegimeDetectionConfig)

    def build(self, frame: pd.DataFrame, *, asof_timestamp: datetime) -> pd.DataFrame:
        """Return state frame with trend/volatility helper columns."""

        self.config.validate()
        timestamp_col = self.config.timestamp_column
        close_col = self.config.close_column
        required = [timestamp_col, close_col]
        missing = [column for column in required if column not in frame.columns]
        if missing:
            raise ValueError(f"Regime detection requires columns: {missing}")

        state = frame.copy()
        state[timestamp_col] = pd.to_datetime(state[timestamp_col], errors="raise", utc=True)
        asof = pd.Timestamp(parse_datetime(asof_timestamp, default_tz="UTC")).tz_convert("UTC")
        state = state.loc[state[timestamp_col] <= asof].copy()
        state.sort_values(timestamp_col, inplace=True)
        state.reset_index(drop=True, inplace=True)

        close = state[close_col].astype(float)
        atr, atr_source = self._resolve_atr_pct(state)
        bb_width, bb_source = self._resolve_bollinger_width(state)
        ema_fast, ema_fast_source = self._resolve_ema(state, candidates=self.config.ema_fast_candidates, fallback_span=12)
        ema_slow, ema_slow_source = self._resolve_ema(state, candidates=self.config.ema_slow_candidates, fallback_span=34)
        structure_bias, bias_source = self._resolve_structure_bias(state)

        slope_lookback = self.config.slope_lookback
        ema_slope = (ema_fast - ema_fast.shift(slope_lookback)) / ema_fast.shift(slope_lookback).abs().replace(0.0, pd.NA)
        trend_spread = (ema_fast - ema_slow) / close.abs().replace(0.0, pd.NA)
        realized_vol = close.pct_change().rolling(self.config.volatility_lookback, min_periods=2).std(ddof=0)

        composite_vol = 0.5 * atr.fillna(0.0) + 0.5 * bb_width.fillna(0.0)
        high_q = composite_vol.expanding(min_periods=self.config.volatility_lookback).quantile(self.config.high_vol_quantile)
        low_q = composite_vol.expanding(min_periods=self.config.volatility_lookback).quantile(self.config.low_vol_quantile)
        sq_q = bb_width.expanding(min_periods=self.config.volatility_lookback).quantile(self.config.squeeze_quantile)
        ex_q = bb_width.expanding(min_periods=self.config.volatility_lookback).quantile(self.config.expansion_quantile)

        state["atr_pct"] = atr
        state["bb_width"] = bb_width
        state["ema_fast"] = ema_fast
        state["ema_slow"] = ema_slow
        state["ema_slope"] = ema_slope
        state["trend_spread"] = trend_spread
        state["structure_bias"] = structure_bias
        state["realized_vol"] = realized_vol
        state["composite_vol"] = composite_vol
        state["high_vol_threshold"] = high_q
        state["low_vol_threshold"] = low_q
        state["squeeze_threshold"] = sq_q
        state["expansion_threshold"] = ex_q

        state["is_high_vol"] = (composite_vol >= high_q).fillna(False)
        state["is_low_vol"] = (composite_vol <= low_q).fillna(False)
        state["is_squeeze"] = ((bb_width <= sq_q) & (composite_vol <= low_q)).fillna(False)
        bb_width_delta = bb_width.diff(self.config.slope_lookback)
        state["is_expansion"] = ((bb_width >= ex_q) & (bb_width_delta > 0)).fillna(False)

        state.attrs["regime_input_columns"] = {
            "atr_source": atr_source,
            "bb_width_source": bb_source,
            "ema_fast_source": ema_fast_source,
            "ema_slow_source": ema_slow_source,
            "structure_bias_source": bias_source,
        }
        return state

    def _resolve_atr_pct(self, frame: pd.DataFrame) -> tuple[pd.Series, str]:
        """Resolve ATR percentage series from candidate columns or OHLC fallback."""

        close = frame[self.config.close_column].astype(float)
        for column in self.config.atr_column_candidates:
            if column in frame.columns:
                atr = frame[column].astype(float)
                return (atr / close.abs().replace(0.0, pd.NA)).fillna(0.0), column

        if self.config.high_column in frame.columns and self.config.low_column in frame.columns:
            high = frame[self.config.high_column].astype(float)
            low = frame[self.config.low_column].astype(float)
            tr = (high - low).abs()
            atr = tr.rolling(self.config.volatility_lookback, min_periods=2).mean()
            return (atr / close.abs().replace(0.0, pd.NA)).fillna(0.0), "fallback_true_range"

        return pd.Series(0.0, index=frame.index, dtype=float), "fallback_zero"

    def _resolve_bollinger_width(self, frame: pd.DataFrame) -> tuple[pd.Series, str]:
        """Resolve Bollinger width from available feature columns or fallback."""

        close = frame[self.config.close_column].astype(float)
        for column in self.config.bollinger_width_candidates:
            if column in frame.columns:
                return frame[column].astype(float).fillna(0.0).abs(), column

        rolling = close.rolling(window=20, min_periods=2)
        mid = rolling.mean()
        std = rolling.std(ddof=0)
        width = ((mid + 2.0 * std) - (mid - 2.0 * std)) / mid.abs().replace(0.0, pd.NA)
        return width.fillna(0.0).abs(), "fallback_bb_width"

    def _resolve_ema(self, frame: pd.DataFrame, *, candidates: tuple[str, ...], fallback_span: int) -> tuple[pd.Series, str]:
        """Resolve EMA series from feature columns or fallback compute."""

        for column in candidates:
            if column in frame.columns:
                return frame[column].astype(float), column
        close = frame[self.config.close_column].astype(float)
        computed = close.ewm(span=fallback_span, adjust=False, min_periods=max(2, fallback_span // 2)).mean()
        return computed, f"fallback_ema_{fallback_span}"

    def _resolve_structure_bias(self, frame: pd.DataFrame) -> tuple[pd.Series, str]:
        """Resolve structure-bias signal from feature columns."""

        for column in self.config.structure_bias_candidates:
            if column in frame.columns:
                return frame[column].astype(float).fillna(0.0), column
        return pd.Series(0.0, index=frame.index, dtype=float), "fallback_zero"
