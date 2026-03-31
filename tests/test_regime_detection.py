"""Regime detection smoke tests."""

from __future__ import annotations

from datetime import datetime, timezone
import unittest

from app.pandas_compat import pd
from regime import RegimeService


def _build_feature_frame() -> pd.DataFrame:
    """Create deterministic feature table fixture for regime tests."""

    ts = pd.date_range(start=datetime(2024, 1, 1, tzinfo=timezone.utc), periods=120, freq="h", tz="UTC")
    close = pd.Series(range(100, 220), dtype=float)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": close - 0.3,
            "high": close + 0.6,
            "low": close - 0.8,
            "close": close,
            "volume": 1000.0,
            "atr_14": 1.2,
            "bb_width_20_2": 0.018,
            "ema_12": close.ewm(span=12, adjust=False).mean(),
            "ema_34": close.ewm(span=34, adjust=False).mean(),
            "structure_bias_close_ps3": 1.0,
        }
    )


class RegimeDetectionSmokeTest(unittest.TestCase):
    """Basic contracts for regime detection layer."""

    def test_detect_historical_bundle(self) -> None:
        """Detector should produce bar labels, segments, and current summary."""

        frame = _build_feature_frame()
        service = RegimeService()
        result = service.detect_historical(frame=frame, asof_timestamp=frame["timestamp"].iloc[-1], segment_bars=24)

        self.assertEqual(len(result.bar_labels), len(frame))
        self.assertGreater(len(result.segment_labels), 0)
        self.assertIsNotNone(result.current_summary)
        assert result.current_summary is not None
        self.assertIn(result.current_summary.dominant_regime, {"bullish trend", "bearish trend", "range"})

    def test_detect_respects_asof_no_lookahead(self) -> None:
        """Bar labels should stop at asof timestamp."""

        frame = _build_feature_frame()
        asof = frame["timestamp"].iloc[79]
        service = RegimeService()
        labels = service.detect(frame=frame, asof_timestamp=asof)
        self.assertEqual(len(labels), 80)
        self.assertLessEqual(labels[-1].timestamp, asof.to_pydatetime())

    def test_compatibility_is_deterministic(self) -> None:
        """Compatibility mapping should be stable for same inputs."""

        frame = _build_feature_frame()
        service = RegimeService()
        labels = service.detect(frame=frame, asof_timestamp=frame["timestamp"].iloc[-1])
        strategy_scores = {
            "trend_continuation_001": 0.62,
            "mean_reversion_001": 0.59,
            "breakout_expansion_001": 0.60,
        }

        first = service.analyze_compatibility(
            strategy_scores=strategy_scores,
            labels=labels,
            asof_timestamp=frame["timestamp"].iloc[-1],
        )
        second = service.analyze_compatibility(
            strategy_scores=strategy_scores,
            labels=labels,
            asof_timestamp=frame["timestamp"].iloc[-1],
        )
        self.assertEqual(
            [(item.strategy_id, item.score, item.regime_type) for item in first],
            [(item.strategy_id, item.score, item.regime_type) for item in second],
        )


if __name__ == "__main__":
    unittest.main()
