"""Trend indicator implementations."""

from indicators.trend.ema import EMAIndicator
from indicators.trend.macd import MACDIndicator
from indicators.trend.sma import SMAIndicator
from indicators.trend.wma import WMAIndicator

__all__ = ["EMAIndicator", "SMAIndicator", "WMAIndicator", "MACDIndicator"]

