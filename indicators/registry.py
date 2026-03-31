"""Registry for indicator calculators and default implementations."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from app.pandas_compat import pd
from indicators.contracts import IndicatorCalculator
from indicators.models import IndicatorInputError, IndicatorSpec
from indicators.momentum.cci import CCIIndicator
from indicators.momentum.rsi import RSIIndicator
from indicators.momentum.stochastic import StochasticIndicator
from indicators.trend.ema import EMAIndicator
from indicators.trend.macd import MACDIndicator
from indicators.trend.sma import SMAIndicator
from indicators.trend.wma import WMAIndicator
from indicators.volatility.atr import ATRIndicator
from indicators.volatility.bollinger import BollingerBandsIndicator
from indicators.volatility.donchian import DonchianChannelIndicator


@dataclass(slots=True)
class IndicatorRegistry:
    """Named registry of indicator calculators."""

    register_defaults: bool = True
    _calculators: dict[str, IndicatorCalculator] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Optionally register built-in indicator implementations."""

        if self.register_defaults:
            self._register_builtin_indicators()

    def register(self, name: str, calculator: IndicatorCalculator) -> None:
        """Register one indicator implementation under a unique name."""

        key = name.lower()
        if key in self._calculators:
            raise IndicatorInputError(f"Indicator '{key}' is already registered.")
        self._calculators[key] = calculator

    def get(self, name: str) -> IndicatorCalculator:
        """Fetch one indicator calculator by name."""

        key = name.lower()
        if key not in self._calculators:
            raise IndicatorInputError(f"Indicator '{key}' is not registered.")
        return self._calculators[key]

    def compute(self, spec: IndicatorSpec, frame: pd.DataFrame, asof_timestamp: datetime) -> pd.DataFrame:
        """Compute one indicator based on IndicatorSpec."""

        calculator = self.get(spec.name)
        return calculator.compute(frame=frame, asof_timestamp=asof_timestamp, **spec.params)

    def list_names(self) -> list[str]:
        """Return registered indicator names in sorted order."""

        return sorted(self._calculators.keys())

    def _register_builtin_indicators(self) -> None:
        """Register all built-in indicators."""

        self._calculators.clear()
        ema = EMAIndicator()
        sma = SMAIndicator()
        wma = WMAIndicator()
        macd = MACDIndicator()
        atr = ATRIndicator()
        bollinger = BollingerBandsIndicator()
        donchian = DonchianChannelIndicator()
        rsi = RSIIndicator()
        stochastic = StochasticIndicator()
        cci = CCIIndicator()

        self.register("ema", ema)
        self.register("sma", sma)
        self.register("wma", wma)
        self.register("macd", macd)
        self.register("atr", atr)
        self.register("bollinger", bollinger)
        self.register("bollinger_bands", bollinger)
        self.register("donchian", donchian)
        self.register("donchian_channel", donchian)
        self.register("rsi", rsi)
        self.register("stochastic", stochastic)
        self.register("stochastic_oscillator", stochastic)
        self.register("cci", cci)
