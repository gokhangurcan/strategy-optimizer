"""Built-in strategy template definitions."""

from strategies.templates.breakout_expansion import build_template as breakout_expansion_template
from strategies.templates.hybrid import build_template as hybrid_template
from strategies.templates.liquidity_reversal import build_template as liquidity_reversal_template
from strategies.templates.mean_reversion import build_template as mean_reversion_template
from strategies.templates.trend_continuation import build_template as trend_continuation_template
from strategies.templates.trend_pullback import build_template as trend_pullback_template

__all__ = [
    "trend_continuation_template",
    "trend_pullback_template",
    "breakout_expansion_template",
    "liquidity_reversal_template",
    "mean_reversion_template",
    "hybrid_template",
]

