from . import ema_trend, donchian_breakout, pullback_in_trend
from .indicators import atr, ema

STRATEGIES = {
    "ema_trend": ema_trend.generate,
    "donchian_breakout": donchian_breakout.generate,
    "pullback_in_trend": pullback_in_trend.generate,
}

__all__ = ["STRATEGIES", "atr", "ema"]
