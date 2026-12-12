from . import ema_trend, donchian_breakout, pullback_in_trend, sma_stack
from .indicators import atr, ema

STRATEGIES = {
    "ema_trend": ema_trend.generate,
    "donchian_breakout": donchian_breakout.generate,
    "pullback_in_trend": pullback_in_trend.generate,
    "sma_stack": sma_stack.generate,
}

# กลยุทธ์ที่มีสัญญาณออก/ค่า risk ของตัวเอง (ไม่ใช้ risk.* ส่วนกลาง)
EXIT_SIGNALS = {"sma_stack": sma_stack.exit_signal}
RISK_OVERRIDES = {"sma_stack": sma_stack.risk_overrides}

__all__ = ["STRATEGIES", "EXIT_SIGNALS", "RISK_OVERRIDES", "atr", "ema"]
