from . import donchian_breakout, pullback_in_trend, range_breakout, sma_stack
from .indicators import atr, ema

STRATEGIES = {
    "donchian_breakout": donchian_breakout.generate,   # A
    "pullback_in_trend": pullback_in_trend.generate,   # B (H4 + D1)
    "range_breakout": range_breakout.generate,         # C
    "sma_stack": sma_stack.generate,                   # D
}

# กลยุทธ์ที่มีสัญญาณออก/ค่า risk ของตัวเอง (ไม่ใช้ risk.* ส่วนกลาง)
EXIT_SIGNALS = {"donchian_breakout": donchian_breakout.exit_signal, "sma_stack": sma_stack.exit_signal}
RISK_OVERRIDES = {"donchian_breakout": donchian_breakout.risk_overrides,
                  "pullback_in_trend": pullback_in_trend.risk_overrides,
                  "range_breakout": range_breakout.risk_overrides,
                  "sma_stack": sma_stack.risk_overrides}
# กลยุทธ์ที่กำหนด SL เป็นราคา (และระดับออกที่ตรึง) เอง: ฟังก์ชันคืน DataFrame คอลัมน์ sl[, xl]
LEVELS = {"pullback_in_trend": pullback_in_trend.levels, "range_breakout": range_breakout.levels}
# กลยุทธ์ที่รับข้อมูล D1 แยก (พารามิเตอร์ d1)
NEEDS_D1 = {"pullback_in_trend"}

__all__ = ["STRATEGIES", "EXIT_SIGNALS", "RISK_OVERRIDES", "LEVELS", "NEEDS_D1", "atr", "ema"]
