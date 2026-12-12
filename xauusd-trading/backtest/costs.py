"""ต้นทุน: สเปรด, slippage, swap และ position sizing"""
import math


def entry_price(side: int, open_bid: float, spread: float, slippage: float) -> float:
    """ข้อมูลเป็นราคา bid. long ซื้อที่ ask (+spread) + slip ; short ขายที่ bid - slip"""
    return open_bid + spread + slippage if side == 1 else open_bid - slippage


def swap_multiplier(weekday: int, triple_weekday) -> int:
    """จำนวนคืนที่คิด swap สำหรับ rollover ของวันนั้น (พุธ = 3 ถ้าตั้งไว้)"""
    return 3 if triple_weekday is not None and weekday == triple_weekday else 1


def swap_charge(side: int, lots: float, weekday: int, cfg_costs: dict) -> float:
    """คืนค่า USD ที่บวกเข้า pnl (ลบ = เสีย) สำหรับ 1 rollover"""
    rate = cfg_costs["swap_long"] if side == 1 else cfg_costs["swap_short"]
    return rate * lots * swap_multiplier(weekday, cfg_costs.get("triple_swap_weekday"))


def position_size(equity: float, risk_pct: float, sl_distance: float, oz_per_lot: float,
                  lot_step: float, min_lot: float, below_min_lot: str = "skip") -> float:
    """fixed fractional: lots = (equity*risk%) / (sl_distance * oz_per_lot) ปัดลงตาม lot_step
    คืน 0.0 ถ้าต่ำกว่า min_lot และโหมด skip"""
    if equity <= 0 or sl_distance <= 0:
        return 0.0
    raw = equity * risk_pct / 100.0 / (sl_distance * oz_per_lot)
    lots = math.floor(raw / lot_step + 1e-9) * lot_step
    lots = round(lots, 8)
    if lots < min_lot:
        return round(min_lot, 8) if below_min_lot == "min_lot" else 0.0
    return lots
