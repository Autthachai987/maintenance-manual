"""กลยุทธ์ A: Trend Following (EMA + Donchian บน D1) ตรงกับ docs/04 กลยุทธ์ A

- ตัวกรอง: Long เมื่อ EMA(ema_filter_fast) > EMA(ema_filter_slow) ; Short เมื่อ <  (ค่าตั้งต้น 50/200)
- เข้า : close ทะลุ high สูงสุดของ entry_n แท่งก่อนหน้า (shift 1, ไม่รวมแท่งปัจจุบัน) ; Short กลับด้าน
- ออก  : close ต่ำกว่า low ต่ำสุดของ exit_n แท่งก่อนหน้า (exit_signal) หรือ SL = ATR x atr_mult
- ไม่มี TP คงที่ (tp_r = None) ; ใช้กลไก exit_signal / risk_overrides เหมือน sma_stack
signal ที่แท่ง i ใช้ข้อมูลถึงแท่ง i ที่ปิดแล้ว ; engine เข้าที่ open แท่ง i+1
(ยังไม่ได้ทำ: เลื่อน SL ตาม Donchian 10 ซึ่งเป็นทางเลือกในเอกสาร)"""
import pandas as pd

from .indicators import ema


def generate(df: pd.DataFrame, ema_filter_fast: int = 50, ema_filter_slow: int = 200,
             entry_n: int = 20, exit_n: int = 10, allow_short: bool = True, **_ignored) -> pd.Series:
    c = df["close"]
    hh = df["high"].rolling(entry_n, min_periods=entry_n).max().shift(1)
    ll = df["low"].rolling(entry_n, min_periods=entry_n).min().shift(1)
    f, s = ema(c, ema_filter_fast), ema(c, ema_filter_slow)
    sig = pd.Series(0, index=df.index, dtype=int)
    sig[(f > s) & (c > hh)] = 1       # NaN เทียบแล้วเป็น False (warm-up ไม่มีสัญญาณ)
    if allow_short:
        sig[(f < s) & (c < ll)] = -1
    return sig


def exit_signal(df: pd.DataFrame, exit_n: int = 10, **_ignored) -> pd.Series:
    """-1 = close ต่ำกว่า Donchian-low exit_n แท่งก่อนหน้า (ปิด long), +1 = close สูงกว่า Donchian-high (ปิด short)"""
    c = df["close"]
    hi = df["high"].rolling(exit_n, min_periods=exit_n).max().shift(1)
    lo = df["low"].rolling(exit_n, min_periods=exit_n).min().shift(1)
    x = pd.Series(0, index=df.index, dtype=int)
    x[c > hi] = 1
    x[c < lo] = -1
    return x


def risk_overrides(atr_mult: float = 2.0, tp_r=None, **_ignored) -> dict:
    return {"sl_atr_mult": atr_mult, "tp_atr_mult": None if tp_r is None else tp_r * atr_mult}
