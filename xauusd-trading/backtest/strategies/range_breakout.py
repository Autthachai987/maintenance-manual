"""กลยุทธ์ C: Breakout จากกรอบ 20 แท่ง D1 ตรงกับ docs/04 กลยุทธ์ C

- กรอบ = high สูงสุด / low ต่ำสุดของ frame_n แท่ง D1 ก่อนแท่ง i (ไม่นับ i) ตรึงค่า ณ แท่งสัญญาณ
- Long : close > high กรอบ และ close > EMA(ema_n) ; Short กลับด้าน
- SL = กลางกรอบ ; TP = tp_r x R ; ออกเพิ่มเมื่อ close กลับเข้ากรอบที่ตรึง
  (long: close <= high กรอบ, short: close >= low กรอบ) ที่ open แท่งถัดไป
  ระดับที่ตรึงส่งให้ engine ผ่าน levels['xl'] (ค่าของแท่งสัญญาณ ไม่ใช่กรอบที่เลื่อนตามแท่งใหม่)"""
import pandas as pd

from .indicators import ema


def _frame(df, frame_n):
    hi = df["high"].rolling(frame_n, min_periods=frame_n).max().shift(1)
    lo = df["low"].rolling(frame_n, min_periods=frame_n).min().shift(1)
    return hi, lo


def _conds(df, frame_n, ema_n):
    c = df["close"]
    hi, lo = _frame(df, frame_n)
    e = ema(c, ema_n)
    return (c > hi) & (c > e), (c < lo) & (c < e), hi, lo


def generate(df: pd.DataFrame, frame_n: int = 20, ema_n: int = 50, allow_short: bool = True,
             **_ignored) -> pd.Series:
    long_, short_, _, _ = _conds(df, frame_n, ema_n)
    sig = pd.Series(0, index=df.index, dtype=int)
    sig[long_] = 1
    if allow_short:
        sig[short_] = -1
    return sig


def levels(df: pd.DataFrame, frame_n: int = 20, ema_n: int = 50, allow_short: bool = True,
           **_ignored) -> pd.DataFrame:
    long_, short_, hi, lo = _conds(df, frame_n, ema_n)
    if not allow_short:
        short_ = short_ & False
    mid = (hi + lo) / 2
    sl = mid.where(long_ | short_)
    xl = hi.where(long_, lo.where(short_))
    return pd.DataFrame({"sl": sl, "xl": xl})


def risk_overrides(tp_r: float = 1.5, **_ignored) -> dict:
    return {"tp_r": tp_r, "tp_atr_mult": None}
