"""EMA cross: ซื้อเมื่อ fast ตัดขึ้นเหนือ slow ที่แท่งปิด, ขายเมื่อตัดลง
signal ที่แท่ง i = ตัดสินจากราคาปิดแท่ง i; engine เข้าที่ open แท่ง i+1"""
import pandas as pd
from .indicators import ema


def generate(df: pd.DataFrame, fast: int = 20, slow: int = 50, allow_short: bool = True) -> pd.Series:
    f, s = ema(df["close"], fast), ema(df["close"], slow)
    up = (f > s) & (f.shift(1) <= s.shift(1))
    dn = (f < s) & (f.shift(1) >= s.shift(1))
    sig = pd.Series(0, index=df.index, dtype=int)
    sig[up] = 1
    if allow_short:
        sig[dn] = -1
    return sig
