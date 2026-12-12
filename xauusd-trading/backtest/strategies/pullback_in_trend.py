"""Pullback ในเทรนด์: เทรนด์ขึ้น = EMA(trend_fast) > EMA(trend_slow)
เข้าซื้อเมื่อแท่งก่อนปิดต่ำกว่า EMA(pull) แล้วแท่งนี้ปิดกลับเหนือ EMA(pull) (ขายกลับด้านกัน)"""
import pandas as pd
from .indicators import ema


def generate(df: pd.DataFrame, pull: int = 20, trend_fast: int = 50, trend_slow: int = 200,
             allow_short: bool = True) -> pd.Series:
    c = df["close"]
    p, tf, ts = ema(c, pull), ema(c, trend_fast), ema(c, trend_slow)
    up = tf > ts
    dn = tf < ts
    long_ = up & (c.shift(1) < p.shift(1)) & (c > p)
    short_ = dn & (c.shift(1) > p.shift(1)) & (c < p)
    sig = pd.Series(0, index=df.index, dtype=int)
    sig[long_] = 1
    if allow_short:
        sig[short_] = -1
    return sig
