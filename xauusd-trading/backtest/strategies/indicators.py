"""อินดิเคเตอร์แบบ causal: ค่าที่แท่ง i ใช้ข้อมูลถึงแท่ง i เท่านั้น"""
import pandas as pd


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Wilder ATR"""
    pc = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1
    ).max(axis=1)
    # แท่งแรกไม่มี prev close -> tr เป็น high-low (max ข้าม NaN) ซึ่งยอมรับได้
    return tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
