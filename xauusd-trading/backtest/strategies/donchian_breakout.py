"""Donchian breakout: ปิดทะลุ high/low สูงสุด-ต่ำสุดของ N แท่งก่อนหน้า (ไม่รวมแท่งปัจจุบัน)"""
import pandas as pd


def generate(df: pd.DataFrame, lookback: int = 20, allow_short: bool = True) -> pd.Series:
    hh = df["high"].rolling(lookback).max().shift(1)
    ll = df["low"].rolling(lookback).min().shift(1)
    sig = pd.Series(0, index=df.index, dtype=int)
    sig[df["close"] > hh] = 1
    if allow_short:
        sig[df["close"] < ll] = -1
    return sig
