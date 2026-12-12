"""กลยุทธ์ B: Pullback ในเทรนด์ (D1 กรอง, H4 เข้า) ตรงกับ docs/04 กลยุทธ์ B

df = แท่ง H4 (แท่งที่ให้สัญญาณ = แท่ง i, เข้าที่ open แท่ง i+1) ; d1 = แท่ง D1 (ถ้าไม่ให้ จะ resample จาก H4 เอง)
- ตัวกรอง D1 (Long): close D1 > EMA50 และ EMA50[i] > EMA50[i-slope_n]  ; Short กลับด้าน
- แท่งแตะโซน (Long): low <= EMA20(H4) และ close >= EMA50(H4) ; Short: high >= EMA20 และ close <= EMA50
- ยืนยัน (แท่ง i): แท่ง H4 ถัดจากแท่งแตะโซนปิดเหนือ high ของแท่งแตะโซน (Short: ปิดต่ำกว่า low)
- SL = low ต่ำสุด swing_n แท่ง H4 (รวมแท่ง i) - sl_atr_buffer x ATR(14) H4 ; Short: high สูงสุด + buffer
- TP = tp_r x R ; ออกด้วย SL/TP เท่านั้น
การจัดแนว D1 กับ H4 (ไม่ look-ahead): D1 แท่งที่เปิดเวลา t ปิดที่ t+1 วัน ; แท่ง H4 ที่ปิดเวลา T ใช้เฉพาะ D1
แท่งล่าสุดที่ close_time <= T (ไม่ใช้ D1 แท่งที่ยังไม่ปิด)
"""
import pandas as pd

from .indicators import atr as calc_atr, ema

H4_MINUTES = 240


def _daily(h4: pd.DataFrame) -> pd.DataFrame:
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    return h4.resample("D").agg(agg).dropna(subset=["open", "close"])


def d1_trend_flags(df: pd.DataFrame, d1, d1_ema: int, slope_n: int, bar_minutes: int = H4_MINUTES):
    """คืน (up, dn) Series บน index ของ df : ตัวกรอง D1 ล่าสุดที่ปิดแล้ว ณ เวลาปิดของแท่ง H4 นั้น"""
    d = _daily(df) if d1 is None else d1
    e = ema(d["close"], d1_ema)
    up_d = (d["close"] > e) & (e > e.shift(slope_n))
    dn_d = (d["close"] < e) & (e < e.shift(slope_n))
    # NaN (warm-up) เทียบแล้วเป็น False ; ดัชนีใหม่ = เวลาปิดของแท่ง D1
    flags = pd.DataFrame({"up": up_d.astype(bool), "dn": dn_d.astype(bool)})
    flags.index = d.index + pd.Timedelta(days=1)
    flags = flags.sort_index()
    h4_close = pd.DataFrame({"t": df.index + pd.Timedelta(minutes=bar_minutes)}, index=df.index)
    m = pd.merge_asof(h4_close, flags, left_on="t", right_index=True, direction="backward")
    m.index = df.index
    return m["up"].fillna(False).astype(bool), m["dn"].fillna(False).astype(bool)


def _build(df, d1, d1_ema, slope_n, h4_fast, h4_slow, swing_n, atr_period, sl_atr_buffer, bar_minutes):
    c, h, l = df["close"], df["high"], df["low"]
    f, s = ema(c, h4_fast), ema(c, h4_slow)
    up, dn = d1_trend_flags(df, d1, d1_ema, slope_n, bar_minutes)
    touch_l = (l <= f) & (c >= s)
    touch_s = (h >= f) & (c <= s)
    long_ = up & touch_l.shift(1, fill_value=False) & (c > h.shift(1))
    short_ = dn & touch_s.shift(1, fill_value=False) & (c < l.shift(1))
    a = calc_atr(df, atr_period)
    sl_long = l.rolling(swing_n, min_periods=swing_n).min() - sl_atr_buffer * a
    sl_short = h.rolling(swing_n, min_periods=swing_n).max() + sl_atr_buffer * a
    return long_, short_, sl_long, sl_short


def generate(df: pd.DataFrame, d1=None, d1_ema: int = 50, slope_n: int = 5, h4_fast: int = 20,
             h4_slow: int = 50, swing_n: int = 10, atr_period: int = 14, sl_atr_buffer: float = 0.5,
             allow_short: bool = True, bar_minutes: int = H4_MINUTES, **_ignored) -> pd.Series:
    long_, short_, sl_l, sl_s = _build(df, d1, d1_ema, slope_n, h4_fast, h4_slow, swing_n, atr_period,
                                       sl_atr_buffer, bar_minutes)
    sig = pd.Series(0, index=df.index, dtype=int)
    sig[long_ & sl_l.notna()] = 1
    if allow_short:
        sig[short_ & sl_s.notna()] = -1
    return sig


def levels(df: pd.DataFrame, d1=None, d1_ema: int = 50, slope_n: int = 5, h4_fast: int = 20,
           h4_slow: int = 50, swing_n: int = 10, atr_period: int = 14, sl_atr_buffer: float = 0.5,
           allow_short: bool = True, bar_minutes: int = H4_MINUTES, **_ignored) -> pd.DataFrame:
    """ราคา SL ที่แท่งสัญญาณ (ไม่มี xl: ออกด้วย SL/TP เท่านั้น)"""
    long_, short_, sl_l, sl_s = _build(df, d1, d1_ema, slope_n, h4_fast, h4_slow, swing_n, atr_period,
                                       sl_atr_buffer, bar_minutes)
    sl = sl_s.where(short_).where(~long_, sl_l)
    return pd.DataFrame({"sl": sl})


def risk_overrides(tp_r: float = 2.0, **_ignored) -> dict:
    return {"tp_r": tp_r, "tp_atr_mult": None}
