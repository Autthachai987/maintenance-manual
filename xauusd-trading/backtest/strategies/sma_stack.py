"""กลยุทธ์ D: sma_stack (สมมติฐานที่ต้อง backtest ยังไม่ได้ทดสอบกับ XAUUSD)

sma_periods = [base, slow, mid, signal, fast] = [1440, 720, 55, 21, 13] (จำนวนแท่ง ไม่ใช่วัน)
- Long : SMA13 ตัดขึ้นเหนือ SMA21 ที่แท่ง i, close>SMA55, SMA55>SMA720, (use_base_filter) SMA720>SMA1440
- Short: กลับด้าน
- ออก  : SMA13 ตัดสวนกลับ (exit_signal) หรือ SL = ATR x atr_mult ; tp_r=None -> ไม่มี TP
signal ที่แท่ง i ใช้ข้อมูลถึงแท่ง i ที่ปิดแล้ว ; engine เข้าที่ open แท่ง i+1
ช่วง warm-up (ก่อนมีข้อมูลครบ max(periods) แท่ง) ไม่มีสัญญาณ
ไม่เปิดไม้ซ้อน: engine ถือทีละ position และรับ signal เฉพาะตอนไม่มี position"""
import pandas as pd

DEFAULT_PERIODS = (1440, 720, 55, 21, 13)


def _names(sma_periods):
    base, slow, mid, signal, fast = (int(x) for x in sma_periods)
    return base, slow, mid, signal, fast


def _smas(df, sma_periods):
    base, slow, mid, signal, fast = _names(sma_periods)
    c = df["close"]
    r = lambda n: c.rolling(n, min_periods=n).mean()
    return r(base), r(slow), r(mid), r(signal), r(fast)


def warmup_bars(sma_periods=DEFAULT_PERIODS) -> int:
    return max(int(x) for x in sma_periods)


def _cross(df, sma_periods):
    _, _, _, s21, s13 = _smas(df, sma_periods)
    up = (s13.shift(1) <= s21.shift(1)) & (s13 > s21)
    dn = (s13.shift(1) >= s21.shift(1)) & (s13 < s21)
    return up.fillna(False), dn.fillna(False)  # NaN (warm-up) เทียบแล้วเป็น False อยู่แล้ว


def generate(df: pd.DataFrame, sma_periods=DEFAULT_PERIODS, use_base_filter: bool = True,
             allow_short: bool = True, **_ignored) -> pd.Series:
    s1440, s720, s55, _, _ = _smas(df, sma_periods)
    up, dn = _cross(df, sma_periods)
    c = df["close"]
    long_ok = up & (c > s55) & (s55 > s720)
    short_ok = dn & (c < s55) & (s55 < s720)
    if use_base_filter:
        long_ok &= s720 > s1440
        short_ok &= s720 < s1440
    sig = pd.Series(0, index=df.index, dtype=int)
    sig[long_ok] = 1
    if allow_short:
        sig[short_ok] = -1
    return sig


def exit_signal(df: pd.DataFrame, sma_periods=DEFAULT_PERIODS, **_ignored) -> pd.Series:
    """-1 = SMA13 ตัดลง (ปิด long), +1 = SMA13 ตัดขึ้น (ปิด short) ที่แท่งปิด i"""
    up, dn = _cross(df, sma_periods)
    ready = pd.Series(range(len(df)), index=df.index) >= warmup_bars(sma_periods) - 1
    up, dn = up & ready, dn & ready  # ช่วง warm-up ไม่มีสัญญาณทุกชนิด
    x = pd.Series(0, index=df.index, dtype=int)
    x[up] = 1
    x[dn] = -1
    return x


def risk_overrides(atr_mult: float = 2.0, tp_r=None, **_ignored) -> dict:
    """แปลง atr_mult/tp_r เป็น risk ของ engine (tp_r=None -> ไม่มี TP ; TP = tp_r x ระยะ SL)"""
    return {"sl_atr_mult": atr_mult, "tp_atr_mult": None if tp_r is None else tp_r * atr_mult}
