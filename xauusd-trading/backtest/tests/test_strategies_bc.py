"""ทดสอบกลยุทธ์ B (H4+D1) และ C (D1) ด้วยข้อมูลสังเคราะห์เท่านั้น (ไม่ใช่ข้อมูลตลาดจริง)"""
import numpy as np
import pandas as pd
import pytest

from conftest import make_bars
from engine import run_engine
from strategies import LEVELS, RISK_OVERRIDES, STRATEGIES
from strategies import pullback_in_trend as B
from strategies import range_breakout as C
from strategies.indicators import atr as calc_atr, ema
from validation import run_strategy

BP = dict(d1_ema=5, slope_n=2, h4_fast=5, h4_slow=10, swing_n=5, atr_period=5, sl_atr_buffer=0.5)


def h4_data(n_days=150, seed=3):
    rng = np.random.default_rng(seed)
    n = n_days * 6
    drift = np.sin(np.arange(n) / 150.0) * 0.8       # สลับเทรนด์ขึ้น/ลง
    close = 2000 + np.cumsum(drift + rng.normal(0, 3, n))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + rng.uniform(0, 2, n)
    low = np.minimum(open_, close) - rng.uniform(0, 2, n)
    idx = pd.date_range("2022-01-03", periods=n, freq="4h")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close}, index=idx)


def d1_of(h4):
    return h4.resample("D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()


def ref_b(h4, p):
    """อ้างอิงแบบวนทีละแท่ง: ใช้เฉพาะ D1 ที่ปิดแล้ว ณ เวลาปิดของแท่ง H4 (คำนวณ EMA ใหม่จากข้อมูลที่ตัดแล้ว)"""
    d1 = d1_of(h4)
    f, s = ema(h4["close"], p["h4_fast"]), ema(h4["close"], p["h4_slow"])
    a = calc_atr(h4, p["atr_period"])
    out, sls = {}, {}
    for i in range(1, len(h4)):
        T = h4.index[i] + pd.Timedelta(hours=4)
        closed = d1[d1.index + pd.Timedelta(days=1) <= T]
        if len(closed) < p["d1_ema"] + p["slope_n"]:
            continue
        e = ema(closed["close"], p["d1_ema"])
        up = closed["close"].iloc[-1] > e.iloc[-1] and e.iloc[-1] > e.iloc[-1 - p["slope_n"]]
        dn = closed["close"].iloc[-1] < e.iloc[-1] and e.iloc[-1] < e.iloc[-1 - p["slope_n"]]
        if i < p["swing_n"] or np.isnan(a.iloc[i]) or np.isnan(s.iloc[i - 1]):
            continue
        t, c = h4.iloc[i - 1], h4.iloc[i]
        if up and t["low"] <= f.iloc[i - 1] and t["close"] >= s.iloc[i - 1] and c["close"] > t["high"]:
            out[h4.index[i]] = 1
            sls[h4.index[i]] = h4["low"].iloc[i - p["swing_n"] + 1: i + 1].min() - p["sl_atr_buffer"] * a.iloc[i]
        elif dn and t["high"] >= f.iloc[i - 1] and t["close"] <= s.iloc[i - 1] and c["close"] < t["low"]:
            out[h4.index[i]] = -1
            sls[h4.index[i]] = h4["high"].iloc[i - p["swing_n"] + 1: i + 1].max() + p["sl_atr_buffer"] * a.iloc[i]
    return out, sls


def test_B_ตรงกับอ้างอิง_ตัวกรอง_โซน_ยืนยัน_SL():
    h4 = h4_data()
    sig = B.generate(h4, **BP)
    lv = B.levels(h4, **BP)
    exp, exp_sl = ref_b(h4, BP)
    got = sig[sig != 0]
    assert len(exp) > 5 and set(exp.values()) == {1, -1}, "ข้อมูลทดสอบต้องมีทั้ง long และ short"
    assert dict(got.items()) == exp
    for t, v in exp_sl.items():
        assert lv.loc[t, "sl"] == pytest.approx(v)
    assert lv["sl"].dropna().index.isin(got.index).all()


def test_B_D1_ภายนอกให้ผลเท่ากับ_resample():
    h4 = h4_data()
    assert (B.generate(h4, d1=d1_of(h4), **BP) == B.generate(h4, **BP)).all()


def test_B_short_ปิดได้():
    h4 = h4_data()
    assert (B.generate(h4, allow_short=False, **BP) == -1).sum() == 0


def test_B_no_lookahead_ข้าม_timeframe():
    h4 = h4_data()
    full = B.generate(h4, **BP)
    d1 = d1_of(h4)
    assert (full != 0).sum() > 5
    for k in range(200, 700, 37):  # รวมแท่ง H4 กลางวัน (D1 ของวันนั้นยังไม่ปิด)
        cut_h4 = h4.iloc[: k + 1]
        assert (B.generate(cut_h4, **BP).to_numpy() == full.iloc[: k + 1].to_numpy()).all()
        # เปลี่ยนอนาคต H4 (รวมส่วนที่เหลือของวันเดียวกัน -> D1 ที่ยังไม่ปิดเปลี่ยนไปด้วย)
        alt = h4.copy()
        alt.iloc[k + 1:] = alt.iloc[k + 1:] * 1.4 + 150
        assert (B.generate(alt, **BP).iloc[: k + 1].to_numpy() == full.iloc[: k + 1].to_numpy()).all()
        # D1 ภายนอก: เปลี่ยนแท่ง D1 ตั้งแต่วันของแท่ง k เป็นต้นไป (ยังไม่ปิด ณ เวลาปิดแท่ง k)
        t_close = h4.index[k] + pd.Timedelta(hours=4)
        d1_alt = d1.copy()
        mask = d1_alt.index + pd.Timedelta(days=1) > t_close
        d1_alt.loc[mask] = d1_alt.loc[mask] * 1.4 + 150
        a2 = B.generate(h4, d1=d1_alt, **BP)
        assert (a2.iloc[: k + 1].to_numpy() == B.generate(h4, d1=d1, **BP).iloc[: k + 1].to_numpy()).all()


def test_B_ไม่ใช้_D1_ที่ยังไม่ปิด():
    # ตัวกรองต้องใช้ D1 วันก่อนหน้า ไม่ใช่วันเดียวกันขณะยังไม่ปิด
    h4 = h4_data()
    up, _ = B.d1_trend_flags(h4, None, 5, 2)
    d1 = d1_of(h4)
    e = ema(d1["close"], 5)
    d_up = (d1["close"] > e) & (e > e.shift(2))
    t0 = pd.Timestamp("2022-03-10 08:00")  # กลางวัน
    prev_day = pd.Timestamp("2022-03-09")
    assert bool(up.loc[t0]) == bool(d_up.loc[prev_day])
    # แท่ง H4 ที่ปิดตรง 00:00 วันถัดไป (open 20:00) เห็น D1 ของวันนั้นที่ปิดพอดี
    assert bool(up.loc[pd.Timestamp("2022-03-10 20:00")]) == bool(d_up.loc[pd.Timestamp("2022-03-10")])


def _cfg(**risk):
    return {"account": {"initial_capital": 100000, "risk_pct": 0.5, "oz_per_lot": 100, "min_lot": 0.01,
                        "lot_step": 0.01, "below_min_lot": "skip"},
            "costs": {"spread": 0.0, "slippage": 0.0, "swap_long": 0, "swap_short": 0, "triple_swap_weekday": None},
            "risk": {"atr_period": 14, "sl_atr_mult": 2.0, "tp_atr_mult": None, **risk}}


def test_B_TP_2R_และ_SL_จาก_levels():
    rows = [(2000, 2001, 1999, 2000)] * 3 + [(2000, 2025, 1999, 2010), (2000, 2001, 1999, 2000)]
    df = make_bars(rows)
    sig = pd.Series([0, 1, 0, 0, 0], index=df.index)
    lv = pd.DataFrame({"sl": [np.nan, 1990.0, np.nan, np.nan, np.nan]}, index=df.index)
    cfg = _cfg(**RISK_OVERRIDES["pullback_in_trend"](tp_r=2.0))
    t = run_engine(df, sig, cfg, pd.Series(5.0, index=df.index), None, lv)["trades"].iloc[0]
    # เข้า open แท่ง 2 = 2000, SL 1990 (R=10) TP = 2020 -> high 2025 ชน TP
    assert t["sl"] == 1990 and t["tp"] == 2020 and t["reason"] == "TP" and t["r"] == pytest.approx(2.0)
    lv2 = pd.DataFrame({"sl": [np.nan, 1990.0, np.nan, np.nan, np.nan]}, index=df.index)
    rows2 = rows[:3] + [(2000, 2001, 1985, 2000), (2000, 2001, 1999, 2000)]
    t2 = run_engine(make_bars(rows2), sig, cfg, pd.Series(5.0, index=df.index), None, lv2)["trades"].iloc[0]
    assert t2["reason"] == "SL" and t2["r"] == pytest.approx(-1.0)


def test_B_ข้ามไม้เมื่อ_lot_ขั้นต่ำเกินเพดานความเสี่ยง():
    rows = [(2000, 2001, 1999, 2000)] * 4
    df = make_bars(rows)
    cfg = _cfg(tp_r=2.0)
    cfg["account"]["initial_capital"] = 1000      # เสี่ยง 5 USD ; SL 60 -> lot 0.0008 < 0.01
    lv = pd.DataFrame({"sl": [np.nan, 1940.0, np.nan, np.nan]}, index=df.index)
    res = run_engine(df, pd.Series([0, 1, 0, 0], index=df.index), cfg, pd.Series(5.0, index=df.index), None, lv)
    assert len(res["trades"]) == 0 and res["skipped_min_lot"] == 1


def test_levels_SL_ผิดฝั่ง_ถูกข้าม():
    rows = [(2000, 2001, 1999, 2000)] * 4
    df = make_bars(rows)
    lv = pd.DataFrame({"sl": [np.nan, 2010.0, np.nan, np.nan]}, index=df.index)  # long แต่ SL เหนือราคาเข้า
    res = run_engine(df, pd.Series([0, 1, 0, 0], index=df.index), _cfg(tp_r=2.0), pd.Series(5.0, index=df.index), None, lv)
    assert len(res["trades"]) == 0 and res["skipped_min_lot"] == 0


# ---------------- C ----------------
CP = dict(frame_n=4, ema_n=3)


def _c_bars():
    closes = [100, 101, 100, 102, 101, 110]   # แท่ง 5 ปิดทะลุ high กรอบ (high แท่ง 1..4 สูงสุด 103)
    return make_bars([(c, c + 1, c - 1, c) for c in closes])


def test_C_กรอบ_ไม่นับแท่ง_i_และ_ตัวกรอง_EMA_และ_SL_กลางกรอบ():
    df = _c_bars()
    sig, lv = C.generate(df, **CP), C.levels(df, **CP)
    assert sig.iloc[5] == 1 and (sig.iloc[:5] == 0).all()
    hi, lo = df["high"].iloc[1:5].max(), df["low"].iloc[1:5].min()
    assert hi == 103 and lo == 99                      # ไม่นับแท่ง 5 ที่ high 111
    assert lv["sl"].iloc[5] == pytest.approx((hi + lo) / 2) and lv["xl"].iloc[5] == hi
    # ตัวกรอง EMA: close ทะลุ high กรอบแต่ต่ำกว่า EMA -> ไม่เข้า
    cl = [100.0] * 25 + [50.0] * 10 + [55.0]  # ทะลุ high กรอบ (51) แต่ EMA20 ยังสูงกว่า ~68
    flt = make_bars([(c, c + 1, c - 1, c) for c in cl])
    assert C.generate(flt, frame_n=5, ema_n=20).iloc[-1] == 0
    assert C.generate(flt, frame_n=5, ema_n=2).iloc[-1] == 1  # ถ้า EMA ตามทัน (EMA2) จึงเข้าได้


def test_C_short_กลับด้าน():
    df = make_bars([(c, c + 1, c - 1, c) for c in [100, 99, 100, 98, 99, 90]])
    sig, lv = C.generate(df, **CP), C.levels(df, **CP)
    assert sig.iloc[5] == -1 and lv["xl"].iloc[5] == df["low"].iloc[1:5].min()
    assert (C.generate(df, allow_short=False, **CP) == 0).all()


def test_C_TP_1_5R_และ_SL_กลางกรอบ_ใน_engine():
    df = _c_bars()
    ext = pd.concat([df, make_bars([(110, 125, 109, 120)] * 2, start=df.index[-1] + pd.Timedelta(days=1))])
    cfg = _cfg(**RISK_OVERRIDES["range_breakout"](tp_r=1.5))
    t = run_engine(ext, C.generate(ext, **CP), cfg, pd.Series(1.0, index=ext.index), None, C.levels(ext, **CP))["trades"]
    t = t.iloc[0]
    assert t["entry"] == 110 and t["sl"] == 101      # กลางกรอบ (103+99)/2 = 101 ; R = 9
    assert t["tp"] == pytest.approx(110 + 1.5 * 9) and t["reason"] == "TP"


def test_C_ออกเมื่อ_close_กลับเข้ากรอบที่ตรึง_ที่_open_ถัดไป():
    rows = [(c, c + 1, c - 1, c) for c in [100, 101, 100, 102, 101, 110]]
    rows += [(110, 112, 108, 111), (111, 112, 104, 103), (104, 106, 103, 105), (105, 106, 104, 105)]
    df = make_bars(rows)  # แท่ง 7 ปิด 103 <= high กรอบที่ตรึง (103) -> ออกที่ open แท่ง 8 = 104
    cfg = _cfg(**RISK_OVERRIDES["range_breakout"](tp_r=5.0))
    cfg["risk"]["sl_atr_mult"] = 2.0
    res = run_engine(df, C.generate(df, **CP), cfg, pd.Series(1.0, index=df.index), None, C.levels(df, **CP))
    t = res["trades"].iloc[0]
    assert t["reason"] == "SIG" and t["exit_time"] == df.index[8] and t["exit"] == 104


def test_C_กรอบที่ตรึง_ไม่เลื่อนตามแท่งใหม่():
    # หลังเข้า กรอบ rolling จะสูงขึ้น (high 112) แต่ต้องเทียบกับกรอบตอนสัญญาณ (103)
    rows = [(c, c + 1, c - 1, c) for c in [100, 101, 100, 102, 101, 110]]
    rows += [(110, 112, 108, 111), (111, 112, 108, 109), (109, 110, 108, 109), (109, 110, 108, 109)]
    df = make_bars(rows)  # close 109 > 103 ไม่กลับเข้ากรอบ -> ต้องไม่ออก (แม้ <= rolling high 112)
    cfg = _cfg(**RISK_OVERRIDES["range_breakout"](tp_r=50.0))
    t = run_engine(df, C.generate(df, **CP), cfg, pd.Series(1.0, index=df.index), None, C.levels(df, **CP))["trades"].iloc[0]
    assert t["reason"] == "EOD"


def test_C_no_lookahead():
    from conftest import synthetic_ohlc
    df = synthetic_ohlc()
    p = dict(frame_n=10, ema_n=20)
    full_s, full_l = C.generate(df, **p), C.levels(df, **p)
    assert (full_s != 0).sum() > 5
    for k in (100, 250, 400, 599):
        assert (C.generate(df.iloc[: k + 1], **p).to_numpy() == full_s.iloc[: k + 1].to_numpy()).all()
        cl = C.levels(df.iloc[: k + 1], **p)
        pd.testing.assert_frame_equal(cl, full_l.iloc[: k + 1])
        alt = df.copy()
        alt.iloc[k + 1:] = alt.iloc[k + 1:] * 1.5 + 100
        pd.testing.assert_frame_equal(C.levels(alt, **p).iloc[: k + 1], full_l.iloc[: k + 1])


def test_ลงทะเบียน_และ_run_strategy_B_C():
    assert STRATEGIES["pullback_in_trend"] is B.generate and STRATEGIES["range_breakout"] is C.generate
    assert "pullback_in_trend" in LEVELS and "range_breakout" in LEVELS
    h4 = h4_data()
    cfg = _cfg()
    cfg["account"]["initial_capital"] = 10_000_000
    t = run_strategy(h4, "pullback_in_trend", {**BP, "tp_r": 2.0}, cfg, d1=d1_of(h4))["trades"]
    assert len(t) > 0 and set(t["reason"]) <= {"SL", "TP", "EOD"}
    t = run_strategy(d1_of(h4), "range_breakout", {"frame_n": 10, "ema_n": 20, "tp_r": 1.5}, cfg)["trades"]
    assert len(t) > 0
