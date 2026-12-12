"""ทดสอบด้วยข้อมูลสังเคราะห์เท่านั้น (ไม่ใช่ข้อมูลตลาดจริง)"""
import numpy as np
import pandas as pd
import pytest

from conftest import make_bars, synthetic_ohlc
from costs import position_size, swap_charge
from engine import run_engine
from metrics import compute_metrics, evaluate_criteria
from strategies import STRATEGIES
from validation import monte_carlo

PARAMS = {"donchian_breakout": {"ema_filter_fast": 5, "ema_filter_slow": 15, "entry_n": 10, "exit_n": 5},
          "range_breakout": {"frame_n": 10, "ema_n": 20},
          "sma_stack": {"sma_periods": [60, 40, 20, 8, 4], "use_base_filter": True}}


# ---------- no look-ahead ----------
@pytest.mark.parametrize("name", [n for n in STRATEGIES if n != "pullback_in_trend"])  # B ทดสอบข้าม TF ใน test_strategies_bc.py
def test_signal_ไม่ขึ้นกับอนาคต(name):
    df = synthetic_ohlc()
    full = STRATEGIES[name](df, **PARAMS[name])
    assert (full != 0).sum() > 0, "ข้อมูลทดสอบต้องมี signal อย่างน้อยบางส่วน"
    for k in (100, 250, 400, 599):
        # 1) ตัดข้อมูลหลังแท่ง k ทิ้ง signal ต้องเท่าเดิม
        cut = STRATEGIES[name](df.iloc[: k + 1], **PARAMS[name])
        assert (cut.iloc[: k + 1].to_numpy() == full.iloc[: k + 1].to_numpy()).all()
        # 2) เปลี่ยนอนาคตเป็นค่าสุ่มแรง ๆ signal ถึงแท่ง k ต้องเท่าเดิม
        d2 = df.copy()
        d2.iloc[k + 1:, :] = d2.iloc[k + 1:, :] * 1.5 + 100
        alt = STRATEGIES[name](d2, **PARAMS[name])
        assert (alt.iloc[: k + 1].to_numpy() == full.iloc[: k + 1].to_numpy()).all()


def test_เข้าที่_open_แท่งถัดไป(cfg):
    rows = [(2000, 2001, 1999, 2000)] * 4
    df = make_bars(rows)
    df.iloc[2] = (2010, 2011, 2009, 2010)  # open แท่ง 2 ต่างจาก close แท่ง 1
    sig = pd.Series([0, 1, 0, 0], index=df.index)  # signal ที่แท่ง 1
    atr = pd.Series(2.0, index=df.index)
    t = run_engine(df, sig, cfg, atr)["trades"]
    assert len(t) == 1
    assert t.iloc[0]["entry_time"] == df.index[2]
    assert t.iloc[0]["entry"] == 2010  # open แท่ง 2 ไม่ใช่ close แท่ง 1


# ---------- SL ก่อน TP ----------
def test_ชนทั้ง_SL_และ_TP_ในแท่งเดียว_ถือ_SL(cfg):
    # entry 2000, atr 5 -> SL 1990, TP 2015 ; แท่ง 2 มี high 2020 และ low 1985
    rows = [(2000, 2001, 1999, 2000), (2000, 2001, 1999, 2000), (2000, 2020, 1985, 2000), (2000, 2001, 1999, 2000)]
    df = make_bars(rows)
    sig = pd.Series([0, 1, 0, 0], index=df.index)
    t = run_engine(df, sig, cfg, pd.Series(5.0, index=df.index))["trades"]
    assert t.iloc[0]["reason"] == "SL"
    assert t.iloc[0]["exit"] == 1990
    assert t.iloc[0]["r"] == pytest.approx(-1.0)


def test_ชนทั้งคู่_ฝั่ง_short(cfg):
    rows = [(2000, 2001, 1999, 2000), (2000, 2001, 1999, 2000), (2000, 2020, 1985, 2000), (2000, 2001, 1999, 2000)]
    df = make_bars(rows)
    sig = pd.Series([0, -1, 0, 0], index=df.index)
    t = run_engine(df, sig, cfg, pd.Series(5.0, index=df.index))["trades"]
    assert t.iloc[0]["reason"] == "SL" and t.iloc[0]["exit"] == 2010


def test_TP_อย่างเดียว_ได้_TP(cfg):
    rows = [(2000, 2001, 1999, 2000), (2000, 2001, 1999, 2000), (2000, 2016, 1995, 2010), (2000, 2001, 1999, 2000)]
    df = make_bars(rows)
    sig = pd.Series([0, 1, 0, 0], index=df.index)
    t = run_engine(df, sig, cfg, pd.Series(5.0, index=df.index))["trades"]
    assert t.iloc[0]["reason"] == "TP"
    assert t.iloc[0]["r"] == pytest.approx(1.5)  # TP 3 ATR / SL 2 ATR


def test_สเปรดและ_slippage_ทำให้_R_แย่ลง(cfg):
    cfg["costs"].update(spread=0.3, slippage=0.1)
    rows = [(2000, 2001, 1999, 2000), (2000, 2001, 1999, 2000), (2000, 2001, 1980, 2000), (2000, 2001, 1999, 2000)]
    df = make_bars(rows)
    t = run_engine(df, pd.Series([0, 1, 0, 0], index=df.index), cfg, pd.Series(5.0, index=df.index))["trades"]
    assert t.iloc[0]["entry"] == pytest.approx(2000.4)
    assert t.iloc[0]["r"] < -1.0


# ---------- position sizing ----------
def test_position_size_พื้นฐาน():
    # เสี่ยง 0.5% ของ 10000 = 50 ; SL 10 USD/oz ; 100 oz/lot -> 50/(10*100)=0.05
    assert position_size(10000, 0.5, 10, 100, 0.01, 0.01) == pytest.approx(0.05)


def test_position_size_ปัดลงเสมอ():
    # 50/(30*100)=0.01666 -> 0.01
    assert position_size(10000, 0.5, 30, 100, 0.01, 0.01) == pytest.approx(0.01)


def test_position_size_ทุนเล็ก_ต่ำกว่า_min_lot():
    assert position_size(1000, 0.5, 60, 100, 0.01, 0.01, "skip") == 0.0
    assert position_size(1000, 0.5, 60, 100, 0.01, 0.01, "min_lot") == pytest.approx(0.01)


def test_risk_จริงไม่เกินที่ตั้ง(cfg):
    rows = [(2000, 2001, 1999, 2000)] * 3 + [(2000, 2001, 1980, 2000)]
    df = make_bars(rows)
    res = run_engine(df, pd.Series([0, 1, 0, 0], index=df.index), cfg, pd.Series(7.0, index=df.index))
    t = res["trades"].iloc[0]
    assert t["risk_usd"] <= 10000 * 0.5 / 100 + 1e-9


def test_engine_ข้ามเทรดเมื่อ_lot_ต่ำกว่า_min(cfg):
    cfg["account"]["initial_capital"] = 1000
    rows = [(2000, 2001, 1999, 2000)] * 4
    df = make_bars(rows)
    res = run_engine(df, pd.Series([0, 1, 0, 0], index=df.index), cfg, pd.Series(30.0, index=df.index))
    assert len(res["trades"]) == 0 and res["skipped_min_lot"] == 1


# ---------- swap ----------
def test_swap_พุธ_x3():
    c = {"swap_long": -2.0, "swap_short": 1.0, "triple_swap_weekday": 2}
    assert swap_charge(1, 0.5, 1, c) == pytest.approx(-1.0)   # อังคาร x1
    assert swap_charge(1, 0.5, 2, c) == pytest.approx(-3.0)   # พุธ x3
    assert swap_charge(-1, 0.5, 2, c) == pytest.approx(1.5)   # short ได้ swap บวก
    c["triple_swap_weekday"] = None
    assert swap_charge(1, 0.5, 2, c) == pytest.approx(-1.0)


def test_swap_ในเอนจิน_ถือข้ามพุธ(cfg):
    # แท่ง: จ(0) อ(1) พ(2) พฤ(3) ศ(4) จ(5) ; signal แท่ง 0 -> เข้า open แท่ง 1 (อังคาร)
    # rollover หลังแท่ง 1(อ,x1) 2(พ,x3) 3(พฤ,x1) 4(ศ,x1) = 6 คืน ; แท่ง 5 เป็นแท่งสุดท้ายปิด EOD
    rows = [(2000, 2001, 1999, 2000)] * 6
    df = make_bars(rows)
    sig = pd.Series([1, 0, 0, 0, 0, 0], index=df.index)
    res = run_engine(df, sig, cfg, pd.Series(10.0, index=df.index))
    t = res["trades"].iloc[0]
    assert t["reason"] == "EOD" and t["bars"] == 5
    assert t["swap"] == pytest.approx(6 * -2.0 * t["lots"])
    assert t["pnl"] == pytest.approx(t["swap"])  # ราคาแบน spread/slip = 0


def test_swap_short_เป็นบวก(cfg):
    rows = [(2000, 2001, 1999, 2000)] * 4  # จ อ พ พฤ
    df = make_bars(rows)
    res = run_engine(df, pd.Series([-1, 0, 0, 0], index=df.index), cfg, pd.Series(10.0, index=df.index))
    t = res["trades"].iloc[0]
    assert t["swap"] == pytest.approx((1 + 3) * 1.0 * t["lots"])  # หลังแท่ง อ(1) และ พ(3)


def test_ปิดในแท่งเดียวกัน_ไม่คิด_swap(cfg):
    rows = [(2000, 2001, 1999, 2000), (2000, 2001, 1999, 2000), (2000, 2001, 1980, 2000), (2000, 2001, 1999, 2000)]
    df = make_bars(rows)
    t = run_engine(df, pd.Series([0, 1, 0, 0], index=df.index), cfg, pd.Series(5.0, index=df.index))["trades"]
    assert t.iloc[0]["swap"] == 0.0


# ---------- metrics / validation ----------
def test_เกณฑ์_ผ่านไม่ผ่าน(cfg):
    tr = pd.DataFrame({"r": [1.0, -1.0, 2.0], "pnl": [50.0, -50.0, 100.0]})
    m = compute_metrics(tr, 10000)
    res = {x["name"]: x["passed"] for x in evaluate_criteria(m, cfg["criteria"])}
    assert m["trades"] == 3 and m["expectancy_r"] == pytest.approx(2 / 3)
    assert m["profit_factor"] == pytest.approx(3.0)
    assert res["จำนวนเทรด"] is False  # < 100
    assert res["Expectancy (R/เทรด)"] is True
    assert res["Max drawdown (%)"] is True


def test_ไม่มีเทรด_ต้องไม่ผ่าน(cfg):
    m = compute_metrics(pd.DataFrame({"r": [], "pnl": []}), 10000)
    assert not any(x["passed"] for x in evaluate_criteria(m, cfg["criteria"]))


def test_monte_carlo_ทำซ้ำได้_และ_DD_ไม่ติดลบ(cfg):
    cfg["validation"] = {"monte_carlo": {"n_sims": 200, "seed": 7}}
    r = np.random.default_rng(0).normal(0.1, 1.2, 120)
    a, b = monte_carlo(r, cfg), monte_carlo(r, cfg)
    assert a == b and a["dd_p95"] >= a["dd_median"] >= 0
