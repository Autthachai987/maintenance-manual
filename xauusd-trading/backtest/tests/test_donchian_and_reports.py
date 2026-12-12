"""ทดสอบกลยุทธ์ A (donchian_breakout) และรายงาน/เกณฑ์ ด้วยข้อมูลสังเคราะห์เท่านั้น"""
import numpy as np
import pandas as pd
import pytest

from conftest import make_bars, synthetic_ohlc
from metrics import compute_metrics, evaluate_criteria, format_report
from strategies import EXIT_SIGNALS, RISK_OVERRIDES, STRATEGIES
from strategies.donchian_breakout import exit_signal, generate
from validation import run_strategy, walk_forward

P = dict(ema_filter_fast=3, ema_filter_slow=6, entry_n=4, exit_n=2)


def _bars(closes):
    return make_bars([(c, c + 1, c - 1, c) for c in closes])


def test_ลงทะเบียนเป็นกลยุทธ์_A_และไม่มี_ema_trend():
    assert STRATEGIES["donchian_breakout"] is generate
    assert "donchian_breakout" in EXIT_SIGNALS and "donchian_breakout" in RISK_OVERRIDES
    assert "ema_trend" not in STRATEGIES
    assert RISK_OVERRIDES["donchian_breakout"](atr_mult=2.5) == {"sl_atr_mult": 2.5, "tp_atr_mult": None}


def test_ตัวกรอง_EMA_และทะลุ_Donchian():
    up = _bars([100] * 8 + [101, 102, 103, 104, 110])       # เทรนด์ขึ้น + ทะลุ high 4 แท่งก่อนหน้า
    sig = generate(up, **P)
    assert sig.iloc[-1] == 1 and (sig == -1).sum() == 0
    # ตัวกรองสวน: เทรนด์ลง (EMA fast < slow) แต่ราคาปิดทะลุขึ้น -> ต้องไม่เข้า long
    dn = _bars([200 - 5 * i for i in range(12)] + [150])
    d = generate(dn, **P)
    assert d.iloc[-1] == 0
    # short กลับด้าน และปิด allow_short ได้
    dn2 = _bars([200 - 5 * i for i in range(12)])
    assert (generate(dn2, **P) == -1).any()
    assert (generate(dn2, allow_short=False, **P) == 0).all()


def test_ออกด้วย_Donchian_exit():
    df = _bars([100, 101, 102, 103, 104, 105, 99])  # แท่งสุดท้ายหลุด low 2 แท่งก่อนหน้า
    x = exit_signal(df, exit_n=2)
    assert x.iloc[-1] == -1 and (x.iloc[:2] == 0).all()
    # ใน engine: long ถูกปิดด้วย SIG ที่ open แท่งถัดไป
    from engine import run_engine
    cfg = {"account": {"initial_capital": 10000, "risk_pct": 0.5, "oz_per_lot": 100, "min_lot": 0.01,
                       "lot_step": 0.01, "below_min_lot": "skip"},
           "costs": {"spread": 0.0, "slippage": 0.0, "swap_long": 0, "swap_short": 0, "triple_swap_weekday": None},
           "risk": {"atr_period": 14, "sl_atr_mult": 50.0, "tp_atr_mult": None}}
    closes = [100, 101, 102, 103, 104, 105, 99, 98, 98]
    bars = _bars(closes)
    sig = pd.Series([0, 1] + [0] * 7, index=bars.index)
    res = run_engine(bars, sig, cfg, pd.Series(1.0, index=bars.index), exit_signal(bars, exit_n=2))
    t = res["trades"].iloc[0]
    assert t["reason"] == "SIG" and t["exit_time"] == bars.index[7]


def test_run_strategy_ไม่มี_TP():
    df = synthetic_ohlc()
    cfg = {"account": {"initial_capital": 100000, "risk_pct": 0.5, "oz_per_lot": 100, "min_lot": 0.01,
                       "lot_step": 0.01, "below_min_lot": "skip"},
           "costs": {"spread": 0.0, "slippage": 0.0, "swap_long": 0, "swap_short": 0, "triple_swap_weekday": None},
           "risk": {"atr_period": 14, "sl_atr_mult": 9.0, "tp_atr_mult": 3.0}}
    t = run_strategy(df, "donchian_breakout", {**P, "atr_mult": 2.0, "tp_r": None}, cfg)["trades"]
    assert len(t) > 0 and (t["reason"] != "TP").all() and np.isinf(t["tp"]).all()


def test_donchian_ไม่_look_ahead():
    df = synthetic_ohlc()
    for fn in (generate, exit_signal):
        full = fn(df, **P)
        for k in (100, 300, 500):
            assert (fn(df.iloc[: k + 1], **P).to_numpy() == full.iloc[: k + 1].to_numpy()).all()
            d2 = df.copy()
            d2.iloc[k + 1:] = d2.iloc[k + 1:] * 1.5 + 100
            assert (fn(d2, **P).iloc[: k + 1].to_numpy() == full.iloc[: k + 1].to_numpy()).all()


# ---------- metrics ----------
def test_DD_สองระดับ(cfg):
    def dd(pct):
        return {"trades": 200, "max_dd_pct": pct, "expectancy_r": 0.1}
    r = {p: {x["name"]: x for x in evaluate_criteria(dd(p), cfg["criteria"])}["Max drawdown (%)"] for p in (10, 17, 25)}
    assert r[10]["passed"] and not r[10]["warn"]
    assert r[17]["passed"] and r[17]["warn"]
    assert not r[25]["passed"]


def test_เทรดน้อยกว่า_100_แจ้งไม่น่าเชื่อถือ(cfg):
    m = compute_metrics(pd.DataFrame({"r": [1.0, -1.0], "pnl": [10.0, -10.0]}), 1000)
    out = format_report("x", m, cfg["criteria"])
    assert "ไม่น่าเชื่อถือทางสถิติ ไม่ลดเกณฑ์" in out


def test_ข้ามเกิน_50เปอร์เซ็นต์_ไม่ผ่านข้อมูลไม่พอ(cfg):
    tr = pd.DataFrame({"r": [1.0] * 150, "pnl": [10.0] * 150})
    m = compute_metrics(tr, 1000)
    ok = format_report("x", m, cfg["criteria"], skipped=10)
    assert "ไม่น่าเชื่อถือ ทุนไม่พอ" not in ok and "ผ่านทุกเกณฑ์ของส่วนนี้" in ok
    bad = format_report("x", m, cfg["criteria"], skipped=200)
    assert "ผล backtest ไม่น่าเชื่อถือ ทุนไม่พอสำหรับ SL ระยะนี้" in bad
    assert "สรุปส่วนนี้: ยังสรุปไม่ได้ (ข้อมูลไม่พอ)" in bad


# ---------- walk-forward fallback ----------
def test_walk_forward_fallback_เมื่อข้อมูลไม่พอ(cfg):
    cfg["validation"] = {"oos_fraction_in_sample": 0.7,
                         "walk_forward": {"train_bars": 375, "test_bars": 125, "min_train_trades": 1}}
    cfg["account"]["initial_capital"] = 100000
    df = synthetic_ohlc(n=300)
    wf = walk_forward(df, "donchian_breakout", {**P, "atr_mult": 2.0, "tp_r": None}, cfg)
    assert wf["fallback_warning"] and "ผลน่าเชื่อถือต่ำ" in wf["fallback_warning"]
    assert len(wf["folds"]) == 1


def test_walk_forward_ปกติไม่มี_fallback(cfg):
    cfg["validation"] = {"oos_fraction_in_sample": 0.7,
                         "walk_forward": {"train_bars": 200, "test_bars": 100, "min_train_trades": 1}}
    wf = walk_forward(synthetic_ohlc(n=600), "donchian_breakout", {**P, "atr_mult": 2.0, "tp_r": None}, cfg)
    assert wf["fallback_warning"] is None and len(wf["folds"]) == 4
