"""ทดสอบ sma_stack ด้วยข้อมูลสังเคราะห์เท่านั้น (ไม่ใช่ข้อมูลตลาดจริง ห้ามตีความผลกำไร)"""
import numpy as np
import pandas as pd

from conftest import make_bars, synthetic_ohlc
from engine import run_engine
from strategies import EXIT_SIGNALS, STRATEGIES
from strategies.sma_stack import exit_signal, generate, warmup_bars
from validation import run_strategy

SMALL = [40, 30, 10, 5, 3]  # base, slow, mid, signal, fast (คาบเล็กเพื่อทดสอบ)


def _bars(closes):
    return make_bars([(c, c + 1, c - 1, c) for c in closes])


def test_ลงทะเบียนแล้ว():
    assert STRATEGIES["sma_stack"] is generate and "sma_stack" in EXIT_SIGNALS
    assert warmup_bars() == 1440


def test_ไม่มีสัญญาณก่อน_warmup_ครบ():
    df = synthetic_ohlc(n=1300)  # สั้นกว่า 1440
    assert (generate(df) == 0).all() and (exit_signal(df) == 0).all()
    df = synthetic_ohlc(n=700)
    sig = generate(df, sma_periods=SMALL, use_base_filter=True)
    assert (sig.iloc[: warmup_bars(SMALL) - 1] == 0).all()
    assert (sig != 0).sum() > 0


def test_ตัดขึ้นถูกต้อง_long():
    # ขาขึ้นยาว พักตัวสั้น ๆ แล้วขึ้นต่อ: เกิด cross up ขณะ close>SMA10>SMA30
    closes = list(np.linspace(100, 300, 80)) + list(np.linspace(300, 292, 4)) + list(np.linspace(292, 400, 40))
    df = _bars(closes)
    p = dict(sma_periods=SMALL, use_base_filter=False)
    sig = generate(df, **p)
    c = df["close"]
    f, s = c.rolling(3).mean(), c.rolling(5).mean()
    cross = ((f.shift(1) <= s.shift(1)) & (f > s)).to_numpy()
    longs = np.flatnonzero(sig.to_numpy() == 1)
    assert len(longs) >= 1 and cross[longs].all()
    assert (sig == -1).sum() == 0
    # ทุก long ต้องผ่านเงื่อนไขกรอง
    m, sl = c.rolling(10).mean(), c.rolling(30).mean()
    assert ((c > m) & (m > sl)).to_numpy()[longs].all()
    ready = np.arange(len(df)) >= 39
    assert (exit_signal(df, sma_periods=SMALL).to_numpy()[cross & ready] == 1).all()  # cross up = สัญญาณปิด short


def test_ตัดลงถูกต้อง_short():
    closes = list(np.linspace(400, 200, 80)) + list(np.linspace(200, 208, 4)) + list(np.linspace(208, 100, 40))
    df = _bars(closes)
    p = dict(sma_periods=SMALL, use_base_filter=False)
    sig = generate(df, **p)
    c = df["close"]
    f, s = c.rolling(3).mean(), c.rolling(5).mean()
    cross = ((f.shift(1) >= s.shift(1)) & (f < s)).to_numpy()
    shorts = np.flatnonzero(sig.to_numpy() == -1)
    assert len(shorts) >= 1 and cross[shorts].all()
    assert (sig == 1).sum() == 0
    assert (generate(df, allow_short=False, **p) == 0).all()
    ready = np.arange(len(df)) >= 39
    assert (exit_signal(df, sma_periods=SMALL).to_numpy()[cross & ready] == -1).all()


def test_base_filter_กรองสัญญาณ():
    df = synthetic_ohlc(n=800, seed=3)
    a = generate(df, sma_periods=SMALL, use_base_filter=False)
    b = generate(df, sma_periods=SMALL, use_base_filter=True)
    assert ((b != 0) <= (a != 0)).all() and (b != 0).sum() < (a != 0).sum()


def test_ไม่_look_ahead():
    df = synthetic_ohlc(n=700, seed=5)
    p = dict(sma_periods=SMALL, use_base_filter=True)
    full, fx = generate(df, **p), exit_signal(df, **p)
    assert (full != 0).sum() > 0
    for k in (80, 200, 400, 699):
        cut = generate(df.iloc[: k + 1], **p)
        assert (cut.to_numpy() == full.iloc[: k + 1].to_numpy()).all()
        assert (exit_signal(df.iloc[: k + 1], **p).to_numpy() == fx.iloc[: k + 1].to_numpy()).all()
        d2 = df.copy()
        d2.iloc[k + 1:, :] = d2.iloc[k + 1:, :] * 1.5 + 100
        assert (generate(d2, **p).iloc[: k + 1].to_numpy() == full.iloc[: k + 1].to_numpy()).all()
        assert (exit_signal(d2, **p).iloc[: k + 1].to_numpy() == fx.iloc[: k + 1].to_numpy()).all()


def test_engine_ไม่เปิดไม้ซ้อน_ไม่มี_TP_ออกด้วยสัญญาณ(cfg):
    cfg = {**cfg, "risk": {"atr_period": 14, "sl_atr_mult": 2.0, "tp_atr_mult": None}}
    rows = [(100 + i, 101 + i, 99 + i, 100 + i) for i in range(10)]
    df = make_bars(rows)
    sig = pd.Series([0, 1, 1, 1, 0, 0, 0, 0, 0, 0], index=df.index)   # สัญญาณซ้ำขณะถือ
    xs = pd.Series([0, 0, 0, 0, 0, -1, 0, 0, 0, 0], index=df.index)   # ออกหลังแท่ง 5
    t = run_engine(df, sig, cfg, pd.Series(2.0, index=df.index), xs)["trades"]
    assert len(t) == 1 and t.iloc[0]["reason"] == "SIG"
    assert t.iloc[0]["entry_time"] == df.index[2] and t.iloc[0]["exit_time"] == df.index[6]
    assert t.iloc[0]["exit"] == rows[6][0]  # ออกที่ open แท่งถัดจากสัญญาณ


def test_run_strategy_ข้อมูลสั้นกว่า_warmup_ไม่มีเทรด(cfg):
    cfg["strategies"] = {}
    params = {"timeframe": "H4", "sma_periods": [1440, 720, 55, 21, 13], "use_base_filter": True,
              "atr_mult": 2.0, "tp_r": None, "allow_short": True}
    res = run_strategy(synthetic_ohlc(n=1000), "sma_stack", params, cfg)
    assert len(res["trades"]) == 0


def test_run_strategy_ใช้_atr_mult_และ_tp_null(cfg):
    params = {"sma_periods": SMALL, "use_base_filter": False, "atr_mult": 3.0, "tp_r": None}
    t = run_strategy(synthetic_ohlc(n=800, seed=7), "sma_stack", params, cfg)["trades"]
    assert len(t) > 0
    assert not (t["reason"] == "TP").any()
    assert set(t["reason"]) <= {"SL", "SIG", "EOD"}
    assert (t["entry_time"].iloc[1:].to_numpy() > t["exit_time"].iloc[:-1].to_numpy()).all() or \
           (t["entry_time"].iloc[1:].to_numpy() >= t["exit_time"].iloc[:-1].to_numpy()).all()
