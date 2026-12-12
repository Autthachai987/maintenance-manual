"""ทดสอบ sma_stack บน M1 ด้วยข้อมูลสังเคราะห์เท่านั้น (ไม่ใช่ข้อมูลตลาดจริง)"""
import time

import numpy as np
import pandas as pd
import pytest
import yaml

from conftest import make_bars
from data_loader import bars_to_minutes, infer_bar_minutes, load_csv
from engine import run_engine
from metrics import compute_metrics, format_report
from strategies.sma_stack import generate, warmup_bars
from validation import run_strategy


def m1_ohlc(n, seed=1, start="2024-01-01"):
    rng = np.random.default_rng(seed)
    close = 2000 + np.cumsum(rng.normal(0, 0.3, n))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + rng.uniform(0, 0.2, n)
    low = np.minimum(open_, close) - rng.uniform(0, 0.2, n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close},
                        index=pd.date_range(start, periods=n, freq="min"))


def test_config_M1_และคาบ_SMA_เป็นเวลาที่ถูกต้อง():
    import os
    with open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml"), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    p = cfg["strategies"]["sma_stack"]
    assert p["timeframe"] == "M1" and p["sma_periods"] == [1440, 720, 55, 21, 13]
    assert bars_to_minutes(1440, "M1") == 24 * 60   # SMA1440 = 1 วัน
    assert bars_to_minutes(720, "M1") == 12 * 60    # SMA720 = 12 ชั่วโมง
    assert warmup_bars(p["sma_periods"]) == 1440
    wf = cfg["validation"]["walk_forward"]["per_strategy"]["sma_stack"]
    assert wf["train_bars"] > 1440 * 5 and wf["test_bars"] > 1440


def test_loader_รับ_M1(tmp_path):
    df = m1_ohlc(3000)
    path = tmp_path / "m1.csv"
    out = df.reset_index().rename(columns={"index": "time"})
    out.to_csv(path, index=False)
    got = load_csv(str(path))
    assert len(got) == 3000 and infer_bar_minutes(got) == 1.0
    np.testing.assert_allclose(got["close"].to_numpy(), df["close"].to_numpy())
    # MT5 แบบ tab แยก date/time
    mt5 = pd.DataFrame({"<DATE>": df.index.strftime("%Y.%m.%d"), "<TIME>": df.index.strftime("%H:%M:%S"),
                        "<OPEN>": df["open"], "<HIGH>": df["high"], "<LOW>": df["low"], "<CLOSE>": df["close"]})
    p2 = tmp_path / "mt5.csv"
    mt5.to_csv(p2, sep="\t", index=False)
    assert len(load_csv(str(p2))) == 3000


def test_ไม่มีสัญญาณใน_1440_แท่งแรก_M1():
    df = m1_ohlc(6000, seed=2)
    sig = generate(df)
    assert (sig.iloc[:1439] == 0).all()


def _cfg(cfg):
    return {**cfg, "risk": {"atr_period": 14, "sl_atr_mult": 2.0, "tp_atr_mult": None}}


def test_swap_เฉพาะถือข้ามคืน(cfg):
    cfg = _cfg(cfg)
    # intraday: เข้า-ออกในวันเดียว -> swap = 0
    idx = pd.date_range("2024-01-02 10:00", periods=8, freq="min")  # วันอังคาร
    rows = [(2000 + i * .1, 2000.5 + i * .1, 1999.5 + i * .1, 2000 + i * .1) for i in range(8)]
    df = pd.DataFrame(rows, index=idx, columns=["open", "high", "low", "close"])
    sig = pd.Series([0, 1, 0, 0, 0, 0, 0, 0], index=idx)
    xs = pd.Series([0, 0, 0, 0, -1, 0, 0, 0], index=idx)
    t = run_engine(df, sig, cfg, pd.Series(0.5, index=idx), xs)["trades"]
    assert len(t) == 1 and t.iloc[0]["swap"] == 0.0
    # ข้าม rollover 22:00 UTC ของวันอังคาร (x1) -> มี swap (ข้ามเที่ยงคืนอย่างเดียวไม่ใช่ rollover แล้ว)
    idx2 = pd.date_range("2024-01-02 21:56", periods=8, freq="min")
    df2 = pd.DataFrame(rows, index=idx2, columns=df.columns)
    sig2 = pd.Series(sig.to_numpy(), index=idx2)
    xs2 = pd.Series(xs.to_numpy(), index=idx2)
    t2 = run_engine(df2, sig2, cfg, pd.Series(0.5, index=idx2), xs2)["trades"]
    assert len(t2) == 1 and t2.iloc[0]["swap"] < 0  # swap_long = -2 ต่อ lot


def test_รายงานต้นทุนต่อ_R(cfg):
    cfg = _cfg(cfg)
    cfg["costs"].update(spread=0.30, slippage=0.10)
    idx = pd.date_range("2024-01-02 10:00", periods=6, freq="min")
    df = pd.DataFrame([(2000, 2000.2, 1999.8, 2000)] * 6, index=idx, columns=["open", "high", "low", "close"])
    sig = pd.Series([0, 1, 0, 0, 0, 0], index=idx)
    xs = pd.Series([0, 0, 0, -1, 0, 0], index=idx)
    t = run_engine(df, sig, cfg, pd.Series(1.0, index=idx), xs)["trades"]
    # ATR 1.0 x 2 = SL 2.0 ; ต้นทุน = 0.30 + 2*0.10 = 0.50 ต่อ oz -> 0.25R
    assert t.iloc[0]["cost_r"] == pytest.approx(0.25)
    m = compute_metrics(t, cfg["account"]["initial_capital"])
    assert m["avg_cost_r"] == pytest.approx(0.25)
    assert "ต้นทุนสเปรด+slippage" in format_report("x", m, cfg["criteria"])


def test_ความเร็ว_500k_แท่ง(cfg, tmp_path):
    cfg = _cfg(cfg)
    n = 500_000
    df = m1_ohlc(n, seed=3)
    params = {"timeframe": "M1", "sma_periods": [1440, 720, 55, 21, 13], "use_base_filter": True,
              "atr_mult": 2.0, "tp_r": None, "allow_short": True}
    t0 = time.perf_counter()
    sig = generate(df, **params)
    t_sig = time.perf_counter() - t0
    assert (sig.iloc[:1439] == 0).all()
    t0 = time.perf_counter()
    res = run_strategy(df, "sma_stack", params, cfg)
    t_all = time.perf_counter() - t0
    print(f"\n[M1 500k สังเคราะห์] signal={t_sig:.2f}s ; signal+engine={t_all:.2f}s ; เทรด={len(res['trades'])}")
    assert t_sig < 5 and t_all < 60
    assert res["trades"]["entry_time"].is_monotonic_increasing
    # ไม่ซ้อน: เข้าใหม่หลังออกครั้งก่อนเสมอ
    tr = res["trades"]
    assert (tr["entry_time"].iloc[1:].to_numpy() > tr["exit_time"].iloc[:-1].to_numpy()).all()
