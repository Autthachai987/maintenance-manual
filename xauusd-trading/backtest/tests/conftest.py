"""ข้อมูลสังเคราะห์ในไฟล์นี้ใช้ทดสอบโค้ดเท่านั้น ไม่ใช่ข้อมูลตลาดจริง ห้ามนำไปตีความผลกำไร"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def cfg():
    return {
        "account": {"initial_capital": 10000, "risk_pct": 0.5, "oz_per_lot": 100,
                    "min_lot": 0.01, "lot_step": 0.01, "below_min_lot": "skip"},
        "costs": {"spread": 0.0, "slippage": 0.0, "swap_long": -2.0, "swap_short": 1.0,
                  "triple_swap_weekday": 2},
        "risk": {"atr_period": 14, "sl_atr_mult": 2.0, "tp_atr_mult": 3.0},
        "criteria": {"min_trades": 100, "max_dd_pct": 20.0, "min_expectancy_r": 0.0},
    }


def make_bars(rows, start="2024-01-01", freq="B"):
    """rows = [(open, high, low, close), ...] ; ดัชนีวันทำการเริ่มวันจันทร์ 2024-01-01"""
    idx = pd.date_range(start, periods=len(rows), freq=freq)
    return pd.DataFrame(rows, index=idx, columns=["open", "high", "low", "close"], dtype=float)


def synthetic_ohlc(n=600, seed=1):
    """random walk สังเคราะห์ (ไม่ใช่ข้อมูลจริง)"""
    rng = np.random.default_rng(seed)
    close = 2000 + np.cumsum(rng.normal(0, 10, n))
    open_ = np.r_[close[0], close[:-1]]
    high = np.maximum(open_, close) + rng.uniform(0, 5, n)
    low = np.minimum(open_, close) - rng.uniform(0, 5, n)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close},
                        index=pd.date_range("2020-01-01", periods=n, freq="B"))
