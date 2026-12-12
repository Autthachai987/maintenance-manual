"""ทดสอบการแก้ตามผล QA (สรุปรวม, min_folds, rollover, ช่องว่างข้อมูล, EOD, บั๊กเล็ก) ด้วยข้อมูลสังเคราะห์"""
import os

import numpy as np
import pandas as pd
import pytest
import yaml

from conftest import make_bars, synthetic_ohlc
from data_loader import format_gap_report, gap_report, infer_bar_minutes, load_csv
from engine import run_engine
from metrics import (compute_metrics, format_monte_carlo, format_report, format_walk_forward,
                     overall_summary)
from validation import monte_carlo, walk_forward
import run_backtest

P = dict(ema_filter_fast=3, ema_filter_slow=6, entry_n=4, exit_n=2)
DP = {**P, "atr_mult": 2.0, "tp_r": None}


# ---------- 1) สรุปรวม ----------
def _m(trades=150, dd=10.0, exp=0.2):
    return {"trades": trades, "max_dd_pct": dd, "expectancy_r": exp, "win_rate": 50.0,
            "profit_factor": 1.2, "net_profit": 1.0, "final_equity": 1.0}


def _wf(m=None, insufficient=False, usable=3):
    return {"pooled_metrics": m or _m(), "skipped_min_lot": 0, "signals_trades": 150,
            "insufficient_folds": insufficient, "n_usable_folds": usable, "min_folds": 2}


def test_สรุปรวม_ผ่านเมื่อครบทุกข้อ(cfg):
    st, lines = overall_summary({"metrics": _m()}, {"metrics": _m()}, _wf(), cfg["criteria"])
    assert st == "ผ่าน" and "ผ่านครบทุกข้อ" in lines[0]


def test_สรุปรวม_ไม่ได้รัน_OOS_WF_ต้องไม่ขึ้นผ่านครบ(cfg):
    st, lines = overall_summary({"metrics": _m()}, None, None, cfg["criteria"])
    assert st == "ยังสรุปไม่ได้"
    assert "ผ่านครบทุกข้อ" not in "\n".join(lines) and "ยังสรุปไม่ได้" in lines[0]
    st2, _ = overall_summary(None, None, None, cfg["criteria"])
    assert st2 == "ยังสรุปไม่ได้"


def test_สรุปรวม_ข้อไม่ผ่านชัดเจนชนะ_ยังสรุปไม่ได้(cfg):
    st, _ = overall_summary({"metrics": _m()}, None, _wf(insufficient=True, usable=1), cfg["criteria"])
    assert st == "ไม่ผ่าน"  # WF fold ไม่พอ = ไม่ผ่านแม้ OOS ไม่ได้รัน
    st, lines = overall_summary({"metrics": _m(trades=50)}, {"metrics": _m()}, _wf(), cfg["criteria"])
    assert st == "ไม่ผ่าน" and any("จำนวนเทรดรวม: ไม่ผ่าน" in x for x in lines)
    st, _ = overall_summary({"metrics": _m()}, {"metrics": _m(dd=30.0)}, _wf(), cfg["criteria"])
    assert st == "ไม่ผ่าน"


def test_สรุปรวม_ข้อมูลไม่พอ_ไม่นับผ่าน(cfg):
    oos = {"metrics": _m(), "skipped": 1000}
    st, lines = overall_summary({"metrics": _m()}, oos, _wf(), cfg["criteria"])
    assert st == "ยังสรุปไม่ได้" and "ผ่านครบทุกข้อ" not in "\n".join(lines)


def test_run_backtest_สรุปรวมท้ายรายงาน(tmp_path, capsys):
    csv = tmp_path / "d1.csv"
    synthetic_ohlc(n=300).reset_index().rename(columns={"index": "time"}).to_csv(csv, index=False)
    s = run_backtest.main(["--csv", str(csv), "--strategy", "donchian_breakout", "--no-validation"])
    out = capsys.readouterr().out
    assert s[0][1] != "ผ่าน" and "ผ่านครบทุกข้อ" not in out and "== สรุปรวมท้ายรายงาน ==" in out
    assert "OOS: ยังสรุปไม่ได้ (ไม่ได้รัน" in out and "Walk-forward: ยังสรุปไม่ได้" in out
    s = run_backtest.main(["--csv", str(csv), "--strategy", "donchian_breakout"])
    out = capsys.readouterr().out
    assert "สรุปรวม:" in out and "Monte Carlo" in out and "ช่องว่างข้อมูล" in out
    assert "fold ที่ใช้ได้" in out


# ---------- 2) walk-forward min_folds ----------
def _wfcfg(cfg, **wf):
    cfg["validation"] = {"oos_fraction_in_sample": 0.7,
                         "walk_forward": {"train_bars": 200, "test_bars": 100, "min_train_trades": 1, **wf}}
    cfg["account"]["initial_capital"] = 100000
    return cfg


def test_wf_min_folds_ค่าตั้งต้น_2_และ_fold_ไม่พอ(cfg):
    cfg = _wfcfg(cfg)
    r = walk_forward(synthetic_ohlc(n=600), "donchian_breakout", DP, cfg)
    assert r["min_folds"] == 2 and r["n_usable_folds"] == 4 and not r["insufficient_folds"]
    cfg = _wfcfg(cfg, min_folds=5)
    r = walk_forward(synthetic_ohlc(n=600), "donchian_breakout", DP, cfg)
    assert r["insufficient_folds"]
    txt = format_walk_forward(r, cfg["criteria"])
    assert "fold ไม่พอ" in txt and "ไม่ผ่าน" in txt
    assert "สรุปส่วนนี้: ไม่ผ่าน (fold ไม่พอ)" in txt and "ผ่านทุกเกณฑ์ของส่วนนี้" not in txt
    st, _ = overall_summary({"metrics": _m()}, {"metrics": _m()}, r, cfg["criteria"])
    assert st == "ไม่ผ่าน"


def test_wf_fallback_1_fold_ถือว่า_fold_ไม่พอ(cfg):
    cfg = _wfcfg(cfg, train_bars=375, test_bars=125)
    r = walk_forward(synthetic_ohlc(n=300), "donchian_breakout", DP, cfg)
    assert r["fallback_warning"] and r["n_usable_folds"] <= 1 and r["insufficient_folds"]


def test_wf_fold_ถูกข้ามเพราะ_min_train_trades_รายงานเหตุผล(cfg):
    cfg = _wfcfg(cfg, min_train_trades=10 ** 6, min_folds=1)
    r = walk_forward(synthetic_ohlc(n=600), "donchian_breakout", DP, cfg)
    assert r["n_skipped_folds"] == 4 and r["n_usable_folds"] == 0 and r["insufficient_folds"]
    assert all("min_train_trades" in x for x in r["skipped_fold_reasons"])
    assert all(f["skip_reason"] for f in r["folds"])
    txt = format_walk_forward(r, cfg["criteria"])
    assert "fold ที่ถูกข้าม 4" in txt and "min_train_trades" in txt


def test_wf_นับไม้ที่ข้ามเพราะ_min_lot_ช่วง_train_ด้วย(cfg):
    cfg = _wfcfg(cfg)
    cfg["account"]["initial_capital"] = 1000  # ทุนเล็ก -> lot < min_lot เกือบทุกไม้
    r = walk_forward(synthetic_ohlc(n=600), "donchian_breakout", DP, cfg)
    assert r["skipped_min_lot_train"] > 0
    assert r["skipped_min_lot"] == r["skipped_min_lot_train"] + r["skipped_min_lot_test"]
    txt = format_walk_forward(r, cfg["criteria"])
    assert "สรุปส่วนนี้: ยังสรุปไม่ได้ (ข้อมูลไม่พอ)" in txt and "ไม่ผ่าน (ข้อมูลไม่พอ)" not in txt
    assert "ข้ามเทรด" in txt


def test_wf_min_train_trades_0_ไม่_TypeError(cfg):
    cfg = _wfcfg(cfg, min_train_trades=0)
    cfg["account"]["initial_capital"] = 1000  # train ไม่มีเทรด -> expectancy None
    r = walk_forward(synthetic_ohlc(n=600), "donchian_breakout", DP, cfg)
    assert r["n_folds"] == 4


# ---------- 3) tz / rollover ----------
def _h1(start, n):
    idx = pd.date_range(start, periods=n, freq="h")
    return pd.DataFrame([(2000, 2000.5, 1999.5, 2000)] * n, index=idx, columns=["open", "high", "low", "close"])


def _run_h1(cfg, start, n, entry_i, exit_i, side=1):
    cfg["costs"].update(rollover_hour_utc=22, swap_long=-2.0, swap_short=1.0)
    df = _h1(start, n)
    sig = pd.Series(0, index=df.index)
    sig.iloc[entry_i - 1] = side  # เข้าที่ open แท่ง entry_i
    xs = pd.Series(0, index=df.index)
    xs.iloc[exit_i - 1] = -side  # ออกที่ open แท่ง exit_i
    t = run_engine(df, sig, cfg, pd.Series(10.0, index=df.index), xs)["trades"]
    assert len(t) == 1
    return t.iloc[0]


def test_intraday_ข้าม_rollover_อังคาร_x1(cfg):
    # อังคาร 2024-01-02 ; เข้า 20:00 ออก 23:00 (ข้าม 22:00) -> 1 คืน
    t = _run_h1(cfg, "2024-01-02 18:00", 10, 2, 5)
    assert t["entry_time"] == pd.Timestamp("2024-01-02 20:00") and t["exit_time"] == pd.Timestamp("2024-01-02 23:00")
    assert t["swap"] == pytest.approx(-2.0 * t["lots"])


def test_intraday_ข้ามเที่ยงคืนแต่ไม่ข้าม_rollover_ไม่คิด_swap(cfg):
    # เข้า 22:00 ออก 02:00 วันถัดไป : เริ่มหลัง rollover ไม่มีการข้าม 22:00 อีก
    t = _run_h1(cfg, "2024-01-02 20:00", 10, 3, 7)
    assert t["entry_time"] == pd.Timestamp("2024-01-02 23:00") and t["exit_time"] == pd.Timestamp("2024-01-03 03:00")
    assert t["swap"] == 0.0
    # ก่อน rollover ก็ไม่คิด: เข้า 15:00 ออก 21:00
    t = _run_h1(cfg, "2024-01-02 12:00", 12, 3, 9)
    assert t["swap"] == 0.0


def test_intraday_พุธ_x3(cfg):
    # พุธ 2024-01-03 เข้า 21:00 ออก 23:00 ข้าม rollover พุธ 22:00 -> x3
    t = _run_h1(cfg, "2024-01-03 19:00", 10, 2, 5)
    assert t["swap"] == pytest.approx(-2.0 * 3 * t["lots"])
    # short ได้ swap บวก x3
    t = _run_h1(cfg, "2024-01-03 19:00", 10, 2, 5, side=-1)
    assert t["swap"] == pytest.approx(1.0 * 3 * t["lots"])
    # ข้ามทั้งอังคาร+พุธ+พฤหัส rollover = 1+3+1 = 5 คืน (อังคาร 20:00 -> พฤหัส 23:00)
    t = _run_h1(cfg, "2024-01-02 18:00", 60, 2, 53)
    assert t["exit_time"] == pd.Timestamp("2024-01-04 23:00")
    assert t["swap"] == pytest.approx(-2.0 * 5 * t["lots"])


def test_intraday_rollover_hour_ตั้งค่าได้(cfg):
    cfg["costs"].update(swap_long=-2.0)
    df = _h1("2024-01-02 18:00", 10)
    sig = pd.Series(0, index=df.index); sig.iloc[1] = 1
    xs = pd.Series(0, index=df.index); xs.iloc[4] = -1  # เข้า 20:00 ออก 23:00
    cfg["costs"]["rollover_hour_utc"] = 23.5  # rollover หลังออก -> ไม่คิด
    t = run_engine(df, sig, cfg, pd.Series(10.0, index=df.index), xs)["trades"].iloc[0]
    assert t["swap"] == 0.0
    cfg["costs"]["rollover_hour_utc"] = 21     # rollover 21:00 อยู่ระหว่างถือ -> คิด 1 คืน
    t = run_engine(df, sig, cfg, pd.Series(10.0, index=df.index), xs)["trades"].iloc[0]
    assert t["swap"] == pytest.approx(-2.0 * t["lots"])


def test_intraday_ข้ามสุดสัปดาห์_ไม่คิดเสาร์อาทิตย์(cfg):
    cfg["costs"].update(rollover_hour_utc=22, swap_long=-2.0)
    idx = list(pd.date_range("2024-01-05 20:00", periods=3, freq="h"))  # ศุกร์ 20,21,22
    idx += list(pd.date_range("2024-01-07 22:00", periods=4, freq="h"))  # อาทิตย์ 22:00 ...
    df = pd.DataFrame([(2000, 2000.5, 1999.5, 2000)] * len(idx), index=pd.DatetimeIndex(idx),
                      columns=["open", "high", "low", "close"])
    sig = pd.Series(0, index=df.index); sig.iloc[0] = 1
    xs = pd.Series(0, index=df.index); xs.iloc[4] = -1
    t = run_engine(df, sig, cfg, pd.Series(10.0, index=df.index), xs)["trades"].iloc[0]
    # rollover ที่ข้าม: ศุกร์ 22:00 (x1) ; เสาร์/อาทิตย์ 22:00 ไม่คิด
    assert t["swap"] == pytest.approx(-2.0 * t["lots"])


def test_D1_ยังนับตามวันที่เดิม_ไม่ขึ้นกับ_rollover_hour(cfg):
    rows = [(2000, 2001, 1999, 2000)] * 6
    df = make_bars(rows)
    sig = pd.Series([1, 0, 0, 0, 0, 0], index=df.index)
    cfg["costs"]["rollover_hour_utc"] = 3
    t = run_engine(df, sig, cfg, pd.Series(10.0, index=df.index))["trades"].iloc[0]
    assert t["swap"] == pytest.approx(6 * -2.0 * t["lots"])  # อ(1)+พ(3)+พฤ(1)+ศ(1) = 6 เหมือนเดิม


def _write(tmp_path, text, name="a.csv"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


def test_loader_แปลง_tz_เป็น_UTC_แล้วทิ้ง_tz(tmp_path):
    csv = "time,open,high,low,close\n2024-01-02 10:00:00+02:00,1,2,1,1\n2024-01-02 11:00:00+02:00,1,2,1,1\n"
    df = load_csv(_write(tmp_path, csv))
    assert df.index.tz is None and df.index[0] == pd.Timestamp("2024-01-02 08:00")
    mixed = ("time,open,high,low,close\n2024-01-02 10:00:00+02:00,1,2,1,1\n"
             "2024-01-02 10:00:00+00:00,1,2,1,1\n")
    df = load_csv(_write(tmp_path, mixed, "b.csv"))
    assert df.index.tz is None and list(df.index) == [pd.Timestamp("2024-01-02 08:00"), pd.Timestamp("2024-01-02 10:00")]
    naive = load_csv(_write(tmp_path, "time,open,high,low,close\n2024-01-02 10:00:00,1,2,1,1\n", "c.csv"))
    assert naive.index[0] == pd.Timestamp("2024-01-02 10:00")  # ไม่มี tz = UTC เดิม


# ---------- 4) ช่องว่างข้อมูล ----------
def _idx_df(idx):
    return pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}, index=pd.DatetimeIndex(idx))


def test_infer_bar_minutes_ใช้_mode_ทนช่องว่าง():
    idx = list(pd.date_range("2024-01-02 00:00", periods=10, freq="min"))
    idx += list(pd.date_range("2024-01-02 05:00", periods=10, freq="min"))
    idx += list(pd.date_range("2024-01-02 10:00", periods=10, freq="min"))
    assert infer_bar_minutes(_idx_df(idx)) == 1.0
    # ช่องว่างมากกว่าครึ่ง (median เพี้ยน) ก็ยังได้ mode
    assert np.isnan(infer_bar_minutes(_idx_df(idx[:1])))


def test_gap_report_ไม่มีช่องว่างและไม่นับสุดสัปดาห์():
    idx = list(pd.date_range("2024-01-05 20:00", periods=120, freq="min"))   # ศุกร์ 20:00-21:59
    idx += list(pd.date_range("2024-01-07 22:00", periods=120, freq="min"))  # อาทิตย์ 22:00
    g = gap_report(_idx_df(idx))
    assert g["n_gaps"] == 0 and g["max_gap_bars"] == 0
    assert "ไม่พบ" in format_gap_report(g, 120)[0]


def test_gap_report_นับจำนวนและยาวสุด_และเตือน():
    idx = list(pd.date_range("2024-01-02 00:00", periods=60, freq="min"))     # ถึง 00:59
    idx += list(pd.date_range("2024-01-02 01:10", periods=60, freq="min"))    # ขาด 10 แท่ง (01:00-01:09)
    idx += list(pd.date_range("2024-01-02 03:00", periods=60, freq="min"))    # ขาด 50 แท่ง (02:10-02:59)
    g = gap_report(_idx_df(idx))
    assert g["n_gaps"] == 2 and g["max_gap_bars"] == 50 and g["missing_bars"] == 60
    assert g["max_gap_start"] == pd.Timestamp("2024-01-02 02:09")
    ok = format_gap_report(g, 120)
    assert len(ok) == 1 and "2 จุด" in ok[0] and "ยาวสุด 50 แท่ง" in ok[0]
    warn = format_gap_report(g, 30)
    assert len(warn) == 2 and "คำเตือน" in warn[1] and "gap_warn_bars=30" in warn[1]


def test_gap_report_D1_วันหยุดกลางสัปดาห์เป็นช่องว่าง():
    idx = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",
                          "2024-01-08", "2024-01-09", "2024-01-12", "2024-01-15"])  # ขาด 10-11 ; 12->15 สุดสัปดาห์
    g = gap_report(_idx_df(idx))
    assert g["n_gaps"] == 1 and g["max_gap_bars"] == 2


def test_run_backtest_เตือนช่องว่างข้อมูล(tmp_path, capsys):
    df = synthetic_ohlc(n=300)
    df = df.drop(df.index[100:130])  # ขาด ~30 วันทำการ
    csv = tmp_path / "d1.csv"
    df.reset_index().rename(columns={"index": "time"}).to_csv(csv, index=False)
    run_backtest.main(["--csv", str(csv), "--strategy", "donchian_breakout", "--no-validation"])
    out = capsys.readouterr().out
    assert "ช่องว่างข้อมูล: 1 จุด" in out and "คำเตือน: ช่องว่างยาวสุด 30 แท่ง" in out


def test_config_มีค่าใหม่ครบ():
    with open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml"), encoding="utf-8") as f:
        c = yaml.safe_load(f)
    assert c["costs"]["rollover_hour_utc"] == 22
    assert c["data"]["gap_warn_bars"] == 120 and c["data"]["gap_warn_bars_daily"] == 5
    assert c["validation"]["walk_forward"]["min_folds"] == 2


# ---------- 5) EOD ไม่คิด slippage ขาออก ----------
def test_EOD_ไม่คิด_slippage_ขาออก(cfg):
    cfg["costs"].update(spread=0.30, slippage=0.10)
    df = make_bars([(2000, 2000.2, 1999.8, 2000)] * 4)
    sig = pd.Series([1, 0, 0, 0], index=df.index)
    t = run_engine(df, sig, cfg, pd.Series(1.0, index=df.index))["trades"].iloc[0]
    assert t["reason"] == "EOD"
    # SL=2.0 ; ต้นทุน = spread 0.30 + slip ขาเข้า 0.10 = 0.40 ต่อ oz (ไม่มี slip ขาออก) -> 0.20R
    assert t["cost_r"] == pytest.approx(0.20)
    assert t["cost_usd"] == pytest.approx(t["lots"] * 100 * 0.40)
    # ตรงกับ pnl จริง: ราคาแบน -> ขาดทุนเพราะ spread+slip ขาเข้า = ต้นทุน (swap รวมด้วย แต่ตั้ง swap=0)
    cfg["costs"].update(swap_long=0.0, swap_short=0.0)
    t = run_engine(df, sig, cfg, pd.Series(1.0, index=df.index))["trades"].iloc[0]
    assert -t["pnl"] == pytest.approx(t["cost_usd"], abs=1e-9)
    # short EOD
    t = run_engine(df, pd.Series([-1, 0, 0, 0], index=df.index), cfg, pd.Series(1.0, index=df.index))["trades"].iloc[0]
    assert t["reason"] == "EOD" and t["cost_r"] == pytest.approx(0.20)
    assert -t["pnl"] == pytest.approx(t["cost_usd"], abs=1e-9)


# ---------- 6) บั๊กเล็ก ----------
def test_CSV_มีแต่หัวคอลัมน์_ValueError_ภาษาไทย(tmp_path):
    with pytest.raises(ValueError, match="มีแต่หัวคอลัมน์"):
        load_csv(_write(tmp_path, "time,open,high,low,close\n"))
    with pytest.raises(ValueError, match="ว่างเปล่า"):
        load_csv(_write(tmp_path, "", "e.csv"))


def test_win_rate_ไม่มีเทรด_แสดง_na_ไม่มีเปอร์เซ็นต์(cfg):
    m = compute_metrics(pd.DataFrame({"r": [], "pnl": []}), 1000)
    out = format_report("x", m, cfg["criteria"])
    assert "win rate=n/a " in out and "n/a%" not in out
    m2 = compute_metrics(pd.DataFrame({"r": [1.0, -1.0], "pnl": [1.0, -1.0]}), 1000)
    assert "win rate=50.0%" in format_report("x", m2, cfg["criteria"])


def test_monte_carlo_ข้อความดู_DD_เท่านั้น(cfg):
    cfg["validation"] = {"monte_carlo": {"n_sims": 100, "seed": 1}}
    r = np.random.default_rng(0).normal(0.1, 1.0, 50)
    mc = monte_carlo(r, cfg)
    assert "ดู drawdown เท่านั้น" in mc["note"]
    assert mc["final_p5"] == pytest.approx(mc["final_p95"])  # ผลสลับลำดับ equity ปลายเท่าเดิม
    assert "ดู drawdown เท่านั้น" in format_monte_carlo(mc, cfg["criteria"])


# ---------- QA รอบสุดท้าย ----------
@pytest.mark.parametrize("text,expected", [
    ("01.03.2024 10:00:00.000 GMT+0200", "2024-03-01 08:00"),
    ("01.07.2024 00:00:00.000 GMT+0300", "2024-06-30 21:00"),
    ("01.03.2024 10:00:00.000 GMT-0500", "2024-03-01 15:00"),
    ("02.01.2024 00:00:00.000 GMT+0200", "2024-01-01 22:00"),   # D1 เปิดเที่ยงคืนเวลา +02
    ("01.03.2024 10:00:00.000 GMT+0000", "2024-03-01 10:00"),
    ("01.03.2024 10:00:00.000", "2024-03-01 10:00"),            # ไม่มี tz = UTC
])
def test_loader_GMT_offset_เครื่องหมายถูกต้อง(tmp_path, text, expected):
    csv = f"Gmt time,Open,High,Low,Close,Volume\n{text},1,2,1,1,5\n"
    df = load_csv(_write(tmp_path, csv))
    assert df.index.tz is None and df.index[0] == pd.Timestamp(expected)


def test_loader_รูปแบบเดิมยังผ่าน(tmp_path):
    df = load_csv(_write(tmp_path, "time,open,high,low,close\n2024-01-02 10:00:00+02:00,1,2,1,1\n"))
    assert df.index[0] == pd.Timestamp("2024-01-02 08:00")
    mt5 = "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\n2024.01.02\t10:00:00\t1\t2\t1\t1\n"
    assert load_csv(_write(tmp_path, mt5, "m.csv")).index[0] == pd.Timestamp("2024-01-02 10:00")
    mixed = ("Gmt time,Open,High,Low,Close\n01.03.2024 10:00:00.000 GMT+0200,1,2,1,1\n"
             "01.03.2024 10:00:00.000 GMT+0000,1,2,1,1\n")
    assert list(load_csv(_write(tmp_path, mixed, "x.csv")).index) == [pd.Timestamp("2024-03-01 08:00"),
                                                                       pd.Timestamp("2024-03-01 10:00")]


def test_gap_report_หักเสาร์อาทิตย์ออกจากแท่งที่ขาด():
    # ศุกร์ 20:00-20:59 แล้วข้ามไปอังคาร 00:00 : ขาดจริง = ศุกร์ 21:00-24:00 (180) + จันทร์ (1440) = 1620 แท่ง ไม่รวมเสาร์-อาทิตย์
    idx = list(pd.date_range("2024-01-05 20:00", periods=60, freq="min"))
    idx += list(pd.date_range("2024-01-09 00:00", periods=60, freq="min"))
    g = gap_report(_idx_df(idx))
    assert g["n_gaps"] == 1 and g["max_gap_bars"] == 1620


def test_run_backtest_all_เตือน_timeframe(tmp_path, capsys, monkeypatch):
    csv = tmp_path / "d1.csv"
    synthetic_ohlc(n=300).reset_index().rename(columns={"index": "time"}).to_csv(csv, index=False)
    monkeypatch.setattr(run_backtest, "STRATEGIES", {"donchian_breakout": run_backtest.STRATEGIES["donchian_breakout"]})
    run_backtest.main(["--csv", str(csv), "--no-validation"])
    assert "--strategy all ใช้ไฟล์เดียวกับทุกกลยุทธ์" in capsys.readouterr().out
