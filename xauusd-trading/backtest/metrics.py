"""metrics + เทียบเกณฑ์ผ่าน/ไม่ผ่าน"""
import numpy as np
import pandas as pd


def max_drawdown_pct(equity) -> float:
    eq = np.asarray(equity, dtype=float)
    if eq.size == 0:
        return 0.0
    peak = np.maximum.accumulate(eq)
    return float(((peak - eq) / peak).max() * 100.0)


def _core(r: np.ndarray, pnl: np.ndarray) -> dict:
    n = len(r)
    if n == 0:
        return {"trades": 0, "win_rate": None, "expectancy_r": None, "profit_factor": None}
    gains, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    pf = float("inf") if losses == 0 and gains > 0 else (gains / losses if losses > 0 else None)
    return {"trades": n, "win_rate": float((r > 0).mean() * 100), "expectancy_r": float(r.mean()),
            "profit_factor": None if pf is None else float(pf)}


def compute_metrics(trades: pd.DataFrame, initial_capital: float) -> dict:
    """จาก trades ของ engine (มีคอลัมน์ pnl, r) ; DD คิดจาก equity ที่ปิดเทรด (ไม่ mark-to-market)"""
    if trades is None or len(trades) == 0:
        m = _core(np.array([]), np.array([]))
        m.update(max_dd_pct=0.0, net_profit=0.0, final_equity=initial_capital)
        return m
    r, pnl = trades["r"].to_numpy(float), trades["pnl"].to_numpy(float)
    eq = np.concatenate([[initial_capital], initial_capital + np.cumsum(pnl)])
    m = _core(r, pnl)
    m.update(max_dd_pct=max_drawdown_pct(eq), net_profit=float(pnl.sum()), final_equity=float(eq[-1]))
    if "cost_r" in trades.columns:
        # สัดส่วนต้นทุน (สเปรด+slippage) ต่อ 1R : ยิ่งสูงยิ่งกิน edge (สำคัญมากบน M1)
        m["avg_cost_r"] = float(trades["cost_r"].mean())
        m["gross_expectancy_r"] = float((r + trades["cost_r"].to_numpy(float)).mean())
    return m


def r_equity(r, risk_pct: float, initial_capital: float) -> np.ndarray:
    """equity เมื่อแต่ละเทรดเสี่ยง risk_pct% ของ equity ปัจจุบัน (compounding)"""
    r = np.asarray(r, dtype=float)
    factors = np.clip(1.0 + r * risk_pct / 100.0, 0.0, None)
    return np.concatenate([[initial_capital], initial_capital * np.cumprod(factors)])


def metrics_from_r(r, risk_pct: float, initial_capital: float) -> dict:
    """ใช้กับผลรวมหลาย fold (walk-forward): ใช้ R เป็นหลัก, pnl ประมาณจาก R*risk%"""
    r = np.asarray(r, dtype=float)
    eq = r_equity(r, risk_pct, initial_capital)
    m = _core(r, r.copy())  # PF บน R (สัดส่วนเท่ากับ pnl เมื่อความเสี่ยงต่อเทรดคงที่)
    m.update(max_dd_pct=max_drawdown_pct(eq), net_profit=float(eq[-1] - initial_capital), final_equity=float(eq[-1]))
    return m


def evaluate_criteria(m: dict, criteria: dict) -> list:
    """คืนรายการ {name, value, threshold, passed, warn}
    DD สองระดับ: > max_dd_pct (เพดาน) = ไม่ผ่าน ; max_dd_target_pct..max_dd_pct = ผ่านแบบมีคำเตือน"""
    exp = m.get("expectancy_r")
    cap_dd = criteria["max_dd_pct"]
    target_dd = criteria.get("max_dd_target_pct", 15.0)
    dd_ok = m["trades"] > 0 and m["max_dd_pct"] <= cap_dd
    items = [
        ("จำนวนเทรด", m["trades"], f">= {criteria['min_trades']}", m["trades"] >= criteria["min_trades"], False),
        ("Max drawdown (%)", m["max_dd_pct"], f"เป้าหมาย < {target_dd} ; เพดาน <= {cap_dd}", dd_ok,
         dd_ok and m["max_dd_pct"] >= target_dd),
        ("Expectancy (R/เทรด)", exp, f"> {criteria['min_expectancy_r']}",
         exp is not None and exp > criteria["min_expectancy_r"], False),
    ]
    return [{"name": a, "value": b, "threshold": c, "passed": bool(d), "warn": bool(w)} for a, b, c, d, w in items]


def skipped_ratio(skipped: int, trades: int):
    """สัดส่วนสัญญาณที่ถูกข้ามเพราะ lot < min_lot (None ถ้าไม่มีสัญญาณเลย)"""
    total = skipped + trades
    return None if total == 0 else skipped / total


def _f(v, nd=3):
    return "n/a" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def format_report(title: str, m: dict, criteria: dict, skipped: int = 0) -> str:
    """skipped = จำนวนสัญญาณที่ถูกข้ามเพราะ lot < min_lot ; ถ้าเกิน max_skipped_ratio (ค่าตั้งต้น 50%)
    ผลสรุปเป็น 'ไม่ผ่าน (ข้อมูลไม่พอ)'"""
    res = evaluate_criteria(m, criteria)
    lines = [f"== {title} ==",
             f"  เทรด={m['trades']}  win rate={_f(m['win_rate'], 1)}%  expectancy={_f(m['expectancy_r'])}R  "
             f"PF={_f(m['profit_factor'], 2)}  maxDD={_f(m['max_dd_pct'], 2)}%  "
             f"กำไรสุทธิ={_f(m['net_profit'], 2)}  equity ปลาย={_f(m['final_equity'], 2)}"]
    if m.get("avg_cost_r") is not None:
        lines.append(f"  ต้นทุนสเปรด+slippage เฉลี่ย={m['avg_cost_r']:.3f}R/เทรด  "
                     f"(expectancy ก่อนต้นทุนโดยประมาณ={m['gross_expectancy_r']:.3f}R)")
    for x in res:
        tag = "ผ่าน (มีคำเตือน)" if x["passed"] and x["warn"] else ("ผ่าน" if x["passed"] else "ไม่ผ่าน")
        lines.append(f"  [{tag}] {x['name']}: {_f(x['value'], 2)} (เกณฑ์ {x['threshold']})")
    if any(x["warn"] for x in res):
        lines.append(f"  คำเตือน: DD เกินเป้าหมาย {criteria.get('max_dd_target_pct', 15.0)}% (ยังไม่เกินเพดาน {criteria['max_dd_pct']}%)")
    if m["trades"] < criteria["min_trades"]:
        lines.append(f"  คำเตือน: เทรด {m['trades']} < {criteria['min_trades']} ไม่น่าเชื่อถือทางสถิติ ไม่ลดเกณฑ์")
    ratio = skipped_ratio(skipped, m["trades"])
    insufficient = ratio is not None and ratio > criteria.get("max_skipped_ratio", 0.5)
    if skipped:
        lines.append(f"  ข้ามเทรด {skipped} ครั้งเพราะ lot ต่ำกว่า min_lot ({_f(ratio * 100 if ratio is not None else None, 1)}% ของสัญญาณ)")
    if insufficient:
        lines.append("  คำเตือน: ผล backtest ไม่น่าเชื่อถือ ทุนไม่พอสำหรับ SL ระยะนี้")
        lines.append("  สรุป: ไม่ผ่าน (ข้อมูลไม่พอ)")
    else:
        lines.append("  สรุป: " + ("ผ่านครบทุกข้อ" if all(x["passed"] for x in res) else "ไม่ผ่านอย่างน้อยหนึ่งข้อ"))
    return "\n".join(lines)
