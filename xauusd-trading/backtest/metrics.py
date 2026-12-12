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
    """คืนรายการ {name, value, threshold, passed}"""
    exp = m.get("expectancy_r")
    items = [
        ("จำนวนเทรด", m["trades"], f">= {criteria['min_trades']}", m["trades"] >= criteria["min_trades"]),
        ("Max drawdown (%)", m["max_dd_pct"], f"<= {criteria['max_dd_pct']}",
         m["trades"] > 0 and m["max_dd_pct"] <= criteria["max_dd_pct"]),
        ("Expectancy (R/เทรด)", exp, f"> {criteria['min_expectancy_r']}",
         exp is not None and exp > criteria["min_expectancy_r"]),
    ]
    return [{"name": a, "value": b, "threshold": c, "passed": bool(d)} for a, b, c, d in items]


def _f(v, nd=3):
    return "n/a" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def format_report(title: str, m: dict, criteria: dict) -> str:
    res = evaluate_criteria(m, criteria)
    lines = [f"== {title} ==",
             f"  เทรด={m['trades']}  win rate={_f(m['win_rate'], 1)}%  expectancy={_f(m['expectancy_r'])}R  "
             f"PF={_f(m['profit_factor'], 2)}  maxDD={_f(m['max_dd_pct'], 2)}%  "
             f"กำไรสุทธิ={_f(m['net_profit'], 2)}  equity ปลาย={_f(m['final_equity'], 2)}"]
    if m.get("avg_cost_r") is not None:
        lines.append(f"  ต้นทุนสเปรด+slippage เฉลี่ย={m['avg_cost_r']:.3f}R/เทรด  "
                     f"(expectancy ก่อนต้นทุนโดยประมาณ={m['gross_expectancy_r']:.3f}R)")
    for x in res:
        lines.append(f"  [{'ผ่าน' if x['passed'] else 'ไม่ผ่าน'}] {x['name']}: {_f(x['value'], 2)} (เกณฑ์ {x['threshold']})")
    lines.append("  สรุป: " + ("ผ่านครบทุกข้อ" if all(x["passed"] for x in res) else "ไม่ผ่านอย่างน้อยหนึ่งข้อ"))
    return "\n".join(lines)
