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


def _pct(v, nd=1):
    """แสดงเปอร์เซ็นต์ ; ไม่มีค่า -> 'n/a' (ไม่ต่อ %)"""
    return "n/a" if v is None else f"{v:.{nd}f}%"


def is_insufficient(m: dict, criteria: dict, skipped: int = 0, ratio_trades: int = None) -> bool:
    """สัดส่วนไม้ที่ถูกข้ามเพราะ min_lot เกิน max_skipped_ratio (ค่าตั้งต้น 50%) -> ข้อมูลไม่พอ
    ratio_trades = จำนวนเทรดที่ใช้เป็นตัวหาร (ค่าตั้งต้น = m['trades'] ; walk-forward ส่งเทรด test+train)"""
    ratio = skipped_ratio(skipped, m["trades"] if ratio_trades is None else ratio_trades)
    return ratio is not None and ratio > criteria.get("max_skipped_ratio", 0.5)


def format_report(title: str, m: dict, criteria: dict, skipped: int = 0, ratio_trades: int = None,
                  summary_override: str = None) -> str:
    """skipped = จำนวนสัญญาณที่ถูกข้ามเพราะ lot < min_lot ; ถ้าเกิน max_skipped_ratio (ค่าตั้งต้น 50%)
    ผลสรุปเป็น 'ยังสรุปไม่ได้ (ข้อมูลไม่พอ)'
    ratio_trades = ตัวหารของสัดส่วนที่ข้าม (ไม่ระบุ = m['trades']) ; walk-forward ใช้เทรด test+train
    บรรทัด 'สรุปส่วนนี้' ใช้ตัดสินเฉพาะส่วนนั้น ไม่ใช่ผลสรุปรวม (ดู overall_summary)"""
    res = evaluate_criteria(m, criteria)
    lines = [f"== {title} ==",
             f"  เทรด={m['trades']}  win rate={_pct(m['win_rate'])}  expectancy={_f(m['expectancy_r'])}R  "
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
    ratio = skipped_ratio(skipped, m["trades"] if ratio_trades is None else ratio_trades)
    insufficient = is_insufficient(m, criteria, skipped, ratio_trades)
    if skipped:
        lines.append(f"  ข้ามเทรด {skipped} ครั้งเพราะ lot ต่ำกว่า min_lot ({_pct(ratio * 100 if ratio is not None else None)} ของสัญญาณ)")
    if insufficient:
        lines.append("  คำเตือน: ผล backtest ไม่น่าเชื่อถือ ทุนไม่พอสำหรับ SL ระยะนี้")
        lines.append("  สรุปส่วนนี้: ยังสรุปไม่ได้ (ข้อมูลไม่พอ)")
    elif summary_override:
        lines.append("  สรุปส่วนนี้: " + summary_override)
    else:
        lines.append("  สรุปส่วนนี้: " + ("ผ่านทุกเกณฑ์ของส่วนนี้" if all(x["passed"] for x in res) else "ไม่ผ่านอย่างน้อยหนึ่งข้อ"))
    return "\n".join(lines)


def format_walk_forward(wf: dict, criteria: dict) -> str:
    """รายงาน walk-forward รวม: จำนวน fold ที่ใช้ได้/ถูกข้าม+เหตุผล, ตามด้วยรายงานผลรวม (ไม้ที่ข้ามนับรวม train)
    ถ้า fold ที่ใช้ได้ < min_folds -> WF ไม่ผ่าน (fold ไม่พอ)"""
    lines = [f"  fold ที่ใช้ได้ {wf['n_usable_folds']}/{wf['n_folds']} (ต้องการอย่างน้อย {wf['min_folds']})"]
    if wf["n_skipped_folds"]:
        lines.append(f"  fold ที่ถูกข้าม {wf['n_skipped_folds']} เพราะ train เทรดน้อยกว่า min_train_trades:")
        lines += [f"    - {r}" for r in wf["skipped_fold_reasons"]]
    if wf["insufficient_folds"]:
        lines.append(f"  [ไม่ผ่าน] WF: fold ไม่พอ ({wf['n_usable_folds']} < {wf['min_folds']}) ผลรวมไม่น่าเชื่อถือ")
    lines.append(format_report("Walk-forward รวม (DD ประมาณจาก R x risk%)", wf["pooled_metrics"], criteria,
                               wf["skipped_min_lot"], wf["signals_trades"],
                               "ไม่ผ่าน (fold ไม่พอ)" if wf["insufficient_folds"] else None))
    return "\n".join(lines)


def format_monte_carlo(mc: dict, criteria: dict) -> str:
    """ข้อความ Monte Carlo (ใช้ดู drawdown เท่านั้น)"""
    if mc["n_trades"] == 0:
        return "  ไม่มีเทรดให้จำลอง"
    lim = criteria["max_dd_pct"]
    return "\n".join([
        "  หมายเหตุ: ใช้ดู drawdown เท่านั้น (สลับลำดับเทรด equity ปลายทางเท่าเดิม)",
        f"  {mc['n_sims']} รอบ, {mc['n_trades']} เทรด: DD median={mc['dd_median']:.1f}% "
        f"p95={mc['dd_p95']:.1f}% P(DD>{lim}%)={mc['prob_dd_over_limit']:.1%} "
        f"[{'ผ่าน' if mc['dd_p95_pass'] else 'ไม่ผ่าน'} DD p95 <= {lim}%]"])


PASS, FAIL, UNKNOWN = "ผ่าน", "ไม่ผ่าน", "ยังสรุปไม่ได้"


def section_status(m, criteria: dict, skipped: int = 0, ratio_trades: int = None):
    """สถานะส่วนหนึ่ง: (PASS|FAIL|UNKNOWN, เหตุผล) ; m=None = ไม่ได้รัน/ไม่มีข้อมูล -> UNKNOWN
    ข้อมูลไม่พอ (ข้ามเพราะ min_lot เกินสัดส่วน) -> UNKNOWN"""
    if m is None:
        return UNKNOWN, "ไม่ได้รัน/ไม่มีข้อมูล"
    if is_insufficient(m, criteria, skipped, ratio_trades):
        return UNKNOWN, "ข้อมูลไม่พอ (ข้ามไม้เพราะ min_lot มากเกินไป)"
    bad = [x["name"] for x in evaluate_criteria(m, criteria) if not x["passed"]]
    return (FAIL, "ไม่ผ่าน: " + ", ".join(bad)) if bad else (PASS, "ผ่านทุกเกณฑ์ของส่วนนี้")


def overall_summary(full, oos, wf, criteria: dict):
    """สรุปรวมท้ายรายงาน -> (status, lines)
    full / oos = dict(metrics=..., skipped=...) หรือ None (ไม่ได้รัน) ; wf = ผลจาก walk_forward หรือ None
    ผ่านเมื่อครบทุกข้อ: ชุดเต็มผ่านเกณฑ์, OOS ผ่าน, walk-forward ผ่าน (รวมมี fold พอ), จำนวนเทรดรวม (ชุดเต็ม) >= min_trades
    มีข้อใดไม่ผ่านชัดเจน -> 'ไม่ผ่าน' ; ไม่มีข้อไม่ผ่านแต่มีข้อที่ไม่ได้รัน/ข้อมูลไม่พอ -> 'ยังสรุปไม่ได้'"""
    parts = []
    parts.append(("ชุดเต็ม", *(section_status(full["metrics"], criteria, full.get("skipped", 0)) if full else section_status(None, criteria))))
    parts.append(("OOS", *(section_status(oos["metrics"], criteria, oos.get("skipped", 0)) if oos else section_status(None, criteria))))
    if wf is None:
        parts.append(("Walk-forward", *section_status(None, criteria)))
    elif wf["insufficient_folds"]:
        parts.append(("Walk-forward", FAIL, f"fold ไม่พอ ({wf['n_usable_folds']} < {wf['min_folds']})"))
    else:
        parts.append(("Walk-forward", *section_status(wf["pooled_metrics"], criteria, wf["skipped_min_lot"], wf["signals_trades"])))
    if full:
        n, need = full["metrics"]["trades"], criteria["min_trades"]
        parts.append(("จำนวนเทรดรวม", PASS if n >= need else FAIL, f"{n} (ต้อง >= {need})"))
    else:
        parts.append(("จำนวนเทรดรวม", UNKNOWN, "ไม่ได้รัน/ไม่มีข้อมูล"))
    states = [p[1] for p in parts]
    status = FAIL if FAIL in states else (UNKNOWN if UNKNOWN in states else PASS)
    head = {PASS: "ผ่านครบทุกข้อ (ชุดเต็ม, OOS, walk-forward, เทรดรวม)",
            FAIL: "ไม่ผ่านอย่างน้อยหนึ่งข้อ",
            UNKNOWN: "ยังสรุปไม่ได้ (บางส่วนไม่ได้รัน/ข้อมูลไม่พอ ไม่นับว่าผ่าน)"}[status]
    lines = [f"สรุปรวม: {head}"] + [f"  - {n}: {st} ({why})" for n, st, why in parts]
    lines.append("  หมายเหตุ: ผ่านเกณฑ์ไม่ได้รับประกันผลในอนาคต")
    return status, lines
