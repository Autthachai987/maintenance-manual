"""Engine จำลองเทรด (ทีละ 1 position)

กติกา:
- signal ที่แท่ง i คำนวณจากแท่งที่ปิดแล้วถึง i ; เข้าที่ open ของแท่ง i+1 (ไม่ look-ahead)
- ข้อมูลเป็นราคา bid ; ask = bid + spread
- SL/TP คิดจาก ATR ที่แท่ง signal ; เทียบกับ high/low ในแท่ง ถ้าชนทั้ง SL และ TP ในแท่งเดียว ถือ SL ก่อน
- gap ผ่าน SL เติมที่ open (แย่กว่า SL) ; SL เติมพร้อม slippage, TP เติมที่ระดับ TP
- swap คิดทุก rollover (เปลี่ยนวันที่ระหว่างแท่ง i และ i+1) ที่ยังถือ position ; คืนวันพุธ x3
- ถึงแท่งสุดท้ายแล้วยังถือ -> ปิดที่ close (reason EOD) โดยไม่คิด swap รอบนั้น
"""
import numpy as np
import pandas as pd

from costs import entry_price, position_size, swap_charge
from strategies.indicators import atr as calc_atr

TRADE_COLS = ["entry_time", "exit_time", "side", "lots", "entry", "exit", "sl", "tp",
              "risk_usd", "pnl", "swap", "r", "reason", "bars", "cost_usd", "cost_r"]


def run_engine(df: pd.DataFrame, signal: pd.Series, cfg: dict, atr: pd.Series = None,
               exit_signal: pd.Series = None) -> dict:
    """exit_signal (ไม่บังคับ): ที่แท่ง i ค่า -1 = ปิด long, +1 = ปิด short ที่ open แท่ง i+1
    cfg["risk"]["tp_atr_mult"] = None -> ไม่มี TP"""
    acc, cst, rk = cfg["account"], cfg["costs"], cfg["risk"]
    if atr is None:
        atr = calc_atr(df, rk["atr_period"])
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    sig = signal.reindex(df.index).fillna(0).to_numpy(int)
    xs = (np.zeros(len(df), int) if exit_signal is None
          else exit_signal.reindex(df.index).fillna(0).to_numpy(int))
    av = atr.reindex(df.index).to_numpy(float)
    days = df.index.normalize().to_numpy()
    wd = df.index.dayofweek.to_numpy()
    n = len(df)
    spread, slip = cst["spread"], cst["slippage"]

    equity = float(acc["initial_capital"])
    trades, skipped = [], 0
    pos, pending, pending_atr = None, 0, np.nan

    for i in range(n):
        if pos is None and pending != 0:
            side, a = pending, pending_atr
            pending = 0
            if np.isfinite(a) and a > 0:
                entry = entry_price(side, o[i], spread, slip)
                sl_d = rk["sl_atr_mult"] * a
                tp_d = np.inf if rk.get("tp_atr_mult") is None else rk["tp_atr_mult"] * a
                lots = position_size(equity, acc["risk_pct"], sl_d, acc["oz_per_lot"],
                                     acc["lot_step"], acc["min_lot"], acc.get("below_min_lot", "skip"))
                if lots <= 0:
                    skipped += 1
                else:
                    pos = dict(side=side, lots=lots, entry=entry, i0=i, swap=0.0,
                               sl=entry - side * sl_d, tp=entry + side * tp_d,
                               risk=lots * sl_d * acc["oz_per_lot"])
        pending = 0

        if pos is not None:
            side, gap_ok = pos["side"], i > pos["i0"]
            fill = reason = None
            if gap_ok and xs[i - 1] == -side:  # สัญญาณออกจากแท่งก่อนหน้า -> ออกที่ open
                fill, reason = (o[i] - slip, "SIG") if side == 1 else (o[i] + spread + slip, "SIG")
            elif side == 1:
                if l[i] <= pos["sl"]:
                    fill, reason = (min(pos["sl"], o[i]) if gap_ok else pos["sl"]) - slip, "SL"
                elif h[i] >= pos["tp"]:
                    fill, reason = (max(pos["tp"], o[i]) if gap_ok else pos["tp"]), "TP"
            else:
                if h[i] + spread >= pos["sl"]:
                    fill, reason = (max(pos["sl"], o[i] + spread) if gap_ok else pos["sl"]) + slip, "SL"
                elif l[i] + spread <= pos["tp"]:
                    fill, reason = (min(pos["tp"], o[i] + spread) if gap_ok else pos["tp"]), "TP"
            if fill is None and i == n - 1:
                fill, reason = (c[i] if side == 1 else c[i] + spread), "EOD"

            if fill is not None:
                gross = side * (fill - pos["entry"]) * pos["lots"] * acc["oz_per_lot"]
                pnl = gross + pos["swap"]
                # ต้นทุนสเปรด+slippage (ไม่รวม swap) ประมาณ = lots*oz*(spread + 2*slip) ; TP ไม่มี slip ขาออก
                cost = pos["lots"] * acc["oz_per_lot"] * (spread + (slip if reason == "TP" else 2 * slip))
                equity += pnl
                trades.append([df.index[pos["i0"]], df.index[i], side, pos["lots"], pos["entry"], fill,
                               pos["sl"], pos["tp"], pos["risk"], pnl, pos["swap"], pnl / pos["risk"],
                               reason, i - pos["i0"] + 1, cost, cost / pos["risk"]])
                pos = None
            elif days[i + 1] != days[i]:  # ยังถือข้าม rollover
                pos["swap"] += swap_charge(side, pos["lots"], int(wd[i]), cst)

        if pos is None:
            pending, pending_atr = sig[i], av[i]
        if equity <= 0:
            break

    tdf = pd.DataFrame(trades, columns=TRADE_COLS)
    return {"trades": tdf, "skipped_min_lot": skipped, "final_equity": equity}
