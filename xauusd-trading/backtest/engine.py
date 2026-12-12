"""Engine จำลองเทรด (ทีละ 1 position)

กติกา:
- signal ที่แท่ง i คำนวณจากแท่งที่ปิดแล้วถึง i ; เข้าที่ open ของแท่ง i+1 (ไม่ look-ahead)
- ข้อมูลเป็นราคา bid ; ask = bid + spread
- SL/TP คิดจาก ATR ที่แท่ง signal ; เทียบกับ high/low ในแท่ง ถ้าชนทั้ง SL และ TP ในแท่งเดียว ถือ SL ก่อน
- gap ผ่าน SL เติมที่ open (แย่กว่า SL) ; SL เติมพร้อม slippage, TP เติมที่ระดับ TP
- swap คิดทุกครั้งที่ถือข้าม rollover ; คืนที่ข้าม rollover ของวันพุธ x3
    ข้อมูล intraday (ระยะแท่ง < 1 วัน): rollover จริงที่เวลา costs.rollover_hour_utc (UTC, ค่าตั้งต้น 22)
      นับทุก rollover ที่อยู่ระหว่างแท่ง i กับ i+1 (เฉพาะวันจันทร์-ศุกร์ ; เสาร์-อาทิตย์ไม่คิด) ;
      วันของ rollover = วันที่ตามปฏิทิน UTC ของเวลา rollover นั้น (พุธ 22:00 UTC = x3)
    ข้อมูล D1 (ระยะแท่ง >= 1 วัน): คงนับตามวันที่เดิม = เปลี่ยนวันที่ระหว่างแท่ง i และ i+1 ใช้วันของแท่ง i
- ถึงแท่งสุดท้ายแล้วยังถือ -> ปิดที่ close (reason EOD) โดยไม่คิด swap รอบนั้น และไม่คิด slippage ขาออก
"""
import numpy as np
import pandas as pd

from data_loader import infer_bar_minutes
from costs import entry_price, position_size, swap_charge
from strategies.indicators import atr as calc_atr

TRADE_COLS = ["entry_time", "exit_time", "side", "lots", "entry", "exit", "sl", "tp",
              "risk_usd", "pnl", "swap", "r", "reason", "bars", "cost_usd", "cost_r"]


def run_engine(df: pd.DataFrame, signal: pd.Series, cfg: dict, atr: pd.Series = None,
               exit_signal: pd.Series = None, levels: pd.DataFrame = None) -> dict:
    """exit_signal (ไม่บังคับ): ที่แท่ง i ค่า -1 = ปิด long, +1 = ปิด short ที่ open แท่ง i+1
    cfg["risk"]["tp_atr_mult"] = None -> ไม่มี TP
    levels (ไม่บังคับ, กลยุทธ์ B/C): DataFrame คอลัมน์ 'sl' = ราคา SL ที่แท่งสัญญาณ, 'xl' = ระดับ "ตรึง" สำหรับออกเมื่อ
      close กลับเข้ามา (long: close <= xl, short: close >= xl -> ออกที่ open แท่งถัดไป ; NaN = ไม่ใช้)
      เมื่อมี levels: ระยะ SL = |ราคาเข้า - sl| (R), TP = cfg["risk"]["tp_r"] x R (None = ไม่มี TP)
      ถ้า sl อยู่ผิดฝั่งของราคาเข้า (ระยะ <= 0) ข้ามไม้นั้น"""
    acc, cst, rk = cfg["account"], cfg["costs"], cfg["risk"]
    if atr is None:
        atr = calc_atr(df, rk["atr_period"])
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    sig = signal.reindex(df.index).fillna(0).to_numpy(int)
    xs = (np.zeros(len(df), int) if exit_signal is None
          else exit_signal.reindex(df.index).fillna(0).to_numpy(int))
    av = atr.reindex(df.index).to_numpy(float)
    lv_sl = lv_xl = None
    if levels is not None:
        lv = levels.reindex(df.index)
        lv_sl = lv["sl"].to_numpy(float)
        lv_xl = lv["xl"].to_numpy(float) if "xl" in lv.columns else np.full(len(df), np.nan)
    wd = df.index.dayofweek.to_numpy()
    bar_min = infer_bar_minutes(df)
    daily = bar_min == bar_min and bar_min >= 1440 - 0.5  # D1: นับ swap ตามวันที่ ; อื่น ๆ: ตาม rollover จริง
    shift = pd.Timedelta(0) if daily else pd.Timedelta(hours=float(cst.get("rollover_hour_utc", 22)))
    # เลขวัน (นับจาก epoch) ของ "วัน rollover": intraday เลื่อนเวลาถอยหลัง rollover_hour แล้วตัดเป็นวัน
    days = (df.index - shift).to_numpy().astype("datetime64[D]").astype(np.int64)
    n = len(df)
    spread, slip = cst["spread"], cst["slippage"]

    equity = float(acc["initial_capital"])
    trades, skipped = [], 0
    pos, pending, pending_atr = None, 0, np.nan
    pending_sl = pending_xl = np.nan

    for i in range(n):
        if pos is None and pending != 0:
            side, a = pending, pending_atr
            pending = 0
            ok = np.isfinite(pending_sl) if lv_sl is not None else (np.isfinite(a) and a > 0)
            if ok:
                entry = entry_price(side, o[i], spread, slip)
                if lv_sl is not None:
                    sl_d = side * (entry - pending_sl)
                    tp_d = np.inf if rk.get("tp_r") is None else rk["tp_r"] * sl_d
                else:
                    sl_d = rk["sl_atr_mult"] * a
                    tp_d = np.inf if rk.get("tp_atr_mult") is None else rk["tp_atr_mult"] * a
            if ok and sl_d > 0:
                lots = position_size(equity, acc["risk_pct"], sl_d, acc["oz_per_lot"],
                                     acc["lot_step"], acc["min_lot"], acc.get("below_min_lot", "skip"))
                if lots <= 0:
                    skipped += 1
                else:
                    pos = dict(side=side, lots=lots, entry=entry, i0=i, swap=0.0,
                               sl=entry - side * sl_d, tp=entry + side * tp_d,
                               risk=lots * sl_d * acc["oz_per_lot"], xl=pending_xl, xf=False)
        pending = 0

        if pos is not None:
            side, gap_ok = pos["side"], i > pos["i0"]
            fill = reason = None
            if gap_ok and (xs[i - 1] == -side or pos["xf"]):  # สัญญาณออกจากแท่งก่อนหน้า -> ออกที่ open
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
                # ต้นทุนสเปรด+slippage (ไม่รวม swap) ประมาณ = lots*oz*(spread + 2*slip) ; TP/EOD ไม่มี slip ขาออก
                cost = pos["lots"] * acc["oz_per_lot"] * (spread + (slip if reason in ("TP", "EOD") else 2 * slip))
                equity += pnl
                trades.append([df.index[pos["i0"]], df.index[i], side, pos["lots"], pos["entry"], fill,
                               pos["sl"], pos["tp"], pos["risk"], pnl, pos["swap"], pnl / pos["risk"],
                               reason, i - pos["i0"] + 1, cost, cost / pos["risk"]])
                pos = None
            else:
                if np.isfinite(pos["xl"]) and (c[i] <= pos["xl"] if side == 1 else c[i] >= pos["xl"]):
                    pos["xf"] = True  # close กลับเข้ากรอบที่ตรึง -> ออกที่ open แท่งถัดไป
                if days[i + 1] != days[i]:  # ยังถือข้าม rollover
                    if daily:
                        pos["swap"] += swap_charge(side, pos["lots"], int(wd[i]), cst)
                    else:
                        for d in range(int(days[i]) + 1, int(days[i + 1]) + 1):
                            w = (d + 3) % 7  # 1970-01-01 = พฤหัส ; 0=จันทร์
                            if w < 5:  # เสาร์-อาทิตย์ไม่คิด swap
                                pos["swap"] += swap_charge(side, pos["lots"], w, cst)

        if pos is None:
            pending, pending_atr = sig[i], av[i]
            if lv_sl is not None:
                pending_sl, pending_xl = lv_sl[i], lv_xl[i]
        if equity <= 0:
            break

    tdf = pd.DataFrame(trades, columns=TRADE_COLS)
    return {"trades": tdf, "skipped_min_lot": skipped, "final_equity": equity}
