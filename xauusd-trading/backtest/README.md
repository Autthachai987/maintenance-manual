# Backtest XAUUSD (D1/H4 swing และ M1) ทุนเล็ก

โปรเจกต์ backtest แบบ Python สำหรับกลยุทธ์ทอง (XAUUSD) บน D1/H4 (swing) และ M1 (กลยุทธ์ D `sma_stack` ซึ่งเป็นสไตล์ scalping)
ไม่ดาวน์โหลดข้อมูลเอง และไม่รับประกันกำไรใด ๆ ผลที่ได้ขึ้นกับข้อมูลและค่าใน `config.yaml` เท่านั้น

## วิธีรัน

```bash
cd xauusd-trading/backtest
pip install -r requirements.txt
pytest                      # ทดสอบโค้ด (ใช้ข้อมูลสังเคราะห์ ไม่ใช่ข้อมูลจริง)
# ระบุ --strategy ให้ตรงกับ timeframe ของไฟล์เสมอ (ไฟล์เดียวใช้กับทุกกลยุทธ์ไม่ได้ เพราะแต่ละกลยุทธ์ใช้ไทม์เฟรมต่างกัน)
python run_backtest.py --csv xauusd_d1.csv --strategy donchian_breakout --out out/     # A: D1
python run_backtest.py --csv xauusd_d1.csv --strategy range_breakout                   # C: D1
python run_backtest.py --csv xauusd_h4.csv --csv-d1 xauusd_d1.csv --strategy pullback_in_trend   # B: H4 + D1
python run_backtest.py --csv xauusd_m1.csv --strategy sma_stack                        # D: M1
python run_backtest.py --csv xauusd_d1.csv --strategy donchian_breakout --no-validation  # เฉพาะชุดเต็ม (ข้าม IS/OOS, WF, MC)
python run_backtest.py --csv xauusd_h1.csv --resample 4h          # รวมแท่ง H1 เป็น H4
```

## ข้อมูลที่ต้องเตรียมแยกตามกลยุทธ์

| กลยุทธ์ | ชื่อใน config | ไฟล์ที่ต้องเตรียม |
|---|---|---|
| A | `donchian_breakout` | D1 (`--csv d1.csv`) |
| B | `pullback_in_trend` | **H4** (`--csv h4.csv`) + ไฟล์ D1 (`--csv-d1 d1.csv`) ; ถ้าไม่ให้ `--csv-d1` จะ resample D1 จาก H4 เอง (เส้นแบ่งวันตามเวลาใน H4) |
| C | `range_breakout` | D1 (`--csv d1.csv`) |
| D | `sma_stack` | M1 |

รันทีละกลยุทธ์ (`--strategy`) เมื่อใช้ไฟล์ต่างไทม์เฟรม ; B ใช้ D1 เฉพาะแท่งที่ปิดแล้ว ณ เวลาปิดของแท่ง H4 ที่ให้สัญญาณ
(D1 เปิดเวลา t ถือว่าปิดที่ t+1 วัน) ; walk-forward ของ B ตั้งเป็นแท่ง H4 (2250/750) ส่วน A/C เป็นแท่ง D1 (375/125)

## ข้อมูล

ดาวน์โหลด CSV เองจาก Dukascopy หรือ export จาก MT5 (ข้อมูลถือเป็นราคา bid) แล้วชี้ด้วย `--csv`
รองรับคอลัมน์ `Gmt time,Open,High,Low,Close,Volume` (Dukascopy) และ `<DATE> <TIME> <OPEN> ...` (MT5)

## การตั้งค่า (`config.yaml`)

- ทุน, `risk_pct` (ค่าตั้งต้น 0.5), ออนซ์ต่อ lot, `min_lot`, `lot_step`
- สเปรด, slippage, swap long/short (USD ต่อ lot ต่อคืน), triple swap วันพุธ, `costs.rollover_hour_utc` (ค่าตั้งต้น 22)
- `data.gap_warn_bars` (ค่าตั้งต้น 120 แท่ง ; D1 ใช้ `gap_warn_bars_daily` = 5) เกณฑ์เตือนช่องว่างข้อมูล
- `validation.walk_forward.min_folds` (ค่าตั้งต้น 2), `min_train_trades` (ค่าตั้งต้น 20)
- ตัวคูณ ATR สำหรับ SL/TP
- ค่า spread/swap ในไฟล์เป็นค่าตัวอย่าง ต้องแก้ให้ตรงกับโบรกเกอร์ก่อนใช้

## กติกาของ engine

- signal ใช้ข้อมูลถึงแท่งที่ปิดแล้ว และเข้าที่ open ของแท่งถัดไป (ไม่มี look-ahead)
- ถ้าแท่งเดียวชนทั้ง SL และ TP ถือว่าโดน SL ก่อน
- position sizing แบบ fixed fractional ปัด lot ลง ถ้าต่ำกว่า `min_lot` จะข้ามเทรด (ตั้ง `below_min_lot: min_lot` เพื่อเข้าด้วย lot ต่ำสุด)
- swap / rollover: ข้อมูล intraday (M1/H1/H4) นับ 1 คืนเมื่อถือข้ามเวลา `costs.rollover_hour_utc` (UTC) ;
  rollover ของวันพุธ = x3 ; เสาร์-อาทิตย์ไม่คิด. ค่า 22 เป็นเพียงตัวอย่าง ต้องตรวจกับโบรกเกอร์ และต้องเลื่อนตาม DST
  **หมายเหตุข้อมูล D1:** ไม่มีเวลาในวัน จึงคงนับตามวันที่เดิม (เปลี่ยนวันที่ระหว่างแท่ง = 1 คืน, แท่งวันพุธ = x3
  โดยไม่ใช้ `rollover_hour_utc`) ซึ่งเป็นการประมาณ
- เวลาในไฟล์ที่มี tz/offset จะแปลงเป็น UTC แล้วทิ้ง tz ; เวลาที่ไม่มี tz ถือว่าเป็น UTC/GMT อยู่แล้ว (Dukascopy = GMT)
- ปิดท้ายข้อมูล (EOD) ปิดที่ close โดยไม่คิด slippage ขาออกและไม่คิด swap รอบสุดท้าย (ไม่นับใน `cost_usd`/`cost_r`)
- ทุนเล็ก (เช่น 1000 USD) อาจข้ามเทรดเกือบทั้งหมด เพราะ SL บน D1 ห่างหลายสิบดอลลาร์ รายงานจะแจ้งจำนวนที่ข้าม

## การตรวจสอบและเกณฑ์

- In-sample / out-of-sample, walk-forward, Monte Carlo สลับลำดับเทรด
- เกณฑ์: เทรด >= 100, max drawdown <= 20%, expectancy > 0 รายงานผ่าน/ไม่ผ่านทีละข้อ
- **สรุปรวมท้ายรายงาน** "ผ่านครบทุกข้อ" เมื่อครบ 4 ข้อ: ชุดเต็มผ่านเกณฑ์, OOS ผ่าน, walk-forward ผ่าน, จำนวนเทรดรวม >= `min_trades` ;
  มีข้อไม่ผ่านชัดเจน = "ไม่ผ่าน" ; ส่วนที่ไม่ได้รัน หรือข้อมูลไม่พอ = "ยังสรุปไม่ได้" (ไม่นับว่าผ่าน)
  `--no-validation` ทำให้สรุปรวมไม่มีทางเป็น "ผ่านครบทุกข้อ" (อย่างมากเป็น "ยังสรุปไม่ได้" ถ้าชุดเต็มยังไม่มีข้อที่ไม่ผ่านชัดเจน)
  ; `--strategy all` กับไฟล์เดียวจะพิมพ์คำเตือนว่าข้อมูลต้องตรง timeframe ของแต่ละกลยุทธ์
  บรรทัด "สรุปส่วนนี้" ในแต่ละส่วนใช้ตัดสินเฉพาะส่วนนั้น ไม่ใช่ผลสรุปรวม
- walk-forward: fold ที่ train เทรด < `min_train_trades` ถูกข้าม (รายงานจำนวนและเหตุผล) ; ต้องมี fold ที่ใช้ได้ >= `min_folds`
  มิฉะนั้น WF = ไม่ผ่าน (fold ไม่พอ) ; สัดส่วนไม้ที่ข้ามเพราะ `min_lot` นับรวมช่วง train ด้วย (เกิน 50% = "ยังสรุปไม่ได้ (ข้อมูลไม่พอ)")
- Monte Carlo ใช้ดู drawdown เท่านั้น (สลับลำดับเทรด equity ปลายทางเท่าเดิม)
- ช่องว่างข้อมูล: รายงานจำนวนช่องว่างและช่องว่างยาวสุดเทียบระยะแท่งที่พบบ่อยสุด (ไม่นับเสาร์-อาทิตย์) เตือนเมื่อเกิน `data.gap_warn_bars`
  (M1 ของทองมักมีช่วงพักรายวันราว 1 ชม. ซึ่งจะนับเป็นช่องว่างปกติ)
- วิธีคำนวณ drawdown: คิดจาก equity ตอน "ปิดเทรด" เท่านั้น (ไม่ mark-to-market ระหว่างถือ) จึงอาจต่ำกว่า DD จริงระหว่างถือ ;
  DD ของ walk-forward เป็นค่าประมาณจาก R x risk% (compounding) ไม่ใช่ equity จริงจาก engine
- ทดสอบหลายกลยุทธ์/พารามิเตอร์บนข้อมูลชุดเดียวเสี่ยง overfit ให้ดู OOS และ walk-forward เป็นหลัก

## ข้อจำกัด

เปิดได้ทีละ position, ออกด้วย SL/TP, สัญญาณออกของกลยุทธ์ (เช่น Donchian exit, SMA13 ตัดสวน, close กลับเข้ากรอบของ C)
หรือปิดท้ายข้อมูล (EOD), DD คิดจาก equity ตอนปิดเทรด (ไม่ mark-to-market), ไม่ตรวจ margin

## กลยุทธ์ D: sma_stack (M1) - คำเตือนสำคัญ
- เป็นสมมติฐานที่ต้อง backtest ยังไม่ได้ทดสอบกับ XAUUSD ; ผู้ใช้กำหนดให้ใช้ไทม์เฟรม **M1 เท่านั้น**
- **M1 เป็นสไตล์ scalping ไม่ใช่ swing (D1/H4) ที่ผู้ใช้เลือกไว้ตอนแรก** : ATR M1 เล็ก SL แคบ ทำให้สเปรด+slippage
  กินสัดส่วนสูงมากของ 1R (รายงานแสดง "ต้นทุน ... R/เทรด") ค่า spread/slippage ใน `config.yaml` เป็นตัวอย่าง
  ต้องใช้ข้อมูลสเปรดจริงของโบรกเกอร์ก่อนเชื่อผลใด ๆ
- คาบ SMA = จำนวนแท่ง M1 : 1440 = 1 วัน, 720 = 12 ชั่วโมง ; warm-up 1440 แท่ง (ไม่มีสัญญาณช่วงนี้)
- swap คิดเฉพาะเมื่อถือข้าม rollover (`costs.rollover_hour_utc`) ; walk-forward ของ sma_stack ใช้ train/test เป็นแท่ง M1 แยกใน
  `validation.walk_forward.per_strategy` ; รันตัวอย่าง: `python run_backtest.py --csv xauusd_m1.csv --strategy sma_stack`
- ข้อมูล ~500k แท่ง (~1.4 ปี คิดจาก ~359,000 แท่ง/ปี) ได้ walk-forward 7 fold (train 150000 / test 50000) และรันได้ในเวลาไม่กี่วินาที (signal เป็น vectorized, engine วนทีละแท่ง) ดู `tests/test_sma_stack_m1.py`
