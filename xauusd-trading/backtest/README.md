# Backtest XAUUSD swing (D1/H4) ทุนเล็ก

โปรเจกต์ backtest แบบ Python สำหรับกลยุทธ์ swing ทอง (XAUUSD) บน D1/H4
ไม่ดาวน์โหลดข้อมูลเอง และไม่รับประกันกำไรใด ๆ ผลที่ได้ขึ้นกับข้อมูลและค่าใน `config.yaml` เท่านั้น

## วิธีรัน

```bash
cd xauusd-trading/backtest
pip install -r requirements.txt
pytest                      # ทดสอบโค้ด (ใช้ข้อมูลสังเคราะห์ ไม่ใช่ข้อมูลจริง)
python run_backtest.py --csv ไฟล์ของคุณ.csv                       # ทุกกลยุทธ์
python run_backtest.py --csv xauusd_d1.csv --strategy ema_trend --out out/
python run_backtest.py --csv xauusd_h1.csv --resample 4h          # รวมแท่ง H1 เป็น H4
```

## ข้อมูล

ดาวน์โหลด CSV เองจาก Dukascopy หรือ export จาก MT5 (ข้อมูลถือเป็นราคา bid) แล้วชี้ด้วย `--csv`
รองรับคอลัมน์ `Gmt time,Open,High,Low,Close,Volume` (Dukascopy) และ `<DATE> <TIME> <OPEN> ...` (MT5)

## การตั้งค่า (`config.yaml`)

- ทุน, `risk_pct` (ค่าตั้งต้น 0.5), ออนซ์ต่อ lot, `min_lot`, `lot_step`
- สเปรด, slippage, swap long/short (USD ต่อ lot ต่อคืน), triple swap วันพุธ
- ตัวคูณ ATR สำหรับ SL/TP
- ค่า spread/swap ในไฟล์เป็นค่าตัวอย่าง ต้องแก้ให้ตรงกับโบรกเกอร์ก่อนใช้

## กติกาของ engine

- signal ใช้ข้อมูลถึงแท่งที่ปิดแล้ว และเข้าที่ open ของแท่งถัดไป (ไม่มี look-ahead)
- ถ้าแท่งเดียวชนทั้ง SL และ TP ถือว่าโดน SL ก่อน
- position sizing แบบ fixed fractional ปัด lot ลง ถ้าต่ำกว่า `min_lot` จะข้ามเทรด (ตั้ง `below_min_lot: min_lot` เพื่อเข้าด้วย lot ต่ำสุด)
- ทุนเล็ก (เช่น 1000 USD) อาจข้ามเทรดเกือบทั้งหมด เพราะ SL บน D1 ห่างหลายสิบดอลลาร์ รายงานจะแจ้งจำนวนที่ข้าม

## การตรวจสอบและเกณฑ์

- In-sample / out-of-sample, walk-forward, Monte Carlo สลับลำดับเทรด
- เกณฑ์: เทรด >= 100, max drawdown <= 20%, expectancy > 0 รายงานผ่าน/ไม่ผ่านทีละข้อ
- ทดสอบหลายกลยุทธ์/พารามิเตอร์บนข้อมูลชุดเดียวเสี่ยง overfit ให้ดู OOS และ walk-forward เป็นหลัก

## ข้อจำกัด

เปิดได้ทีละ position, ออกด้วย SL/TP หรือปิดท้ายข้อมูลเท่านั้น, DD คิดจาก equity ตอนปิดเทรด (ไม่ mark-to-market), ไม่ตรวจ margin
