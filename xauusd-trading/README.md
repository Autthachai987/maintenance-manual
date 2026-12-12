# XAUUSD สำหรับทุนเล็ก: คู่มือ แผนภาพ และชุด backtest

โครงการนี้รวมคู่มือเทรดทองคำ (XAUUSD) สี่กลยุทธ์ A–D (A–C swing บน D1/H4, D เป็น M1 intraday/scalping) พร้อมแผนภาพ ใบคำนวณ lot และโปรแกรม backtest ภาษา Python สำหรับทดสอบกลยุทธ์ก่อนใช้เงินจริง

## คำเตือนความเสี่ยง (โปรดอ่านก่อน)

- เนื้อหาเป็นข้อมูลเพื่อการศึกษา **ไม่ใช่คำแนะนำการลงทุน** และ **ไม่รับประกันกำไรใด ๆ**
- การเทรดด้วยเลเวอเรจเสี่ยงสูง อาจเสียเงินทั้งหมดในบัญชี
- กลยุทธ์ทั้งหมดเป็นสมมติฐานที่ **ยังไม่เคยรันกับข้อมูลจริง** ผลทดสอบที่มีอยู่ในโครงการทั้งหมดใช้ข้อมูลสังเคราะห์
- ค่าตั้งต้นทุกตัว (สเปรด swap คาบอินดิเคเตอร์ เกณฑ์ผ่าน) เป็นตัวอย่าง ต้องปรับให้ตรงกับโบรกเกอร์และข้อมูลของคุณเอง

## สารบัญ

เอกสาร
- [docs/README.md](docs/README.md) ภาพรวมและสารบัญคู่มือ
- [docs/01-พื้นฐาน.md](docs/01-พื้นฐาน.md) ลักษณะของ XAUUSD, lot, สเปรด, swap, gap
- [docs/02-เซสชันและข่าว.md](docs/02-เซสชันและข่าว.md) ช่วงเวลาตลาดและข่าวสำคัญ
- [docs/03-บริหารความเสี่ยง.md](docs/03-บริหารความเสี่ยง.md) ขนาดสถานะและความเสี่ยงต่อไม้
- [docs/04-กลยุทธ์.md](docs/04-กลยุทธ์.md) กลยุทธ์ A–D
- [docs/05-backtest-และเกณฑ์ผ่าน.md](docs/05-backtest-และเกณฑ์ผ่าน.md) วิธีทดสอบและเกณฑ์ผ่าน
- [docs/06-trading-journal.md](docs/06-trading-journal.md) แบบฟอร์มบันทึกการเทรด

แผนภาพและเครื่องมือ (diagrams/)
- [diagrams/fig1-entry-exit-flow.svg](diagrams/fig1-entry-exit-flow.svg) ผังเข้า/ออก
- [diagrams/fig2-sessions.svg](diagrams/fig2-sessions.svg) เซสชันตลาด
- [diagrams/tab1-technique-by-market.html](diagrams/tab1-technique-by-market.html) ตารางเทคนิคตามสภาพตลาด
- [diagrams/form1-lot-calculator.html](diagrams/form1-lot-calculator.html) ใบคำนวณ lot

โปรแกรม backtest
- [backtest/README.md](backtest/README.md) วิธีรัน ข้อมูลที่ต้องเตรียม และการตั้งค่า

## ลำดับเริ่มใช้

1. อ่านคำเตือนความเสี่ยงด้านบนและใน [docs/README.md](docs/README.md)
2. อ่านเรื่องบริหารความเสี่ยงใน [docs/03-บริหารความเสี่ยง.md](docs/03-บริหารความเสี่ยง.md)
3. เปิด [diagrams/form1-lot-calculator.html](diagrams/form1-lot-calculator.html) เพื่อลองคำนวณ lot
4. ตรวจสเปกบัญชีจริงกับโบรกเกอร์ แล้วแก้ค่าใน [backtest/config.yaml](backtest/config.yaml) ให้ตรง
5. เตรียมข้อมูลจริงตามกลยุทธ์ที่เลือก แล้วรัน backtest ตาม [backtest/README.md](backtest/README.md)

   | กลยุทธ์ | ไทม์เฟรมของข้อมูล |
   |---|---|
   | A (`donchian_breakout`) | D1 |
   | B (`pullback_in_trend`) | H4 (`--csv`) + D1 (`--csv-d1`) |
   | C (`range_breakout`) | D1 |
   | D (`sma_stack`) | M1 |

   ตัวอย่างคำสั่ง (เริ่มจากโฟลเดอร์รากโปรเจกต์นี้ แล้ว `cd backtest` และ `pip install -r requirements.txt`)

   ```bash
   cd backtest
   python run_backtest.py --csv ไฟล์ของคุณ.csv --strategy donchian_breakout --out out/
   ```

   ดูแฟล็กอื่น (`--csv-d1`, `--resample`, `--no-validation`) ใน backtest/README.md และเกณฑ์ผ่านใน [docs/05-backtest-และเกณฑ์ผ่าน.md](docs/05-backtest-และเกณฑ์ผ่าน.md)
6. ผ่านเกณฑ์แล้วจึง paper trade อย่างน้อย 3 เดือนและอย่างน้อย 50 เทรด พร้อมบันทึก journal ตาม [docs/06-trading-journal.md](docs/06-trading-journal.md) ก่อนเริ่มทุนน้อย

## สิ่งที่ผู้ใช้ต้องทำเอง

- เปิดตรวจลิงก์อ้างอิงเรื่อง real yield ใน [docs/02-เซสชันและข่าว.md](docs/02-เซสชันและข่าว.md) (ยังไม่ได้เปิดตรวจ)
- ตรวจสเปกโบรกเกอร์: `oz_per_lot`, `min_lot`, `lot_step`, สเปรด, slippage, swap, วัน triple swap, เวลา rollover (ค่าตั้งต้น 22:00 UTC เป็นเพียงตัวอย่าง และต้องเลื่อนตาม DST) และเขตเวลาของไฟล์ข้อมูล
- ตรวจเวลาเซสชันและเวลาข่าวกับปฏิทินทางการ เพราะเลื่อนตาม DST
