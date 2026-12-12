"""รัน backtest: python run_backtest.py --csv ข้อมูล.csv [--strategy donchian_breakout] [--out out_dir]"""
import argparse
import os
import sys
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_loader import TF_MINUTES, bars_to_minutes, infer_bar_minutes, load_csv, resample_ohlc
from metrics import compute_metrics, format_report
from strategies import STRATEGIES
from strategies.sma_stack import warmup_bars
from validation import in_out_of_sample, monte_carlo, run_strategy, walk_forward

DISCLAIMER = ("หมายเหตุ: ผลนี้มาจากข้อมูลที่คุณให้ ไม่รับประกันผลในอนาคต; ค่า spread/swap ใน config "
              "เป็นตัวอย่าง ต้องแก้ตามโบรกเกอร์")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Backtest XAUUSD swing (D1/H4)")
    ap.add_argument("--csv", required=True, help="ไฟล์ CSV ที่ดาวน์โหลดเอง (Dukascopy/MT5)")
    ap.add_argument("--config", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml"))
    ap.add_argument("--strategy", choices=list(STRATEGIES) + ["all"], default="all")
    ap.add_argument("--csv-d1", default=None,
                    help="ไฟล์ D1 (ใช้กับกลยุทธ์ B ที่ --csv เป็น H4) ; ไม่ให้ = resample D1 จาก H4 เอง")
    ap.add_argument("--resample", default=None, help="รวมแท่ง เช่น 4h หรือ D (ถ้าไฟล์เป็น TF เล็กกว่า)")
    ap.add_argument("--out", default=None, help="โฟลเดอร์บันทึก trades CSV")
    a = ap.parse_args(argv)

    with open(a.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    df = load_csv(a.csv)
    if a.resample:
        df = resample_ohlc(df, a.resample)
    d1 = load_csv(a.csv_d1) if a.csv_d1 else None
    print(f"ข้อมูล: {len(df)} แท่ง {df.index[0]} -> {df.index[-1]}")
    print(DISCLAIMER)
    names = list(STRATEGIES) if a.strategy == "all" else [a.strategy]
    cap, crit = cfg["account"]["initial_capital"], cfg["criteria"]

    for name in names:
        params = cfg["strategies"][name]
        print(f"\n######## {name}  {params}")
        if name == "sma_stack":
            need = warmup_bars(params["sma_periods"])
            if len(df) <= need:
                print(f"  คำเตือน: ข้อมูล {len(df)} แท่ง <= warm-up {need} แท่ง -> ไม่มีสัญญาณเลย")
            elif len(df) < need * 2:
                print(f"  คำเตือน: ข้อมูล {len(df)} แท่ง สั้น (ต้อง > {need} แท่ง warm-up; "
                      f"เหลือช่วงมีสัญญาณเพียง {len(df) - need} แท่ง) ผลน่าเชื่อถือต่ำ")
            tf = params.get("timeframe")
            if tf:
                spacing = infer_bar_minutes(df)
                print(f"  timeframe ที่ตั้งใจ: {tf} ; คาบ base={bars_to_minutes(params['sma_periods'][0], tf)} นาที, "
                      f"slow={bars_to_minutes(params['sma_periods'][1], tf)} นาที (ระยะห่างแท่งในข้อมูล ~{spacing:.0f} นาที)")
                if abs(spacing - TF_MINUTES[tf.upper()]) > 0.5:
                    print(f"  คำเตือน: ข้อมูลไม่ใช่ {tf} (ระยะห่างแท่ง ~{spacing:.0f} นาที) คาบ SMA จะมีความหมายต่างจากที่ตั้งใจ")
                if tf.upper() == "M1":
                    print("  คำเตือน: M1 = scalping ไม่ใช่ swing; ต้นทุนสูงมากเทียบ SL ต้องใช้สเปรดจริงของโบรกเกอร์")
        full = run_strategy(df, name, params, cfg, d1=d1)
        print(format_report("ทั้งชุดข้อมูล", compute_metrics(full["trades"], cap), crit, full["skipped_min_lot"]))
        if a.out:
            os.makedirs(a.out, exist_ok=True)
            full["trades"].to_csv(os.path.join(a.out, f"trades_{name}.csv"), index=False)

        s = in_out_of_sample(df, name, params, cfg, d1=d1)
        print(f"\n-- แบ่ง IS/OOS ที่ {s['split_time']}")
        print(format_report("In-sample", s["in_sample"]["metrics"], crit, s["in_sample"]["skipped_min_lot"]))
        print(format_report("Out-of-sample", s["out_of_sample"]["metrics"], crit, s["out_of_sample"]["skipped_min_lot"]))

        wf = walk_forward(df, name, params, cfg, d1=d1)
        if wf["fallback_warning"]:
            print("\n" + wf["fallback_warning"])
        print(f"\n-- Walk-forward ({len(wf['folds'])} folds, รวมเฉพาะช่วง test)")
        for fd in wf["folds"]:
            m = fd.get("metrics")
            print(f"  test {fd['test'][0].date()}..{fd['test'][1].date()} params={fd['params']} "
                  + (f"เทรด={m['trades']} exp={m['expectancy_r']}" if m else "(ข้าม: train เทรดไม่พอ)"))
        print(format_report("Walk-forward รวม (DD จำลองจาก R x risk%)", wf["pooled_metrics"], crit, wf["skipped_min_lot"]))

        mc = monte_carlo(full["trades"]["r"].tolist(), cfg)
        print("\n-- Monte Carlo สลับลำดับเทรด")
        if mc["n_trades"] == 0:
            print("  ไม่มีเทรดให้จำลอง")
        else:
            print(f"  {mc['n_sims']} รอบ, {mc['n_trades']} เทรด: DD median={mc['dd_median']:.1f}% "
                  f"p95={mc['dd_p95']:.1f}% P(DD>{crit['max_dd_pct']}%)={mc['prob_dd_over_limit']:.1%} "
                  f"[{'ผ่าน' if mc['dd_p95_pass'] else 'ไม่ผ่าน'} DD p95 <= {crit['max_dd_pct']}%]")
            print(f"  equity ปลาย p5/median/p95 = {mc['final_p5']:.0f}/{mc['final_median']:.0f}/{mc['final_p95']:.0f}")
    print("\nคำเตือน: ทดสอบหลายกลยุทธ์/พารามิเตอร์บนข้อมูลชุดเดียวเสี่ยง overfit ให้ดู OOS/walk-forward เป็นหลัก")


if __name__ == "__main__":
    main()
