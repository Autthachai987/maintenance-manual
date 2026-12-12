"""อ่าน CSV OHLC ที่ผู้ใช้ดาวน์โหลดเองจาก Dukascopy / MT5 (ไม่ดาวน์โหลดข้อมูลเอง)

รองรับ:
- Dukascopy: คอลัมน์ 'Gmt time,Open,High,Low,Close,Volume' เวลาแบบ 01.01.2020 00:00:00.000
- MT5 export: '<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>...' หรือคอลัมน์ time รวม
คืน DataFrame index = DatetimeIndex (ไม่มี tz = UTC), คอลัมน์ open high low close (+ volume ถ้ามี)
ข้อมูลถือเป็นราคา bid
เวลาที่มี tz/offset (เช่น +02:00) จะแปลงเป็น UTC แล้วทิ้ง tz ; เวลาที่ไม่มี tz ถือว่าเป็น UTC/GMT อยู่แล้ว
"""
import re
import numpy as np
import pandas as pd

_TIME_NAMES = ["gmt time", "time", "datetime", "date", "timestamp", "local time"]


def _norm(c: str) -> str:
    return re.sub(r"[<>]", "", str(c)).strip().lower()


_GMT_SUFFIX = re.compile(r"\s*(?:GMT|UTC)\s*([+-])(\d{2}):?(\d{2})\s*$", re.IGNORECASE)


def _to_utc_naive(ts_text: pd.Series, dayfirst: bool) -> pd.DatetimeIndex:
    """แปลงข้อความเวลา -> DatetimeIndex แบบ UTC ไม่มี tz ; ถ้ามี tz/offset ให้แปลงเป็น UTC ก่อนทิ้ง tz"""
    # "GMT+0200"/"UTC-0500" pandas อ่านแบบ POSIX (เครื่องหมายกลับด้าน) -> แปลงเป็น ISO "+02:00" ก่อน
    ts_text = ts_text.str.replace(_GMT_SUFFIX, r"\1\2:\3", regex=True)
    try:
        idx = pd.to_datetime(ts_text, dayfirst=dayfirst, format="mixed")
    except ValueError:  # offset ปนกันหลายค่า -> ต้องแปลงเป็น UTC ตอน parse
        idx = pd.to_datetime(ts_text, dayfirst=dayfirst, format="mixed", utc=True)
    if idx.dtype == object:
        idx = pd.to_datetime(ts_text, dayfirst=dayfirst, format="mixed", utc=True)
    idx = pd.DatetimeIndex(idx)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return idx


def load_csv(path: str, drop_flat: bool = True) -> pd.DataFrame:
    # เดา delimiter จากบรรทัดแรก แล้วใช้ C engine (เร็วกว่ามากสำหรับ M1 ~500k แถว)
    with open(path, encoding="utf-8-sig") as fh:
        head = fh.readline()
    sep = "\t" if head.count("\t") >= 3 else (";" if head.count(";") >= 3 else ",")
    try:
        raw = pd.read_csv(path, sep=sep, encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        raise ValueError(f"ไฟล์ CSV ว่างเปล่า ไม่มีทั้งหัวคอลัมน์และข้อมูล: {path}") from None
    raw.columns = [_norm(c) for c in raw.columns]
    if raw.empty:
        raise ValueError(f"ไฟล์ CSV มีแต่หัวคอลัมน์ ไม่มีแถวข้อมูล (คอลัมน์: {list(raw.columns)}) "
                         f"กรุณาตรวจว่าดาวน์โหลดข้อมูลครบ: {path}")

    if "date" in raw.columns and "time" in raw.columns:  # MT5 แยกวัน/เวลา
        ts_text = raw["date"].astype(str) + " " + raw["time"].astype(str)
    else:
        col = next((c for c in _TIME_NAMES if c in raw.columns), None)
        if col is None:
            raise ValueError(f"ไม่พบคอลัมน์เวลา; คอลัมน์ที่มี: {list(raw.columns)}")
        ts_text = raw[col].astype(str)

    dayfirst = bool(re.match(r"^\d{2}\.\d{2}\.\d{4}", ts_text.iloc[0]))
    idx = _to_utc_naive(ts_text, dayfirst)

    vol_col = next((c for c in ("volume", "tickvol", "tick_volume", "vol") if c in raw.columns), None)
    cols = {}
    for name in ("open", "high", "low", "close"):
        if name not in raw.columns:
            raise ValueError(f"ไม่พบคอลัมน์ {name}")
        cols[name] = pd.to_numeric(raw[name], errors="coerce")
    if vol_col:
        cols["volume"] = pd.to_numeric(raw[vol_col], errors="coerce")
    df = pd.DataFrame(cols)
    df.index = pd.DatetimeIndex(idx, name="time")

    df = df[~df.index.duplicated(keep="first")].sort_index()
    df = df.dropna(subset=["open", "high", "low", "close"])
    if df.empty:
        raise ValueError("ไม่มีแถวข้อมูลราคาที่ใช้ได้เลย (ค่า OHLC ว่างหรืออ่านเป็นตัวเลขไม่ได้ทั้งหมด)")
    if drop_flat and "volume" in df.columns:
        flat = (df["volume"] == 0) & (df["open"] == df["close"]) & (df["high"] == df["low"])
        df = df[~flat]
    bad = (df["high"] < df[["open", "close", "low"]].max(axis=1)) | (df["low"] > df[["open", "close", "high"]].min(axis=1))
    if bad.any():
        raise ValueError(f"ข้อมูล OHLC ผิดปกติ {int(bad.sum())} แท่ง (เช่น {df.index[bad][0]})")
    return df


def resample_ohlc(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """รวมแท่งเล็กเป็นแท่งใหญ่ เช่น H1 -> 'D' หรือ '4h' (ใช้เมื่อโหลด H1 มาเอง)"""
    agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
    if "volume" in df.columns:
        agg["volume"] = "sum"
    return df.resample(rule).agg(agg).dropna(subset=["open", "close"])


TF_MINUTES = {"M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 60, "H4": 240, "D1": 1440}


def bars_to_minutes(n_bars: int, timeframe: str) -> int:
    """จำนวนแท่ง -> นาที เช่น 1440 แท่ง M1 = 1440 นาที = 1 วัน ; 720 แท่ง M1 = 12 ชม."""
    return int(n_bars) * TF_MINUTES[timeframe.upper()]


def infer_bar_minutes(df: pd.DataFrame) -> float:
    """ระยะห่างแท่งทั่วไป (นาที) = mode ของส่วนต่างเวลา (ทนช่องว่าง/วันหยุดที่ทำให้ median เพี้ยน)
    ถ้ามี mode หลายค่าเท่ากัน เลือกค่าที่เล็กสุด"""
    if len(df) < 2:
        return float("nan")
    d = df.index.to_series().diff().dropna()
    return float(d.mode().min().total_seconds() / 60.0)


def _weekend_minutes(a: pd.Timestamp, b: pd.Timestamp) -> float:
    """นาทีของเสาร์-อาทิตย์ (00:00 เสาร์ - 00:00 จันทร์ UTC) ที่ซ้อนกับช่วง (a, b)"""
    tot, d = 0.0, a.normalize()
    while d < b:
        if d.dayofweek >= 5:
            lo, hi = max(a, d), min(b, d + pd.Timedelta(days=1))
            if hi > lo:
                tot += (hi - lo).total_seconds() / 60.0
        d += pd.Timedelta(days=1)
    return tot


def gap_report(df: pd.DataFrame, expected_minutes: float = None) -> dict:
    """ตรวจช่องว่างเทียบระยะแท่งที่คาดไว้ (ค่าตั้งต้น = infer_bar_minutes)
    ช่องว่าง = ระยะระหว่างแท่งติดกัน > 1.5 x ระยะที่คาด (ขาดอย่างน้อย 1 แท่ง)
    ไม่นับปิดสุดสัปดาห์: ช่วงจากศุกร์ไปอาทิตย์/จันทร์ (ไม่เกิน 4 วัน) ถือเป็นวันหยุดปกติ
    คืน dict: expected_minutes, n_gaps, max_gap_bars (จำนวนแท่งที่ขาดมากสุด), max_gap_minutes, max_gap_start,
    missing_bars (รวมทุกช่องว่าง)"""
    exp = infer_bar_minutes(df) if expected_minutes is None else float(expected_minutes)
    out = {"expected_minutes": exp, "n_gaps": 0, "max_gap_bars": 0, "max_gap_minutes": 0.0,
           "max_gap_start": None, "missing_bars": 0}
    if len(df) < 2 or not exp or exp != exp:
        return out
    t = df.index
    dm = (t[1:] - t[:-1]).total_seconds().to_numpy() / 60.0
    if exp >= 1440 - 0.5:  # D1+: แท่งที่ขาด = วันทำการ (จันทร์-ศุกร์) ที่อยู่ระหว่างแท่งติดกัน
        d0 = t[:-1].normalize().to_numpy().astype("datetime64[D]") + np.timedelta64(1, "D")
        d1 = t[1:].normalize().to_numpy().astype("datetime64[D]")
        miss_all = np.where(d1 > d0, np.busday_count(d0, d1), 0)
        gap = miss_all >= 1
        missing = miss_all[gap]
    else:
        prev_wd, next_wd = t[:-1].dayofweek.to_numpy(), t[1:].dayofweek.to_numpy()
        weekend = (prev_wd == 4) & np.isin(next_wd, (6, 0)) & (dm <= 4 * 1440)
        gap = (dm > 1.5 * exp) & ~weekend
        # หักเสาร์-อาทิตย์ (ทั้งวัน UTC) ที่อยู่ในช่องว่างออกก่อนนับแท่งที่ขาด
        dm = dm - np.array([_weekend_minutes(a, b) for a, b in zip(t[:-1], t[1:])]) * (dm > 1.5 * exp) \
            if (dm > 1.5 * exp).any() else dm
        gap = (dm > 1.5 * exp) & ~weekend
        missing = np.rint(dm[gap] / exp).astype(int) - 1
    if not gap.any():
        return out
    k = int(np.argmax(missing))
    out.update(n_gaps=int(gap.sum()), max_gap_bars=int(missing[k]), missing_bars=int(missing.sum()),
               max_gap_minutes=float(dm[gap][k]), max_gap_start=t[:-1][gap][k])
    return out


def format_gap_report(g: dict, warn_bars: int) -> list:
    """ข้อความรายงานช่องว่าง (คืน list บรรทัด) ; เตือนเมื่อช่องว่างยาวสุด > warn_bars แท่ง"""
    if g["n_gaps"] == 0:
        return [f"ช่องว่างข้อมูล: ไม่พบ (ระยะแท่งที่คาด ~{g['expected_minutes']:.0f} นาที ไม่นับเสาร์-อาทิตย์)"]
    lines = [f"ช่องว่างข้อมูล: {g['n_gaps']} จุด ขาดรวม {g['missing_bars']} แท่ง ; ยาวสุด {g['max_gap_bars']} แท่ง "
             f"({g['max_gap_minutes']:.0f} นาที) เริ่มหลัง {g['max_gap_start']} "
             f"(ระยะแท่งที่คาด ~{g['expected_minutes']:.0f} นาที ไม่นับเสาร์-อาทิตย์)"]
    if g["max_gap_bars"] > warn_bars:
        lines.append(f"  คำเตือน: ช่องว่างยาวสุด {g['max_gap_bars']} แท่ง เกินเกณฑ์ data.gap_warn_bars={warn_bars} "
                     f"ตัวชี้วัด/สัญญาณรอบช่องว่างอาจผิดเพี้ยน ควรตรวจไฟล์ข้อมูล")
    return lines
