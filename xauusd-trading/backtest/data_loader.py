"""อ่าน CSV OHLC ที่ผู้ใช้ดาวน์โหลดเองจาก Dukascopy / MT5 (ไม่ดาวน์โหลดข้อมูลเอง)

รองรับ:
- Dukascopy: คอลัมน์ 'Gmt time,Open,High,Low,Close,Volume' เวลาแบบ 01.01.2020 00:00:00.000
- MT5 export: '<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>...' หรือคอลัมน์ time รวม
คืน DataFrame index = DatetimeIndex (ไม่มี tz), คอลัมน์ open high low close (+ volume ถ้ามี)
ข้อมูลถือเป็นราคา bid
"""
import re
import pandas as pd

_TIME_NAMES = ["gmt time", "time", "datetime", "date", "timestamp", "local time"]


def _norm(c: str) -> str:
    return re.sub(r"[<>]", "", str(c)).strip().lower()


def load_csv(path: str, drop_flat: bool = True) -> pd.DataFrame:
    # เดา delimiter จากบรรทัดแรก แล้วใช้ C engine (เร็วกว่ามากสำหรับ M1 ~500k แถว)
    with open(path, encoding="utf-8-sig") as fh:
        head = fh.readline()
    sep = "\t" if head.count("\t") >= 3 else (";" if head.count(";") >= 3 else ",")
    raw = pd.read_csv(path, sep=sep, encoding="utf-8-sig")
    raw.columns = [_norm(c) for c in raw.columns]

    if "date" in raw.columns and "time" in raw.columns:  # MT5 แยกวัน/เวลา
        ts_text = raw["date"].astype(str) + " " + raw["time"].astype(str)
    else:
        col = next((c for c in _TIME_NAMES if c in raw.columns), None)
        if col is None:
            raise ValueError(f"ไม่พบคอลัมน์เวลา; คอลัมน์ที่มี: {list(raw.columns)}")
        ts_text = raw[col].astype(str)

    dayfirst = bool(re.match(r"^\d{2}\.\d{2}\.\d{4}", ts_text.iloc[0]))
    idx = pd.to_datetime(ts_text, dayfirst=dayfirst, format="mixed")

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
    """ระยะห่างแท่งทั่วไป (median ของส่วนต่างเวลา, นาที)"""
    if len(df) < 2:
        return float("nan")
    return float(df.index.to_series().diff().dropna().median().total_seconds() / 60.0)
