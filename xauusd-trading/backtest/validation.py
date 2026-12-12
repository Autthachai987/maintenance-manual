"""in-sample/out-of-sample, walk-forward, Monte Carlo"""
import itertools
import numpy as np
import pandas as pd

from engine import run_engine
from metrics import compute_metrics, metrics_from_r, r_equity, max_drawdown_pct
from strategies import STRATEGIES, EXIT_SIGNALS, RISK_OVERRIDES, LEVELS, NEEDS_D1, atr as calc_atr


def run_strategy(df, name, params, cfg, start=None, end=None, d1=None):
    """d1 = DataFrame แท่ง D1 (ใช้กับกลยุทธ์ B เท่านั้น ; None = resample จาก df ที่เป็น H4)
    คำนวณ signal/ATR บนข้อมูลทั้งหมด (causal จึงไม่รั่ว) แล้วรัน engine เฉพาะช่วง [start:end) (ตำแหน่งแท่ง)"""
    if name in NEEDS_D1 and d1 is not None:
        params = {**params, "d1": d1}
    sig = STRATEGIES[name](df, **params)
    atr = calc_atr(df, cfg["risk"]["atr_period"])
    s = slice(start, end)
    xs = EXIT_SIGNALS[name](df, **params) if name in EXIT_SIGNALS else None
    if name in RISK_OVERRIDES:
        cfg = {**cfg, "risk": {**cfg["risk"], **RISK_OVERRIDES[name](**params)}}
    lv = LEVELS[name](df, **params).iloc[s] if name in LEVELS else None
    return run_engine(df.iloc[s], sig.iloc[s], cfg, atr.iloc[s], None if xs is None else xs.iloc[s], lv)


def in_out_of_sample(df, name, params, cfg, d1=None):
    k = int(len(df) * cfg["validation"]["oos_fraction_in_sample"])
    cap = cfg["account"]["initial_capital"]
    ins, oos = run_strategy(df, name, params, cfg, 0, k, d1=d1), run_strategy(df, name, params, cfg, k, None, d1=d1)
    return {"split_time": df.index[k] if k < len(df) else None,
            "in_sample": {**ins, "metrics": compute_metrics(ins["trades"], cap)},
            "out_of_sample": {**oos, "metrics": compute_metrics(oos["trades"], cap)}}


def walk_forward(df, name, base_params, cfg, d1=None):
    """เลื่อนหน้าต่าง train/test ; ถ้ามี grid ให้เลือก param ที่ expectancy สูงสุดบน train แล้วทดสอบบน test
    ผลรวม = เทรดจากช่วง test เท่านั้น
    fold ที่ train เทรด < min_train_trades จะถูกข้าม (ไม่มี metrics) ; ต้องมี fold ที่ใช้ได้ >= min_folds (ค่าตั้งต้น 2)
    มิฉะนั้น insufficient_folds=True (WF ไม่ผ่าน: fold ไม่พอ)
    skipped_min_lot / signals_total รวมไม้ที่ข้ามเพราะ min_lot ทั้งช่วง train (param ที่เลือก หรือถ้าไม่มี = param ที่ได้เทรดมากสุด)
    และ test เพื่อประเมิน '(ข้อมูลไม่พอ)' ให้สอดคล้อง"""
    wf = cfg["validation"]["walk_forward"]
    wf = {**wf, **(wf.get("per_strategy") or {}).get(name, {})}  # M1 ใช้จำนวนแท่งต่างจากค่ากลาง
    tr, te, min_tr = wf["train_bars"], wf["test_bars"], wf.get("min_train_trades", 20)
    min_folds = wf.get("min_folds", 2)
    grid = (wf.get("grids") or {}).get(name) or {}
    keys = list(grid)
    combos = [dict(zip(keys, v)) for v in itertools.product(*grid.values())] if keys else [{}]
    cap = cfg["account"]["initial_capital"]
    folds, all_r, start = [], [], 0
    skipped_test = skipped_train = trades_test = trades_train = 0
    fallback = None
    if len(df) < tr + te:
        # ข้อมูลไม่พอสำหรับ 1 fold -> fallback IS/OOS (สัดส่วนตาม oos_fraction_in_sample ค่าตั้งต้น 70/30)
        tr = int(len(df) * cfg["validation"].get("oos_fraction_in_sample", 0.7))
        te = len(df) - tr
        fallback = (f"คำเตือน: ข้อมูล {len(df)} แท่ง < train+test ({wf['train_bars']}+{wf['test_bars']}) "
                    f"ไม่พอสำหรับ 1 fold -> ใช้ in-sample/out-of-sample {tr}/{te} แท่งแทน ผลน่าเชื่อถือต่ำ")
    while tr > 0 and te > 0 and start + tr + te <= len(df):
        best, best_e, best_tm = None, -np.inf, None
        ref = None  # (trades, skipped) ของ combo อ้างอิงช่วง train
        for cmb in combos:
            p = {**base_params, **cmb}
            r_tr = run_strategy(df, name, p, cfg, start, start + tr, d1=d1)
            m = compute_metrics(r_tr["trades"], cap)
            if ref is None or m["trades"] > ref[0]:
                ref = (m["trades"], r_tr["skipped_min_lot"], m)
            exp = m["expectancy_r"]
            exp = -np.inf if exp is None else exp  # min_train_trades=0 อาจได้ train ที่ไม่มีเทรด
            if m["trades"] >= min_tr and (best is None or exp > best_e):
                best, best_e, best_tm = p, exp, (m["trades"], r_tr["skipped_min_lot"])
        tm = best_tm if best is not None else ref
        skipped_train += tm[1]
        trades_train += tm[0]
        fold = {"train": (df.index[start], df.index[start + tr - 1]),
                "test": (df.index[start + tr], df.index[start + tr + te - 1]), "params": best,
                "train_trades": tm[0], "train_skipped_min_lot": tm[1], "skip_reason": None}
        if best is not None:
            res = run_strategy(df, name, best, cfg, start + tr, start + tr + te, d1=d1)
            fold["metrics"] = compute_metrics(res["trades"], cap)
            skipped_test += res["skipped_min_lot"]
            trades_test += len(res["trades"])
            all_r.extend(res["trades"]["r"].tolist())
        else:
            fold["skip_reason"] = f"train เทรด {tm[0]} < min_train_trades {min_tr}" + (
                f" (ข้ามเพราะ min_lot {tm[1]} ไม้)" if tm[1] else "")
        folds.append(fold)
        start += te
    pooled = metrics_from_r(all_r, cfg["account"]["risk_pct"], cap)
    n_usable = sum(1 for f in folds if f["params"] is not None)
    skipped_folds = [f for f in folds if f["params"] is None]
    return {"folds": folds, "pooled_r": all_r, "pooled_metrics": pooled,
            "skipped_min_lot": skipped_test + skipped_train,
            "skipped_min_lot_test": skipped_test, "skipped_min_lot_train": skipped_train,
            "signals_trades": trades_test + trades_train,  # เทรดจริง test+train ใช้เป็นตัวหารสัดส่วนที่ข้าม
            "fallback_warning": fallback,
            "n_folds": len(folds), "n_usable_folds": n_usable, "n_skipped_folds": len(skipped_folds),
            "skipped_fold_reasons": [f["skip_reason"] for f in skipped_folds],
            "min_folds": min_folds, "insufficient_folds": n_usable < min_folds}


MC_NOTE = "ใช้ดู drawdown เท่านั้น: สลับลำดับเทรดแล้ว equity ปลายทางเท่าเดิม (ไม่ใช่ช่วงความเชื่อมั่นของกำไร)"


def monte_carlo(r_values, cfg, n_sims=None, seed=None):
    """สลับลำดับ R ของเทรด (permutation) แล้วดูการกระจายของ max DD / equity ปลาย
    ไม่เพิ่มข้อมูลใหม่ แค่ทดสอบความไวต่อลำดับ
    ใช้ดู drawdown เท่านั้น: การสลับลำดับไม่เปลี่ยน equity ปลายทาง (ผลคูณของ 1+R x risk% เท่าเดิม)"""
    mc = cfg["validation"]["monte_carlo"]
    n_sims = n_sims or mc["n_sims"]
    rng = np.random.default_rng(mc["seed"] if seed is None else seed)
    r = np.asarray(r_values, dtype=float)
    if len(r) == 0:
        return {"n_trades": 0, "n_sims": 0}
    risk, cap = cfg["account"]["risk_pct"], cfg["account"]["initial_capital"]
    dds, finals = np.empty(n_sims), np.empty(n_sims)
    for k in range(n_sims):
        eq = r_equity(rng.permutation(r), risk, cap)
        dds[k], finals[k] = max_drawdown_pct(eq), eq[-1]
    lim = cfg["criteria"]["max_dd_pct"]
    return {"n_trades": len(r), "n_sims": n_sims,
            "dd_median": float(np.median(dds)), "dd_p95": float(np.percentile(dds, 95)),
            "prob_dd_over_limit": float((dds > lim).mean()),
            "final_p5": float(np.percentile(finals, 5)), "final_median": float(np.median(finals)),
            "final_p95": float(np.percentile(finals, 95)),
            "dd_p95_pass": bool(np.percentile(dds, 95) <= lim),
            "note": MC_NOTE}
