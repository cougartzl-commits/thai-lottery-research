"""第二轮：加强版数据完整性检查（前导零、重复号码、缺失奖项、开奖日程）。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from .data import PRIZE_COLS, SIX_COLS


def leading_zero_audit(df: pd.DataFrame) -> pd.DataFrame:
    """均匀随机号码的首位为 0 的比例应约为 10%。若显著偏低，说明前导零在某处被吃掉了
    （例如被 Excel 当成数字）。同时统计位数不足的字符串个数。"""
    rows = []
    for col, (width, _) in PRIZE_COLS.items():
        toks = [t for cell in df[col] for t in str(cell).split()]
        if not toks:
            continue
        ok = [t for t in toks if len(t) == width and t.isdigit()]
        short = sum(1 for t in toks if t.isdigit() and len(t) < width)
        z = sum(1 for t in ok if t[0] == "0")
        n = len(ok)
        p = binomtest(z, n, 0.1).pvalue if n else np.nan
        rows.append(dict(prize=col, width=width, n_numbers=len(toks), n_valid=n, n_short=short,
                         leading_zero=z, share=z / n if n else np.nan, expected=0.1, binom_p=p,
                         verdict="正常" if (n and p > 0.001 and short == 0) else "需检查"))
    return pd.DataFrame(rows)


def duplicate_audit(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    d = df["date"]
    for x in d[d.duplicated(keep=False)].unique():
        rows.append(dict(type="重复日期", date=x, detail="同一开奖日期出现多行"))
    sig = df[[*PRIZE_COLS]].astype(str).agg("|".join, axis=1)
    for s_, g in df.groupby(sig):
        if len(g) > 1:
            rows.append(dict(type="整期结果完全相同", date=",".join(g["date"]), detail="疑似复制粘贴"))
    f = df["first"]
    for x in f[f.duplicated(keep=False) & (f != "")].unique():
        rows.append(dict(type="一等奖跨期重复", date=",".join(df.loc[f == x, "date"]), detail=x))
    for _, r in df.iterrows():
        for c in SIX_COLS:
            t = r[c].split()
            dup = sorted({x for x in t if t.count(x) > 1})
            if dup:
                rows.append(dict(type=f"{c} 内重复", date=r["date"], detail=" ".join(dup)))
        six = [(c, x) for c in SIX_COLS for x in r[c].split()]
        seen = {}
        for c, x in six:
            seen.setdefault(x, []).append(c)
        for x, cs in seen.items():
            if len(set(cs)) > 1:
                rows.append(dict(type="跨奖项重复", date=r["date"], detail=f"{x}: {'/'.join(sorted(set(cs)))}"))
        tl = r["three_last"].split()
        if len(tl) != len(set(tl)):
            rows.append(dict(type="后三位内重复", date=r["date"], detail=r["three_last"]))
        tf = r["three_first"].split()
        if len(tf) != len(set(tf)):
            rows.append(dict(type="前三位内重复", date=r["date"], detail=r["three_first"]))
    return pd.DataFrame(rows, columns=["type", "date", "detail"])


def missing_prize_audit(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        dt = pd.Timestamp(r["date"])
        n3l = len(r["three_last"].split())
        n3f = len(r["three_first"].split())
        new = dt >= pd.Timestamp("2015-09-01")
        for col, (width, k) in PRIZE_COLS.items():
            got = len(r[col].split())
            if col == "three_first":
                k = 2 if new else 0
            if col == "three_last":
                k = 2 if new else 4
            if got != k:
                rows.append(dict(date=r["date"], prize=col, expected=k, got=got))
    return pd.DataFrame(rows, columns=["date", "prize", "expected", "got"])


def expected_dates(start, end):
    """泰国政府彩票常规开奖日：每月 1 日与 16 日；1 月 1 日→前一年 12 月 30 日，1 月 16 日→1 月 17 日，5 月 1 日→5 月 2 日。"""
    out = []
    for y in range(start.year - 1, end.year + 2):
        for m in range(1, 13):
            for dd in (1, 16):
                t = pd.Timestamp(y, m, dd)
                if (m, dd) == (1, 1):
                    t = pd.Timestamp(y - 1, 12, 30)
                elif (m, dd) == (1, 16):
                    t = pd.Timestamp(y, 1, 17)
                elif (m, dd) == (5, 1):
                    t = pd.Timestamp(y, 5, 2)
                if start <= t <= end:
                    out.append(t)
    return sorted(set(out))


def schedule_audit(df: pd.DataFrame, expect_through: str | None = None, must_include: list[str] | None = None):
    dates = pd.to_datetime(df["date"]).sort_values().reset_index(drop=True)
    end = pd.Timestamp(expect_through) if expect_through else dates.iloc[-1]
    rows = []
    for t in expected_dates(dates.iloc[0], end):
        near = (dates - t).abs().dt.days.min()
        if near > 5:
            rows.append(dict(type="缺少预期开奖期", date=str(t.date()), detail="5 天内无记录（停开、延期或缺数据）"))
        elif near > 0:
            hit = dates[(dates - t).abs().dt.days == near].iloc[0]
            rows.append(dict(type="非常规日期", date=str(hit.date()), detail=f"常规日 {t.date()}，偏差 {near} 天（多为延期）"))
    for x in must_include or []:
        ok = (dates == pd.Timestamp(x)).any()
        rows.append(dict(type="必须包含的开奖期", date=x, detail="已包含" if ok else "缺失！"))
    return pd.DataFrame(rows, columns=["type", "date", "detail"])
