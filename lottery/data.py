"""数据读取、规范化与完整性检查。

所有号码在磁盘上一律以字符串保存（保留前导零），
内部计算时转为整数数组，输出时再用 zfill 还原。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# 规范化 CSV 的列：列名 -> (位数, 每期期望个数；None 表示随时期变化)
PRIZE_COLS = {
    "first": (6, 1),
    "near_first": (6, 2),
    "second": (6, 5),
    "third": (6, 10),
    "fourth": (6, 50),
    "fifth": (6, 100),
    "three_first": (3, None),   # 2015-09 以后 2 个，之前没有
    "three_last": (3, None),    # 2015-09 以后 2 个，之前 4 个（旧制 THREE）
    "two": (2, 1),
}
SIX_COLS = ["first", "near_first", "second", "third", "fourth", "fifth"]

# 现行（GLO，80 泰铢/张）单张奖金，单位泰铢。所有期统一使用此表以便比较。
PRIZE_BAHT = {
    "first": 6_000_000,
    "near_first": 100_000,
    "second": 200_000,
    "third": 80_000,
    "fourth": 40_000,
    "fifth": 20_000,
    "three_first": 4_000,
    "three_last": 4_000,
    "two": 2_000,
}
TICKET_PRICE = 80


# ----------------------------------------------------------------------------
# 读取
# ----------------------------------------------------------------------------
def convert_txt_archive(folder: Path) -> pd.DataFrame:
    """把 vicha-w/thai-lotto-archive 的 txt 目录转换为规范化 DataFrame（全部为字符串）。"""
    rows = []
    label_map = {
        "FIRST": "first", "NEAR_FIRST": "near_first", "SECOND": "second",
        "THIRD": "third", "FOURTH": "fourth", "FIFTH": "fifth",
        "THREE_FIRST": "three_first", "THREE_LAST": "three_last",
        "THREE": "three_last", "TWO": "two",
    }
    for f in sorted(Path(folder).glob("*.txt")):
        row = {"date": f.stem}
        lines = f.read_text(encoding="utf-8").splitlines()
        row["source"] = lines[0].strip() if lines else ""
        for ln in lines[1:]:
            parts = ln.split()
            if not parts or parts[0] not in label_map:
                continue
            row[label_map[parts[0]]] = " ".join(parts[1:])
        rows.append(row)
    df = pd.DataFrame(rows)
    for c in PRIZE_COLS:
        if c not in df:
            df[c] = ""
    return df[["date", *PRIZE_COLS.keys(), "source"]].fillna("")


COLUMN_ALIASES = {
    "date": ["date", "draw_date", "drawdate", "日期", "开奖日期", "วันที่", "งวด", "งวดวันที่"],
    "first": ["first", "first_prize", "firstprize", "prize1", "prize_1", "1st", "一等奖", "头奖", "รางวัลที่1", "รางวัลที่ 1"],
    "near_first": ["near_first", "near_first_prize", "nearby", "near", "近一等奖", "รางวัลข้างเคียงรางวัลที่1"],
    "second": ["second", "second_prize", "prize2", "prize_2", "2nd", "二等奖", "รางวัลที่2"],
    "third": ["third", "third_prize", "prize3", "prize_3", "3rd", "三等奖", "รางวัลที่3"],
    "fourth": ["fourth", "fourth_prize", "prize4", "prize_4", "4th", "四等奖", "รางวัลที่4"],
    "fifth": ["fifth", "fifth_prize", "prize5", "prize_5", "5th", "五等奖", "รางวัลที่5"],
    "three_first": ["three_first", "front_three_digits", "first_three_digits", "front3", "first3", "front_three", "前三位", "เลขหน้า3ตัว"],
    "three_last": ["three_last", "last_three_digits", "last3", "back3", "three", "后三位", "เลขท้าย3ตัว"],
    "two": ["two", "last_two_digits", "last2", "back2", "two_last", "后两位", "后二位", "เลขท้าย2ตัว"],
}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """支持常见别名，以及“宽表”格式（如 three_last_1, three_last_2 或 second1..second5 分列存放）。"""
    lut = {}
    for canon, names in COLUMN_ALIASES.items():
        for n in names:
            lut[n.lower().replace(" ", "")] = canon
    groups: dict[str, list[str]] = {}
    for c in df.columns:
        key = str(c).strip().lower().replace(" ", "")
        m = re.fullmatch(r"(.+?)[_\-]?(\d{1,3})", key)
        if key in lut:
            groups.setdefault(lut[key], []).append(c)
        elif m and m.group(1) in lut and lut[m.group(1)] not in ("date",):
            groups.setdefault(lut[m.group(1)], []).append(c)
    out = pd.DataFrame(index=df.index)
    for canon, cols in groups.items():
        out[canon] = df[cols].astype(str).agg(" ".join, axis=1).str.split().str.join(" ")
    for c in df.columns:
        if str(c).strip().lower() == "source":
            out["source"] = df[c]
    return out


THAI_MONTHS = {"มกราคม": 1, "กุมภาพันธ์": 2, "มีนาคม": 3, "เมษายน": 4, "พฤษภาคม": 5, "มิถุนายน": 6,
               "กรกฎาคม": 7, "สิงหาคม": 8, "กันยายน": 9, "ตุลาคม": 10, "พฤศจิกายน": 11, "ธันวาคม": 12}


def parse_date(s: str) -> str:
    """接受 2026-12-17、17/12/2026、17 ธันวาคม 2569（泰历佛历）等写法，统一为 ISO 日期字符串。"""
    t = str(s).strip()
    for name, mo in THAI_MONTHS.items():
        if name in t:
            nums = re.findall(r"\d+", t)
            d, y = int(nums[0]), int(nums[-1])
            return f"{y - 543 if y > 2400 else y:04d}-{mo:02d}-{d:02d}"
    m = re.fullmatch(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})", t)
    if m:
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        return f"{y - 543 if y > 2400 else y:04d}-{mo:02d}-{d:02d}"
    m = re.fullmatch(r"(\d{4})[/.-](\d{1,2})[/.-](\d{1,2})", t)
    if m:
        y = int(m.group(1))
        return f"{y - 543 if y > 2400 else y:04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    if re.fullmatch(r"\d{8}", t):  # 20261217 或 17122569
        y = int(t[:4])
        if 1900 < y < 2700:
            return parse_date(f"{t[:4]}-{t[4:6]}-{t[6:]}")
        return parse_date(f"{t[:2]}/{t[2:4]}/{t[4:]}")
    return t


def _long_to_wide(df: pd.DataFrame) -> pd.DataFrame:
    """长表（每行一个号码：日期, 奖项, 号码）转为每期一行。号码保持字符串，组内保持文件原顺序。"""
    cols = {c.strip().lower(): c for c in df.columns}
    dcol = next((cols[c] for c in ("draw_date", "date", "日期") if c in cols), None)
    if dcol is None or "prize" not in cols or "number" not in cols:
        return df
    pc, nc = cols["prize"], cols["number"]
    lut = {n.lower().replace(" ", ""): k for k, names in COLUMN_ALIASES.items() for n in names}
    lab = df[pc].str.strip().str.lower().str.replace(" ", "")
    unknown = sorted(set(lab) - set(lut))
    if unknown:
        raise ValueError(f"无法识别的奖项名称: {unknown}")
    tmp = pd.DataFrame({"date": df[dcol].str.strip(), "col": lab.map(lut), "num": df[nc].str.strip()})
    wide = tmp.groupby(["date", "col"], sort=False)["num"].agg(" ".join).unstack(fill_value="").reset_index()
    wide.columns.name = None
    return wide


def read_canonical_csv(path: Path) -> pd.DataFrame:
    """读取规范化 CSV。dtype=str 保证 '012345' 不会变成 12345。
    列内多个号码可用空格、逗号或分号分隔。
    最少需要列：date, first, two, three_last（缺失的奖项不参与评估）。"""
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    df = _long_to_wide(df)
    df = _normalize_columns(df)
    missing = {"date", "first", "two", "three_last"} - set(df.columns)
    if missing:
        raise ValueError(f"CSV 缺少必需列: {missing}")
    for c in PRIZE_COLS:
        if c not in df:
            df[c] = ""
        df[c] = df[c].astype(str).str.replace(r"[,;|]", " ", regex=True).str.strip()
    if "source" not in df:
        df["source"] = ""
    df["date_raw"] = df["date"]
    df["date"] = df["date"].map(parse_date)
    return df[["date", *PRIZE_COLS.keys(), "source"]]


# ----------------------------------------------------------------------------
# 完整性检查
# ----------------------------------------------------------------------------
def integrity_check(df: pd.DataFrame) -> dict:
    issues: list[dict] = []
    rep: dict = {"n_rows": int(len(df))}

    def add(kind, date, detail):
        issues.append({"type": kind, "date": str(date), "detail": detail})

    dates = pd.to_datetime(df["date"], errors="coerce")
    for d, raw in zip(dates, df["date"]):
        if pd.isna(d):
            add("bad_date", raw, "日期无法解析")
    dup = df["date"][df["date"].duplicated()].tolist()
    for d in dup:
        add("duplicate_date", d, "重复的开奖日期")
    if not dates.is_monotonic_increasing:
        add("order", "", "日期非递增，已按日期排序")

    lost_zero_suspects = 0
    for _, r in df.iterrows():
        for col, (width, expected) in PRIZE_COLS.items():
            toks = r[col].split()
            if not toks:
                if col not in ("three_first",):
                    add("missing", r["date"], f"{col} 为空")
                continue
            for t in toks:
                if not re.fullmatch(rf"\d{{{width}}}", t):
                    if re.fullmatch(r"\d+", t) and len(t) < width:
                        lost_zero_suspects += 1
                        add("short_number", r["date"], f"{col}: '{t}' 位数不足（疑似丢失前导零）")
                    else:
                        add("bad_number", r["date"], f"{col}: '{t}'")
            if expected is not None and len(toks) != expected:
                add("count", r["date"], f"{col} 有 {len(toks)} 个，期望 {expected}")
            if len(set(toks)) != len(toks) and col not in ("three_first", "three_last"):
                add("dup_in_prize", r["date"], f"{col} 内有重复号码")
        # 近一等奖 = 一等奖 ±1（模 1,000,000）
        try:
            f1 = int(r["first"])
            near = sorted(int(x) for x in r["near_first"].split())
            exp = sorted([(f1 - 1) % 1_000_000, (f1 + 1) % 1_000_000])
            if near and near != exp:
                add("near_first_mismatch", r["date"], f"{r['near_first']} vs 一等奖 {r['first']}")
        except ValueError:
            pass
        # 六位数奖项之间不应重复
        six = [t for c in SIX_COLS for t in r[c].split()]
        if len(six) != len(set(six)):
            add("dup_across_prizes", r["date"], "六位数奖项之间存在重复号码")
        n3l = len(r["three_last"].split())
        n3f = len(r["three_first"].split())
        if (n3l, n3f) not in [(4, 0), (2, 2)]:
            add("three_digit_structure", r["date"], f"三位数奖结构异常: 前三 {n3f} 个, 后三 {n3l} 个")

    ds = dates.dropna().sort_values()
    gaps = ds.diff().dt.days.dropna()
    big = ds[1:][gaps.values > 20]
    for d, g in zip(big, gaps[gaps > 20]):
        add("gap", d.date(), f"距上一期 {int(g)} 天（可能停开/延期或缺期）")
    rep["date_min"] = str(ds.iloc[0].date()) if len(ds) else None
    rep["date_max"] = str(ds.iloc[-1].date()) if len(ds) else None
    rep["gap_days_median"] = float(gaps.median()) if len(gaps) else None
    rep["suspected_lost_leading_zero"] = lost_zero_suspects
    rep["issues"] = issues
    rep["issue_counts"] = pd.Series([i["type"] for i in issues]).value_counts().to_dict() if issues else {}
    return rep


def digit_uniformity(df: pd.DataFrame) -> dict:
    """对一等奖各位、两位尾数做卡方均匀性检验（数据质量与随机性的描述性检查）。"""
    from scipy.stats import chisquare
    out = {}
    first = df["first"].str.zfill(6)
    for p in range(6):
        cnt = np.bincount(first.str[p].astype(int), minlength=10)
        out[f"first_pos{p+1}"] = {"chi2": float(chisquare(cnt).statistic), "p": float(chisquare(cnt).pvalue)}
    two = np.bincount(df["two"].astype(int), minlength=100)
    out["two_100cat"] = {"chi2": float(chisquare(two).statistic), "p": float(chisquare(two).pvalue)}
    return out


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """只做“剔除”，不做“修补猜测”：
    - 补齐被 Excel 等吃掉的前导零（仅对一等奖/前三/后三/后二等**长度固定且整列只缺零**的情况，
      即把全数字字符串左侧补零到规定位数）——但六位数低等奖若长度不足，无法判断是丢零还是
      抓取残缺，一律剔除并记录；
    - 近一等奖与一等奖±1 不符时，删除近一等奖记录（不推断）；
    - 日期排序、去重。"""
    df = df.copy()
    log = []
    for col, (width, _) in PRIZE_COLS.items():
        new = []
        for date, cell in zip(df["date"], df[col]):
            keep = []
            for t in cell.split():
                if re.fullmatch(rf"\d{{{width}}}", t):
                    keep.append(t)
                elif col in ("first", "two", "three_first", "three_last") and re.fullmatch(r"\d+", t) and len(t) < width:
                    keep.append(t.zfill(width))
                    log.append({"date": date, "col": col, "action": "zfill", "value": t})
                else:
                    log.append({"date": date, "col": col, "action": "drop", "value": t})
            new.append(" ".join(keep))
        df[col] = new
    for i, r in df.iterrows():
        if r["first"] and r["near_first"]:
            f1 = int(r["first"])
            exp = sorted([(f1 - 1) % 1_000_000, (f1 + 1) % 1_000_000])
            if sorted(int(x) for x in r["near_first"].split()) != exp:
                log.append({"date": r["date"], "col": "near_first", "action": "drop_mismatch", "value": r["near_first"]})
                df.at[i, "near_first"] = ""
    df["_d"] = pd.to_datetime(df["date"])
    df = df.sort_values("_d").drop_duplicates("_d").drop(columns="_d").reset_index(drop=True)
    return df, log


# ----------------------------------------------------------------------------
# 数组化
# ----------------------------------------------------------------------------
@dataclass
class Draws:
    dates: pd.DatetimeIndex
    six: dict            # col -> int array (N, k)，-1 表示缺失
    three_first: np.ndarray  # (N, 2)  -1 = 无
    three_last: np.ndarray   # (N, 4)  -1 = 无
    two: np.ndarray          # (N,)
    has_six_lower: np.ndarray = field(default=None)  # 该期是否有完整的 2-5 等奖

    @property
    def n(self):
        return len(self.dates)


def _pad(tokens_list, width):
    arr = np.full((len(tokens_list), width), -1, dtype=np.int64)
    for i, toks in enumerate(tokens_list):
        vals = [int(t) for t in toks][:width]
        arr[i, :len(vals)] = vals
    return arr


def to_arrays(df: pd.DataFrame) -> Draws:
    df = df.copy()
    df["_d"] = pd.to_datetime(df["date"])
    df = df.sort_values("_d").drop_duplicates("_d").reset_index(drop=True)
    six = {}
    for c in SIX_COLS:
        k = PRIZE_COLS[c][1]
        six[c] = _pad([s.split() for s in df[c]], k)
    tf = _pad([s.split() for s in df["three_first"]], 2)
    tl = _pad([s.split() for s in df["three_last"]], 4)
    two = df["two"].astype(int).to_numpy()
    has_lower = np.array([all(len(df.loc[i, c].split()) == PRIZE_COLS[c][1] for c in SIX_COLS)
                          for i in range(len(df))])
    return Draws(pd.DatetimeIndex(df["_d"]), six, tf, tl, two, has_lower)


def save_canonical(df: pd.DataFrame, path: Path):
    df.to_csv(path, index=False, encoding="utf-8")


def fmt6(x: int) -> str:
    return f"{int(x):06d}"


def dump_json(obj, path: Path):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
