"""实验变量：梅花易数、干支五行、六爻（纳甲）日期取数。

这些方法只依赖“开奖日期”（开奖前即已知），不使用任何开奖结果，
因此天然不存在未来数据泄漏。每种方法有若干取数“变体”（文献/流派
并不统一），由 Optuna 在调参集上选择，再在独立验证集上检验。
开奖时间按曼谷 14:30 计，对应 未时。
"""
from __future__ import annotations

import numpy as np
from lunar_python import Solar

# 先天八卦数：乾1 兑2 离3 震4 巽5 坎6 艮7 坤8；爻自下而上
TRIGRAM_LINES = {1: (1, 1, 1), 2: (1, 1, 0), 3: (1, 0, 1), 4: (1, 0, 0),
                 5: (0, 1, 1), 6: (0, 1, 0), 7: (0, 0, 1), 8: (0, 0, 0)}
LINES_TO_TRIGRAM = {v: k for k, v in TRIGRAM_LINES.items()}
# 后天八卦数（洛书）：坎1 坤2 震3 巽4 中5 乾6 兑7 艮8 离9
HOUTIAN = {1: 6, 2: 7, 3: 9, 4: 3, 5: 4, 6: 1, 7: 8, 8: 2}
# 京房纳甲：内卦(1-3爻)、外卦(4-6爻) 地支序号 子=0 … 亥=11
NAJIA = {
    1: ((0, 2, 4), (6, 8, 10)),    # 乾 子寅辰 / 午申戌
    6: ((2, 4, 6), (8, 10, 0)),    # 坎 寅辰午 / 申戌子
    7: ((4, 6, 8), (10, 0, 2)),    # 艮 辰午申 / 戌子寅
    4: ((0, 2, 4), (6, 8, 10)),    # 震 子寅辰 / 午申戌
    5: ((1, 11, 9), (7, 5, 3)),    # 巽 丑亥酉 / 未巳卯
    3: ((3, 1, 11), (9, 7, 5)),    # 离 卯丑亥 / 酉未巳
    8: ((7, 5, 3), (1, 11, 9)),    # 坤 未巳卯 / 丑亥酉
    2: ((5, 3, 1), (11, 9, 7)),    # 兑 巳卯丑 / 亥酉未
}
# 五行：0木 1火 2土 3金 4水；河图生数/成数
GAN_WX = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
ZHI_WX = [4, 2, 0, 0, 2, 1, 1, 2, 3, 3, 2, 4]
HETU_SHENG = {4: 1, 1: 2, 0: 3, 3: 4, 2: 5}
HETU_CHENG = {4: 6, 1: 7, 0: 8, 3: 9, 2: 0}
HOUR_ZHI = 7  # 未时（13:00–15:00），序号 子=0


def _m8(x):
    r = x % 8
    return 8 if r == 0 else r


def _m6(x):
    r = x % 6
    return 6 if r == 0 else r


def _hexagram(upper, lower, moving):
    lines = list(TRIGRAM_LINES[lower]) + list(TRIGRAM_LINES[upper])  # 自下而上 6 爻
    hu_lower = LINES_TO_TRIGRAM[tuple(lines[1:4])]
    hu_upper = LINES_TO_TRIGRAM[tuple(lines[2:5])]
    b = lines.copy()
    b[moving - 1] ^= 1
    return lines, hu_upper, hu_lower, LINES_TO_TRIGRAM[tuple(b[3:6])], LINES_TO_TRIGRAM[tuple(b[0:3])]


def date_base(dates) -> list[dict]:
    """为每个开奖日期计算农历与干支基础量（一次性预计算）。"""
    out = []
    for d in dates:
        lu = Solar.fromYmdHms(d.year, d.month, d.day, 14, 30, 0).getLunar()
        out.append(dict(
            y_zhi=lu.getYearZhiIndex() + 1,        # 子=1
            l_month=abs(lu.getMonth()),            # 闰月取绝对值
            l_day=lu.getDay(),
            h_zhi=HOUR_ZHI + 1,
            gan=[lu.getYearGanIndexByLiChun(), lu.getMonthGanIndex(), lu.getDayGanIndex(), lu.getTimeGanIndex()],
            zhi=[lu.getYearZhiIndexByLiChun(), lu.getMonthZhiIndex(), lu.getDayZhiIndex(), lu.getTimeZhiIndex()],
        ))
    return out


def _to_int(digits):
    v = 0
    for d in digits:
        v = v * 10 + int(d) % 10
    return v


# ---------------------------------------------------------------- 梅花易数
MEIHUA_ORDERS = ["ben_hu_bian", "hu_bian_full", "reverse", "dong_sum"]


def meihua(base: dict, number_system: str, order: str, qigua: str = "ymdh") -> int:
    Y, M, D, H = base["y_zhi"], base["l_month"], base["l_day"], base["h_zhi"]
    s = Y + M + D if qigua == "ymdh" else M + D
    up, lo, mv = _m8(s), _m8(s + H), _m6(s + H)
    _, hu_u, hu_l, bi_u, bi_l = _hexagram(up, lo, mv)
    num = (lambda g: g) if number_system == "xiantian" else (lambda g: HOUTIAN[g])
    if order == "ben_hu_bian":
        dg = [num(up), num(lo), mv, num(hu_u), num(hu_l), num(bi_u)]
    elif order == "hu_bian_full":
        dg = [num(up), num(lo), num(hu_u), num(hu_l), num(bi_u), num(bi_l)]
    elif order == "reverse":
        dg = [num(bi_l), num(bi_u), num(hu_l), num(hu_u), num(lo), num(up)]
    else:  # dong_sum
        dg = [mv, num(up), num(lo), num(bi_u), num(bi_l), (s + H) % 10]
    return _to_int(dg)


# ---------------------------------------------------------------- 干支五行
GANZHI_ORDERS = {"day_month_hour": [2, 1, 3], "year_month_day": [0, 1, 2], "day_hour_month": [2, 3, 1]}
GANZHI_MAPS = ["ordinal", "hetu_sheng", "hetu_cheng", "hetu_yinyang"]


def _gz_digit(kind, idx, mapping):
    wx = GAN_WX[idx] if kind == "gan" else ZHI_WX[idx]
    if mapping == "ordinal":
        return (idx + 1) % 10
    if mapping == "hetu_sheng":
        return HETU_SHENG[wx]
    if mapping == "hetu_cheng":
        return HETU_CHENG[wx]
    yang = (idx % 2 == 0)       # 阳干/阳支取生数，阴取成数
    return HETU_SHENG[wx] if yang else HETU_CHENG[wx]


def ganzhi(base: dict, mapping: str, order: str) -> int:
    dg = []
    for p in GANZHI_ORDERS[order]:
        dg += [_gz_digit("gan", base["gan"][p], mapping), _gz_digit("zhi", base["zhi"][p], mapping)]
    return _to_int(dg)


# ---------------------------------------------------------------- 六爻（纳甲装卦）
def liuyao(base: dict, qigua: str, mapping: str, order: str, gua: str) -> int:
    Y, M, D, H = base["y_zhi"], base["l_month"], base["l_day"], base["h_zhi"]
    s = Y + M + D if qigua == "ymdh" else M + D
    up, lo, mv = _m8(s), _m8(s + H), _m6(s + H)
    if gua == "bian":
        lines, *_ = _hexagram(up, lo, mv)
        lines[mv - 1] ^= 1
        lo, up = LINES_TO_TRIGRAM[tuple(lines[0:3])], LINES_TO_TRIGRAM[tuple(lines[3:6])]
    branches = list(NAJIA[lo][0]) + list(NAJIA[up][1])  # 初爻 … 上爻
    if mapping == "ordinal":
        dg = [(b + 1) % 10 for b in branches]
    else:
        dg = [HETU_SHENG[ZHI_WX[b]] if b % 2 == 0 else HETU_CHENG[ZHI_WX[b]] for b in branches]
    if order == "top_down":
        dg = dg[::-1]
    return _to_int(dg)


def meta_ticket(family: str, params: dict, base: dict) -> int:
    if family == "meihua":
        return meihua(base, params["number_system"], params["order"], params["qigua"])
    if family == "ganzhi":
        return ganzhi(base, params["mapping"], params["order"])
    if family == "liuyao":
        return liuyao(base, params["qigua"], params["mapping"], params["order"], params["gua"])
    raise KeyError(family)


def meta_tickets(family, params, bases, idx) -> np.ndarray:
    return np.array([meta_ticket(family, params, bases[i]) for i in idx], dtype=np.int64)
