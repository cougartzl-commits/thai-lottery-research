"""实验规则：用公历年月日代替传统历法，曼谷当地固定 14 时。
起卦沿用先天八卦数，六爻转为六位数是本实验自定的编码。
"""
import datetime

# 按乾兑离震巽坎艮坤排列，每个三元组从下爻到上爻，阳 1 阴 0。
TRIGRAMS = ((1,1,1), (1,1,0), (1,0,1), (1,0,0),
            (0,1,1), (0,1,0), (0,0,1), (0,0,0))


def ticket(day: datetime.date) -> str:
    """按初爻到上爻返回六位数，静阴 8、静阳 7、动阴 6、动阳 9。"""
    base = day.year + day.month + day.day
    total = base + 8  # 14 时属未时，子为 1，未为 8。
    upper = TRIGRAMS[(base - 1) % 8]
    lower = TRIGRAMS[(total - 1) % 8]
    moving = (total - 1) % 6  # 零起算，整除为上爻。
    return ''.join(('69' if i == moving else '87')[yang]
                   for i, yang in enumerate(lower + upper))
