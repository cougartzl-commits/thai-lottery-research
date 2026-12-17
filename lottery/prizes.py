"""兑奖与基线概率（NumPy 向量化）。"""
from __future__ import annotations

import numpy as np

from .data import PRIZE_BAHT, SIX_COLS, Draws

ALL = np.arange(1_000_000, dtype=np.int64)
PRIZE_ORDER = [*SIX_COLS, "three_first", "three_last", "two"]


def hit_matrix(draws: Draws, idx: np.ndarray, tickets: np.ndarray) -> np.ndarray:
    """tickets: (len(idx),) 每期一张票。返回 (len(idx), 9) 布尔矩阵，列顺序 PRIZE_ORDER。"""
    idx = np.asarray(idx)
    t = np.asarray(tickets, dtype=np.int64)
    out = np.zeros((len(idx), len(PRIZE_ORDER)), dtype=bool)
    for j, c in enumerate(SIX_COLS):
        out[:, j] = (draws.six[c][idx] == t[:, None]).any(1)
    out[:, 6] = (draws.three_first[idx] == (t // 1000)[:, None]).any(1)
    out[:, 7] = (draws.three_last[idx] == (t % 1000)[:, None]).any(1)
    out[:, 8] = draws.two[idx] == t % 100
    return out


PAY = np.array([PRIZE_BAHT[c] for c in PRIZE_ORDER], dtype=np.int64)


def payout(hits: np.ndarray) -> np.ndarray:
    return hits.astype(np.int64) @ PAY


def baseline_prob(draws: Draws) -> tuple[np.ndarray, np.ndarray]:
    """精确计算每期“随机买一张票中任意奖”的概率 p0[t]，及期望奖金 ev0[t]。
    对 100 万个号码逐一判定（向量化），不做近似。"""
    p0 = np.zeros(draws.n)
    ev0 = np.zeros(draws.n)
    last2 = ALL % 100
    last3 = ALL % 1000
    first3 = ALL // 1000
    for i in range(draws.n):
        pay = np.zeros(1_000_000, dtype=np.int64)
        for c in SIX_COLS:
            v = draws.six[c][i]
            v = v[v >= 0]
            pay[v] += PRIZE_BAHT[c]
        tf = draws.three_first[i][draws.three_first[i] >= 0]
        tl = draws.three_last[i][draws.three_last[i] >= 0]
        pay += np.isin(first3, tf) * PRIZE_BAHT["three_first"]
        # 简化：同一期若两个三位尾数相同，只计一次（与 hit_matrix 一致）
        pay += np.isin(last3, tl) * PRIZE_BAHT["three_last"]
        pay += (last2 == draws.two[i]) * PRIZE_BAHT["two"]
        p0[i] = (pay > 0).mean()
        ev0[i] = pay.mean()
    return p0, ev0


def poisson_binomial_sf(k: int, p: np.ndarray) -> float:
    """P(K >= k)，K = 独立伯努利(p_i) 之和。动态规划精确计算。"""
    dist = np.zeros(len(p) + 1)
    dist[0] = 1.0
    for pi in p:
        dist[1:] = dist[1:] * (1 - pi) + dist[:-1] * pi
        dist[0] *= (1 - pi)
    return float(dist[k:].sum())
