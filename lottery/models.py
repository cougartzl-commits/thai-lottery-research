"""预测模型。每个模型对第 t 期只输出 **1 张** 六位数号码，且只使用第 t 期之前的数据。

号码由两部分拼成：
  前三位 prefix  —— 争取“前三位奖”
  后三位 suffix  —— 争取“后三位奖”与“后两位奖”（后两位奖中奖概率最高，1%）
各模型给出三种分数向量：
  S2[t, 100]  后两位候选分数
  S3L[t,1000] 后三位候选分数
  S3F[t,1000] 前三位候选分数
再由 compose() 组合成一张票。六位全号奖（一至五等奖）命中概率 ≈1.7e-4，
任何模型都无法实质影响，故不单独建模，但兑奖时照常计算。
"""
from __future__ import annotations

import numpy as np

from .data import SIX_COLS, Draws
from . import metaphysics as mp

EPS = 1e-9


# ============================================================================ 特征
class Features:
    def __init__(self, draws: Draws):
        self.d = draws
        n = draws.n
        self.n = n
        self.E2 = np.zeros((n, 100))
        self.E2[np.arange(n), draws.two] = 1
        self.E3L = self._onehot_multi(draws.three_last, 1000)
        self.E3F = self._onehot_multi(draws.three_first, 1000)
        # 跨奖项：所有六位数中奖号码（一至五等奖+近一等奖，共 168 个）的尾 2/尾 3/首 3
        six = np.concatenate([draws.six[c] for c in SIX_COLS], axis=1)
        valid = six >= 0
        self.X2 = self._onehot_multi(np.where(valid, six % 100, -1), 100)
        self.X3L = self._onehot_multi(np.where(valid, six % 1000, -1), 1000)
        self.X3F = self._onehot_multi(np.where(valid, six // 1000, -1), 1000)
        # 逐位数字直方图（马尔可夫与机器学习使用）：stream -> (N, 位数, 10)
        self.H = {
            "two": self._digit_hist(draws.two[:, None], 2),
            "l3": self._digit_hist(draws.three_last, 3),
            "f3": self._digit_hist(draws.three_first, 3),
        }
        rng = np.random.default_rng(20240101)
        # 固定的平局打破噪声（与模型无关、可复现）
        self.noise_pre = rng.random((n, 1000)) * 1e-7
        self.noise_suf = rng.random((n, 1000)) * 1e-7
        self.dom1 = np.array([d.day <= 2 for d in draws.dates], dtype=float)
        self._bases = None

    @property
    def bases(self):
        if self._bases is None:
            self._bases = mp.date_base(self.d.dates)
        return self._bases

    @staticmethod
    def _onehot_multi(arr, k):
        n = arr.shape[0]
        out = np.zeros((n, k))
        rows = np.repeat(np.arange(n), arr.shape[1])
        vals = arr.ravel()
        m = vals >= 0
        np.add.at(out, (rows[m], vals[m]), 1)
        return out

    @staticmethod
    def _digit_hist(arr, width):
        n = arr.shape[0]
        out = np.zeros((n, width, 10))
        for p in range(width):
            dig = (arr // 10 ** (width - 1 - p)) % 10
            for j in range(arr.shape[1]):
                m = arr[:, j] >= 0
                np.add.at(out, (np.where(m)[0], p, dig[m, j]), 1)
        return out


# ============================================================================ 权重矩阵
def window_weights(idx, n, W):
    """(len(idx), n)：第 t 行仅在 [t-W, t-1] 取 1 —— 严格只看过去。"""
    i = np.arange(n)[None, :]
    t = np.asarray(idx)[:, None]
    return ((i < t) & (i >= t - W)).astype(float)


def ewma_weights(idx, n, halflife):
    i = np.arange(n)[None, :]
    t = np.asarray(idx)[:, None]
    age = t - 1 - i
    lam = 0.5 ** (1.0 / halflife)
    return np.where(age >= 0, lam ** np.clip(age, 0, None), 0.0)


def zrow(S):
    mu = S.mean(1, keepdims=True)
    sd = S.std(1, keepdims=True)
    return (S - mu) / (sd + EPS)


def compose(F: Features, idx, S2, S3L, S3F, w2):
    """组合成一张票：前三位取 S3F 最大者；后三位取 (1-w2)·z(S3L)+w2·z(S2)[尾2] 最大者。"""
    idx = np.asarray(idx)
    suf = (1 - w2) * zrow(S3L) + w2 * zrow(S2)[:, np.arange(1000) % 100]
    suf = suf + F.noise_suf[idx]
    pre = zrow(S3F) + F.noise_pre[idx]
    return pre.argmax(1).astype(np.int64) * 1000 + suf.argmax(1)


# ============================================================================ 纯数据模型
def m_freq_window(F, idx, p):
    W2 = window_weights(idx, F.n, p["W"])
    sgn = 1 if p["direction"] == "hot" else -1
    return compose(F, idx, sgn * (W2 @ F.E2), sgn * (W2 @ F.E3L), sgn * (W2 @ F.E3F), p["w2"])


def m_ewma(F, idx, p):
    W = ewma_weights(idx, F.n, p["halflife"])
    sgn = 1 if p["direction"] == "hot" else -1
    return compose(F, idx, sgn * (W @ F.E2), sgn * (W @ F.E3L), sgn * (W @ F.E3F), p["w2"])


def m_cross_prize(F, idx, p):
    """跨奖项关联：用过去各期六位数大奖号码的尾2/尾3/首3分布，预测下一期的二/三位数奖。"""
    W = window_weights(idx, F.n, p["W"])
    sgn = 1 if p["direction"] == "hot" else -1
    g = p["gamma"]  # 跨奖项特征与本奖项自身频率的混合权重
    S2 = g * zrow(W @ F.X2) + (1 - g) * zrow(W @ F.E2)
    S3L = g * zrow(W @ F.X3L) + (1 - g) * zrow(W @ F.E3L)
    S3F = g * zrow(W @ F.X3F) + (1 - g) * zrow(W @ F.E3F)
    return compose(F, idx, sgn * S2, sgn * S3L, sgn * S3F, p["w2"])


def _markov_logp(H, idx, lag, W, alpha):
    """逐位一阶（滞后 lag）马尔可夫：P(d_t | d_{t-lag})。返回 (len(idx), 位数, 10) 的 log 概率。"""
    n, P, _ = H.shape
    cnt = H.sum(2, keepdims=True)
    Hn = np.divide(H, cnt, out=np.zeros_like(H), where=cnt > 0)
    # O[j] = outer(源分布[j-lag], 目标计数[j])，j>=lag
    O = np.zeros((n, P, 10, 10))
    O[lag:] = Hn[:-lag, :, :, None] * H[lag:, :, None, :]
    C = np.concatenate([np.zeros((1, P, 10, 10)), np.cumsum(O, 0)])  # C[t] = sum_{j<t} O[j]
    idx = np.asarray(idx)
    T = C[idx] - C[np.clip(idx - W, 0, None)]                           # 仅用窗口 [t-W, t-1]
    trans = (T + alpha) / (T.sum(3, keepdims=True) + 10 * alpha)
    marg = (T.sum(2) + alpha) / (T.sum((2, 3))[..., None] + 10 * alpha)
    src = Hn[np.clip(idx - lag, 0, None)]                               # 第 t-lag 期（已知）
    has = src.sum(2, keepdims=True) > 0
    prob = np.where(has, np.einsum("tpa,tpab->tpb", src, trans), marg)
    return np.log(prob + EPS)


def _digits_to_scores(logp, width):
    """把逐位 log 概率加和为 100 或 1000 个候选的分数。"""
    k = 10 ** width
    c = np.arange(k)
    S = np.zeros((logp.shape[0], k))
    for p in range(width):
        S += logp[:, p, (c // 10 ** (width - 1 - p)) % 10]
    return S


def m_markov(F, idx, p):
    S2 = _digits_to_scores(_markov_logp(F.H["two"], idx, p["lag"], p["W"], p["alpha"]), 2)
    S3L = _digits_to_scores(_markov_logp(F.H["l3"], idx, p["lag"], p["W"], p["alpha"]), 3)
    S3F = _digits_to_scores(_markov_logp(F.H["f3"], idx, p["lag"], p["W"], p["alpha"]), 3)
    return compose(F, idx, S2, S3L, S3F, p["w2"])


def _ml_logp(F, H, idx, p, retrain=24):
    """逐位 10 分类；特征 = 过去 L 期同一奖项的逐位数字分布 + 是否月初开奖。
    每 retrain 期用 t 之前的数据重新训练（扩展窗口），严格不看未来。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    n, P, _ = H.shape
    L = p["L"]
    cnt = H.sum(2, keepdims=True)
    Hn = np.divide(H, cnt, out=np.zeros_like(H), where=cnt > 0).reshape(n, P * 10)
    avail = (cnt[:, 0, 0] > 0).astype(float)
    X = np.zeros((n, L * (P * 10 + 1) + 1))
    for l in range(1, L + 1):
        blk = slice((l - 1) * (P * 10 + 1), l * (P * 10 + 1))
        X[l:, blk] = np.column_stack([Hn[:-l], avail[:-l]])
    X[:, -1] = F.dom1
    idx = np.asarray(idx)
    out = np.full((len(idx), P, 10), np.log(0.1))
    model = {}
    for k, t in enumerate(idx):
        if k % retrain == 0:
            rows = np.arange(L, t)
            rows = rows[avail[rows] > 0]
            model = {}
            if len(rows) >= 30:
                for pos in range(P):
                    Xs, ys, ws = [], [], []
                    for dgt in range(10):
                        c = H[rows, pos, dgt]
                        m = c > 0
                        Xs.append(X[rows[m]]); ys.append(np.full(m.sum(), dgt)); ws.append(c[m])
                    Xs, ys, ws = np.vstack(Xs), np.concatenate(ys), np.concatenate(ws)
                    if p["algo"] == "logit":
                        clf = LogisticRegression(alpha=1.0 / p["C"], max_iter=300)
                    else:
                        clf = RandomForestClassifier(n_estimators=40, max_depth=p["max_depth"],
                                                     min_samples_leaf=5, random_state=0, n_jobs=4)
                    clf.fit(Xs, ys, sample_weight=ws)
                    model[pos] = clf
        for pos, clf in model.items():
            pr = np.full(10, 1e-4)
            pr[clf.classes_] += clf.predict_proba(X[t:t + 1])[0]
            out[k, pos] = np.log(pr / pr.sum())
    return out


def m_ml(F, idx, p):
    S2 = _digits_to_scores(_ml_logp(F, F.H["two"], idx, p), 2)
    S3L = _digits_to_scores(_ml_logp(F, F.H["l3"], idx, p), 3)
    S3F = _digits_to_scores(_ml_logp(F, F.H["f3"], idx, p), 3)
    return compose(F, idx, S2, S3L, S3F, p["w2"])


# ============================================================================ 实验变量模型
def m_meta(family):
    def f(F, idx, p):
        return mp.meta_tickets(family, p, F.bases, idx)
    return f


def m_hybrid(F, idx, p):
    """纯数据 EWMA 分数 + β×(候选号码与玄学取数一致) —— 检验玄学变量是否带来增量。"""
    W = ewma_weights(idx, F.n, p["halflife"])
    sgn = 1 if p["direction"] == "hot" else -1
    S2, S3L, S3F = zrow(sgn * (W @ F.E2)), zrow(sgn * (W @ F.E3L)), zrow(sgn * (W @ F.E3F))
    mt = mp.meta_tickets(p["meta_family"], p["meta_params"], F.bases, idx)
    r = np.arange(len(idx))
    S2[r, mt % 100] += p["beta"]
    S3L[r, mt % 1000] += p["beta"]
    S3F[r, mt // 1000] += p["beta"]
    return compose(F, idx, S2, S3L, S3F, p["w2"])


# ============================================================================ 基线（不调参）
def m_random(F, idx, p):
    return np.array([np.random.default_rng([7, int(t)]).integers(0, 1_000_000) for t in idx], dtype=np.int64)


def m_repeat_last(F, idx, p):
    """直接买上一期的一等奖号码。"""
    return F.d.six["first"][np.asarray(idx) - 1, 0]


MODELS = {
    "random": m_random,
    "repeat_last": m_repeat_last,
    "freq_window": m_freq_window,
    "ewma": m_ewma,
    "cross_prize": m_cross_prize,
    "markov": m_markov,
    "ml": m_ml,
    "meihua": m_meta("meihua"),
    "ganzhi": m_meta("ganzhi"),
    "liuyao": m_meta("liuyao"),
    "hybrid": m_hybrid,
}
GROUP = {"random": "基线", "repeat_last": "基线", "freq_window": "纯数据", "ewma": "纯数据",
         "cross_prize": "纯数据", "markov": "纯数据", "ml": "纯数据",
         "meihua": "玄学实验", "ganzhi": "玄学实验", "liuyao": "玄学实验", "hybrid": "数据+玄学"}


def predict(family, F, idx, params):
    return MODELS[family](F, np.asarray(idx), params)
