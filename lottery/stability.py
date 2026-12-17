"""第二轮：稳定性研究。

A. 逐位马尔可夫早期/近期差异分析
B. 参数网格持续性检验：某段时间表现好的参数，下一段是否仍然好？
C. 动态参数：不同重调参频率、不同回看窗口的嵌套滚动回测
D. 模型组合：数据模型等权集成、跟随领先者（动态选模型），三组对照
E. 零假设校准：在随机数据上重跑嵌套流程，得到“最好看的模型”的偶然分布
"""
from __future__ import annotations

import itertools
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, spearmanr

from . import metaphysics as mp
from .experiment import (GROUP, META_VARIANTS, bh, clopper_pearson, evaluate, holm, records_frame, tune)
from .models import (Features, _digits_to_scores, _markov_logp, compose, ewma_weights, predict,
                     window_weights, zrow)
from .prizes import PRIZE_ORDER, hit_matrix, payout, poisson_binomial_sf

DATA_FAMS = ["freq_window", "ewma", "cross_prize", "markov"]


# =============================================================================== 分数接口
def scores(family, F, idx, p):
    """返回 z 标准化后的 (S2, S3L, S3F)，用于组合模型。"""
    idx = np.asarray(idx)
    if family in ("freq_window", "ewma", "cross_prize"):
        W = window_weights(idx, F.n, p["W"]) if family != "ewma" else ewma_weights(idx, F.n, p["halflife"])
        sgn = 1 if p["direction"] == "hot" else -1
        if family == "cross_prize":
            g = p["gamma"]
            S = [g * zrow(W @ X) + (1 - g) * zrow(W @ E) for X, E in ((F.X2, F.E2), (F.X3L, F.E3L), (F.X3F, F.E3F))]
        else:
            S = [W @ F.E2, W @ F.E3L, W @ F.E3F]
        return [zrow(sgn * s) for s in S]
    if family == "markov":
        return [zrow(_digits_to_scores(_markov_logp(F.H[k], idx, p["lag"], p["W"], p["alpha"]), w))
                for k, w in (("two", 2), ("l3", 3), ("f3", 3))]
    raise KeyError(family)


def run_records(draws, name, group, idx, tickets, params_list, segment):
    H = hit_matrix(draws, idx, tickets)
    pay = payout(H)
    rec = records_frame(draws, "random", {}, idx, tickets, H, pay, segment)
    rec["model"] = name
    rec["group"] = group
    rec["params"] = params_list
    return H, pay, rec


def summarize(name, group, idx, H, pay, p0, extra=None):
    k, n = int(H.any(1).sum()), len(idx)
    lo, hi = clopper_pearson(k, n)
    return dict(model=name, group=group, n=n, hits=k, rate=k / n, baseline_rate=float(p0[idx].mean()),
                p_value=poisson_binomial_sf(k, p0[idx]), ci_low=lo, ci_high=hi,
                payout=int(pay.sum()), roi=pay.sum() / (80 * n) - 1, **(extra or {}))


def finalize(S):
    S = pd.DataFrame(S)
    S["p_holm"] = holm(S["p_value"])
    S["q_bh"] = bh(S["p_value"])
    S["reliable_5pct"] = (S["rate"] >= 0.05) & (S["p_holm"] < 0.05)
    return S


# =============================================================================== A. 马尔可夫分析
def markov_analysis(draws, p0, nested_records: pd.DataFrame, split_date: str, block=24):
    r = nested_records[nested_records["model"] == "markov"].copy()
    r["hit_any"] = r["hit_any"].astype(int)
    r["date"] = pd.to_datetime(r["draw_date"])
    idx = r["draw_index"].astype(int).to_numpy()
    early = r["date"] < pd.Timestamp(split_date)
    out = {}
    for name, m in (("early", early), ("late", ~early), ("all", early | ~early)):
        k, n = int(r.loc[m, "hit_any"].sum()), int(m.sum())
        lo, hi = clopper_pearson(k, n)
        out[name] = dict(hits=k, n=n, rate=k / n, baseline=float(p0[idx[m.to_numpy()]].mean()),
                         p_vs_baseline=poisson_binomial_sf(k, p0[idx[m.to_numpy()]]), ci=[lo, hi],
                         dates=[str(r.loc[m, "date"].min().date()), str(r.loc[m, "date"].max().date())])
    a, b = out["early"], out["late"]
    out["fisher_early_vs_late_p"] = float(fisher_exact([[a["hits"], a["n"] - a["hits"]],
                                                         [b["hits"], b["n"] - b["hits"]]])[1])
    # 命中构成与预测号码多样性
    hits = r[r["hit_any"] == 1]
    out["hit_prizes"] = hits["prizes_hit"].value_counts().to_dict()
    pred2 = r["predicted"].str[-2:]
    out["n_unique_pred_last2"] = int(pred2.nunique())
    out["top_pred_last2"] = pred2.value_counts().head(8).to_dict()
    # 预测号码在相邻期是否大量重复（“粘滞”程度）
    out["share_same_last2_as_prev_pred"] = float((pred2.values[1:] == pred2.values[:-1]).mean())
    # 参数随时间的漂移
    par = r.groupby("segment")["params"].first().map(json.loads)
    out["params_by_block"] = {k: v for k, v in par.items()}
    # 每 block 期的命中
    r["blk"] = (np.arange(len(r)) // block)
    blk = r.groupby("blk").agg(start=("draw_date", "first"), end=("draw_date", "last"),
                               hits=("hit_any", "sum"), n=("hit_any", "size"))
    out["blocks"] = blk.to_dict("records")
    return out


# =============================================================================== B. 参数网格持续性
def param_grid():
    g = []
    Ws = [3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300]
    for W, d, w2 in itertools.product(Ws, ["hot", "cold"], [0, 0.25, 0.5, 0.75, 1]):
        g.append(("freq_window", dict(W=W, direction=d, w2=w2)))
    for hl, d, w2 in itertools.product([0.5, 1, 2, 4, 8, 16, 32, 64, 128, 200], ["hot", "cold"], [0, 0.5, 1]):
        g.append(("ewma", dict(halflife=hl, direction=d, w2=w2)))
    for W, d, gm, w2 in itertools.product([5, 12, 30, 80, 200], ["hot", "cold"], [0, 0.5, 1], [0, 0.5, 1]):
        g.append(("cross_prize", dict(W=W, direction=d, gamma=gm, w2=w2)))
    for lag, W, al, w2 in itertools.product([1, 2, 3], [10, 20, 40, 80, 150, 300], [0.1, 1, 10], [0, 0.5, 1]):
        g.append(("markov", dict(lag=lag, W=W, alpha=al, w2=w2)))
    for fam, par in META_VARIANTS:
        g.append((fam, par))
    return g


def grid_hits(draws, F, idx, grid):
    """(配置数, len(idx)) 的“任意奖命中”矩阵。"""
    M = np.zeros((len(grid), len(idx)), dtype=bool)
    for j, (fam, p) in enumerate(grid):
        tk = predict(fam, F, idx, p)
        M[j] = hit_matrix(draws, idx, tk).any(1)
    return M


def persistence(M, grid, n_periods=4):
    """把时间分成若干段，检验：上一段表现最好的配置在下一段是否仍然优于平均。
    纯随机时，上一段的排名对下一段没有任何预测力（相关≈0，领先者≈平均）。"""
    T = M.shape[1]
    cuts = np.linspace(0, T, n_periods + 1).astype(int)
    R = np.stack([M[:, a:b].mean(1) for a, b in zip(cuts[:-1], cuts[1:])], 1)
    fams = np.array([g[0] for g in grid])
    rows = []
    for k in range(n_periods - 1):
        prev, nxt = R[:, k], R[:, k + 1]
        rho = spearmanr(prev, nxt).statistic
        top = prev >= np.quantile(prev, 0.9)
        best = prev == prev.max()
        rows.append(dict(from_period=k + 1, to_period=k + 2, spearman=float(rho),
                         top10pct_prev=float(prev[top].mean()), top10pct_next=float(nxt[top].mean()),
                         best_prev=float(prev[best].mean()), best_next=float(nxt[best].mean()),
                         all_next=float(nxt.mean()), n_best=int(best.sum())))
    fam_rows = []
    for f in np.unique(fams):
        m = fams == f
        rs = [spearmanr(R[m, k], R[m, k + 1]).statistic for k in range(n_periods - 1)]
        fam_rows.append(dict(family=f, n_configs=int(m.sum()), mean_spearman=float(np.nanmean(rs)),
                             **{f"period{k+1}_rate": float(R[m, k].mean()) for k in range(n_periods)},
                             **{f"period{k+1}_best": float(R[m, k].max()) for k in range(n_periods)}))
    return pd.DataFrame(rows), pd.DataFrame(fam_rows), R, cuts


# =============================================================================== C/D. 嵌套：动态参数与组合
def nested_generic(draws, F, p0, start, warmup, block, families, trials, lookback=None, seed=0):
    """对每个模型族做嵌套重调参，返回 {family: (idx, tickets, params_json_list)}。
    lookback=None 为扩展窗口；否则只用最近 lookback 期调参。"""
    out = {}
    for fam in families:
        tk_all, idx_all, pl = [], [], []
        for b in range(start, draws.n, block):
            lo = warmup if lookback is None else max(warmup, b - lookback)
            params, _ = tune(F, draws, fam, np.arange(lo, b), trials.get(fam, 50), seed=seed)
            idx_b = np.arange(b, min(b + block, draws.n))
            tk_all.append(predict(fam, F, idx_b, params))
            idx_all.append(idx_b)
            pl += [json.dumps(params, ensure_ascii=False, sort_keys=True)] * len(idx_b)
        out[fam] = (np.concatenate(idx_all), np.concatenate(tk_all), pl)
    return out


def tuned_params_by_block(draws, F, start, warmup, block, families, trials, seed=0):
    res = {}
    for fam in families:
        res[fam] = {}
        for b in range(start, draws.n, block):
            params, _ = tune(F, draws, fam, np.arange(warmup, b), trials.get(fam, 50), seed=seed)
            res[fam][b] = params
    return res


def ensemble_tickets(F, idx_b, fam_params, meta=None, beta=0.0):
    """等权组合各数据模型的 z 分数；可选加上玄学取数一致的加分（数据+玄学组合）。"""
    S2 = np.zeros((len(idx_b), 100)); S3L = np.zeros((len(idx_b), 1000)); S3F = np.zeros((len(idx_b), 1000))
    w2 = []
    for fam, p in fam_params.items():
        a, b, c = scores(fam, F, idx_b, p)
        S2 += a; S3L += b; S3F += c
        w2.append(p["w2"])
    S2, S3L, S3F = zrow(S2), zrow(S3L), zrow(S3F)
    if meta is not None and beta > 0:
        mt = mp.meta_tickets(meta[0], meta[1], F.bases, idx_b)
        r = np.arange(len(idx_b))
        S2[r, mt % 100] += beta; S3L[r, mt % 1000] += beta; S3F[r, mt // 1000] += beta
    return compose(F, idx_b, S2, S3L, S3F, float(np.mean(w2)))


def follow_the_leader(draws, F, hitmat, idx_all, tickets, names, start, block, warmup_idx):
    """在每个 block 开始时，选“到目前为止（只看已发生的期）样本外命中最多”的候选，用于下一 block。
    hitmat[c, t] 为候选 c 在第 idx_all[t] 期是否命中（候选的预测本身都是样本外的）。"""
    chosen, idx_out, tk_out = [], [], []
    for b in range(start, draws.n, block):
        past = idx_all < b
        score = hitmat[:, past].sum(1) if past.any() else np.zeros(len(names))
        c = int(np.argmax(score))
        cur = (idx_all >= b) & (idx_all < b + block)
        idx_out.append(idx_all[cur]); tk_out.append(tickets[c, cur])
        chosen += [names[c]] * int(cur.sum())
    return np.concatenate(idx_out), np.concatenate(tk_out), chosen


def meta_all_tickets(F, idx):
    return np.stack([mp.meta_tickets(f, p, F.bases, idx) for f, p in META_VARIANTS])
