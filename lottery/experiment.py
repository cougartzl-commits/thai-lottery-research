"""滚动回测、Optuna 调参、独立验证与多重比较校正。"""
from __future__ import annotations

import json
import time
from dataclasses import replace

import numpy as np
import optuna
import pandas as pd
from scipy.stats import beta as beta_dist

from .data import SIX_COLS, Draws, fmt6
from .models import GROUP, Features, predict
from .prizes import PRIZE_ORDER, baseline_prob, hit_matrix, payout, poisson_binomial_sf
from . import metaphysics as mp

optuna.logging.set_verbosity(optuna.logging.WARNING)

PRIZE_CN = {"first": "一等奖", "near_first": "近一等奖", "second": "二等奖", "third": "三等奖",
            "fourth": "四等奖", "fifth": "五等奖", "three_first": "前三位", "three_last": "后三位",
            "two": "后两位"}

# 玄学变体的完整网格（空间小，穷举）
META_GRID = {
    "meihua": {"number_system": ["xiantian", "houtian"], "order": mp.MEIHUA_ORDERS, "qigua": ["ymdh", "md"]},
    "ganzhi": {"mapping": mp.GANZHI_MAPS, "order": list(mp.GANZHI_ORDERS)},
    "liuyao": {"qigua": ["ymdh", "md"], "mapping": ["ordinal", "hetu_yinyang"],
               "order": ["bottom_up", "top_down"], "gua": ["ben", "bian"]},
}
META_VARIANTS = [(fam, dict(zip(g, combo)))
                 for fam, g in META_GRID.items()
                 for combo in __import__("itertools").product(*g.values())]


def suggest(family, trial):
    if family == "freq_window":
        return dict(W=trial.suggest_int("W", 3, 300, log=True),
                    direction=trial.suggest_categorical("direction", ["hot", "cold"]),
                    w2=trial.suggest_float("w2", 0, 1))
    if family == "ewma":
        return dict(halflife=trial.suggest_float("halflife", 0.5, 200, log=True),
                    direction=trial.suggest_categorical("direction", ["hot", "cold"]),
                    w2=trial.suggest_float("w2", 0, 1))
    if family == "cross_prize":
        return dict(W=trial.suggest_int("W", 3, 300, log=True),
                    direction=trial.suggest_categorical("direction", ["hot", "cold"]),
                    gamma=trial.suggest_float("gamma", 0, 1), w2=trial.suggest_float("w2", 0, 1))
    if family == "markov":
        return dict(lag=trial.suggest_int("lag", 1, 3), W=trial.suggest_int("W", 10, 300, log=True),
                    alpha=trial.suggest_float("alpha", 0.01, 10, log=True), w2=trial.suggest_float("w2", 0, 1))
    if family == "ml":
        algo = trial.suggest_categorical("algo", ["logit", "rf"])
        p = dict(algo=algo, L=trial.suggest_int("L", 1, 4), w2=trial.suggest_float("w2", 0, 1))
        if algo == "logit":
            p["C"] = trial.suggest_float("C", 1e-3, 10, log=True)
        else:
            p["max_depth"] = trial.suggest_int("max_depth", 2, 8)
        return p
    if family in META_GRID:
        return {k: trial.suggest_categorical(k, v) for k, v in META_GRID[family].items()}
    if family == "hybrid":
        v = trial.suggest_int("meta_variant", 0, len(META_VARIANTS) - 1)
        fam, mpar = META_VARIANTS[v]
        return dict(meta_family=fam, meta_params=mpar,
                    halflife=trial.suggest_float("halflife", 0.5, 200, log=True),
                    direction=trial.suggest_categorical("direction", ["hot", "cold"]),
                    beta=trial.suggest_float("beta", 0, 3), w2=trial.suggest_float("w2", 0, 1))
    raise KeyError(family)


def evaluate(F, draws, family, params, idx):
    tickets = predict(family, F, idx, params)
    H = hit_matrix(draws, idx, tickets)
    return tickets, H, payout(H)


def tune(F, draws, family, idx_tune, n_trials, seed=0):
    """在调参集上（仍为逐期滚动预测）最大化“任意奖命中期数”。返回最优参数与全部试验记录。"""
    if family in ("random", "repeat_last"):
        return {}, pd.DataFrame()

    def obj(trial):
        p = suggest(family, trial)
        _, H, pay = evaluate(F, draws, family, p, idx_tune)
        trial.set_user_attr("hits", int(H.any(1).sum()))
        trial.set_user_attr("payout", int(pay.sum()))
        return H.any(1).sum() + pay.sum() / 1e10   # 命中期数为主，奖金仅作平局打破

    if family in META_GRID:
        sampler = optuna.samplers.GridSampler(META_GRID[family], seed=seed)
        n_trials = int(np.prod([len(v) for v in META_GRID[family].values()]))
    else:
        sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(obj, n_trials=n_trials)
    best = suggest(family, optuna.trial.FixedTrial(study.best_params))
    df = study.trials_dataframe()
    df.insert(0, "family", family)
    return best, df


def clopper_pearson(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta_dist.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta_dist.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def holm(p):
    p = np.asarray(p)
    m = len(p)
    o = np.argsort(p)
    adj = np.empty(m)
    run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1, run)
    return adj


def bh(p):
    p = np.asarray(p)
    m = len(p)
    o = np.argsort(p)[::-1]
    adj = np.empty(m)
    run = 1.0
    for r, i in enumerate(o):
        run = min(run, p[i] * m / (m - r))
        adj[i] = run
    return adj


def records_frame(draws, family, params, idx, tickets, H, pay, segment):
    rows = []
    pj = json.dumps(params, ensure_ascii=False, sort_keys=True)
    for k, t in enumerate(idx):
        hit_names = [PRIZE_CN[c] for j, c in enumerate(PRIZE_ORDER) if H[k, j]]
        rows.append({
            "draw_index": int(t), "draw_date": draws.dates[t].strftime("%Y-%m-%d"), "segment": segment,
            "model": family, "group": GROUP[family], "predicted": fmt6(tickets[k]),
            "actual_first": fmt6(draws.six["first"][t, 0]),
            "actual_three_first": " ".join(f"{x:03d}" for x in draws.three_first[t] if x >= 0),
            "actual_three_last": " ".join(f"{x:03d}" for x in draws.three_last[t] if x >= 0),
            "actual_two": f"{draws.two[t]:02d}",
            "hit_any": int(H[k].any()), "prizes_hit": "|".join(hit_names),
            "payout_baht": int(pay[k]), "cost_baht": 80, "params": pj,
        })
    return pd.DataFrame(rows)


def run_pipeline(draws: Draws, families, idx_tune, idx_hold, trials, seed=0, log=print):
    F = Features(draws)
    p0, ev0 = baseline_prob(draws)
    best, trials_all, recs, summ = {}, [], [], []
    for fam in families:
        t0 = time.time()
        params, tdf = tune(F, draws, fam, idx_tune, trials.get(fam, 50), seed=seed)
        best[fam] = params
        if len(tdf):
            trials_all.append(tdf)
        row = {"model": fam, "group": GROUP[fam], "params": json.dumps(params, ensure_ascii=False, sort_keys=True)}
        for seg, idx in (("tune(in-sample)", idx_tune), ("holdout", idx_hold)):
            tk, H, pay = evaluate(F, draws, fam, params, idx)
            recs.append(records_frame(draws, fam, params, idx, tk, H, pay, seg))
            k = int(H.any(1).sum())
            n = len(idx)
            key = "tune" if seg.startswith("tune") else "hold"
            row[f"{key}_n"] = n
            row[f"{key}_hits"] = k
            row[f"{key}_rate"] = k / n
            row[f"{key}_baseline_rate"] = float(p0[idx].mean())
            row[f"{key}_payout"] = int(pay.sum())
            row[f"{key}_roi"] = pay.sum() / (80 * n) - 1
            if key == "hold":
                row["hold_p_value"] = poisson_binomial_sf(k, p0[idx])
                lo, hi = clopper_pearson(k, n)
                row["hold_ci_low"], row["hold_ci_high"] = lo, hi
                for j, c in enumerate(PRIZE_ORDER):
                    row[f"hold_hits_{c}"] = int(H[:, j].sum())
        summ.append(row)
        log(f"  {fam:12s} tune {row['tune_hits']:3d}/{row['tune_n']} ({row['tune_rate']:.2%})  "
            f"holdout {row['hold_hits']:3d}/{row['hold_n']} ({row['hold_rate']:.2%})  "
            f"p={row['hold_p_value']:.3f}  [{time.time()-t0:.0f}s]")
    S = pd.DataFrame(summ)
    S["hold_p_holm"] = holm(S["hold_p_value"])
    S["hold_q_bh"] = bh(S["hold_p_value"])
    S["meets_5pct_point"] = S["hold_rate"] >= 0.05
    S["reliable_5pct"] = (S["hold_rate"] >= 0.05) & (S["hold_p_holm"] < 0.05)
    return dict(F=F, p0=p0, ev0=ev0, best=best, summary=S,
                records=pd.concat(recs, ignore_index=True),
                trials=pd.concat(trials_all, ignore_index=True) if trials_all else pd.DataFrame())


# ============================================================================ 防泄漏检验
def leakage_test(draws, family, params, ts, seed=0):
    """把第 t 期及之后的全部开奖结果换成随机数，重新预测第 t 期；结果必须完全一致。"""
    F = Features(draws)
    rng = np.random.default_rng(seed)
    ok = True
    for t in ts:
        a = predict(family, F, [t], params)[0]
        d2 = scramble_future(draws, t, rng)
        b = predict(family, Features(d2), [t], params)[0]
        ok &= (a == b)
    return bool(ok)


def scramble_future(draws, t, rng):
    six = {c: v.copy() for c, v in draws.six.items()}
    for c in SIX_COLS:
        m = six[c][t:] >= 0
        six[c][t:][m] = rng.integers(0, 1_000_000, m.sum())
    tf, tl, two = draws.three_first.copy(), draws.three_last.copy(), draws.two.copy()
    m = tf[t:] >= 0; tf[t:][m] = rng.integers(0, 1000, m.sum())
    m = tl[t:] >= 0; tl[t:][m] = rng.integers(0, 1000, m.sum())
    two[t:] = rng.integers(0, 100, len(two) - t)
    return replace(draws, six=six, three_first=tf, three_last=tl, two=two)


# ============================================================================ 合成数据（零假设校准 / 阳性对照）
def synthetic(draws: Draws, rng, plant_two=None, plant_prob=0.0):
    """保持期数、日期与奖项结构不变，号码均匀随机。可选：在后两位奖中植入偏差。"""
    six = {}
    for c in SIX_COLS:
        m = draws.six[c] >= 0
        arr = np.full_like(draws.six[c], -1)
        arr[m] = rng.integers(0, 1_000_000, m.sum())
        six[c] = arr
    six["near_first"] = np.column_stack([(six["first"][:, 0] - 1) % 1_000_000, (six["first"][:, 0] + 1) % 1_000_000])
    tf = np.where(draws.three_first >= 0, rng.integers(0, 1000, draws.three_first.shape), -1)
    tl = np.where(draws.three_last >= 0, rng.integers(0, 1000, draws.three_last.shape), -1)
    two = rng.integers(0, 100, draws.n)
    if plant_two is not None:
        two = np.where(rng.random(draws.n) < plant_prob, plant_two, two)
    return replace(draws, six=six, three_first=tf, three_last=tl, two=two)


# ============================================================================ 二次分析：嵌套滚动重调参
def nested_walk_forward(draws, families, start, warmup, block, trials, seed=0, log=print, F=None):
    """每 block 期，用此前全部数据（其本身也是逐期滚动预测）重新调参，再预测接下来的 block 期。
    得到从 start 到最后一期的完全样本外预测序列，样本量比固定验证集大，检验功效更高。"""
    F = F or Features(draws)
    p0, _ = baseline_prob(draws)
    recs, summ = [], []
    for fam in families:
        t0 = time.time()
        tk_all, H_all, pay_all, idx_all, plist = [], [], [], [], []
        for b in range(start, draws.n, block):
            idx_b = np.arange(b, min(b + block, draws.n))
            params, _ = tune(F, draws, fam, np.arange(warmup, b), trials.get(fam, 30), seed=seed)
            tk, H, pay = evaluate(F, draws, fam, params, idx_b)
            recs.append(records_frame(draws, fam, params, idx_b, tk, H, pay, f"nested_oos(retuned@{b})"))
            H_all.append(H); pay_all.append(pay); idx_all.append(idx_b)
        H = np.vstack(H_all); pay = np.concatenate(pay_all); idx = np.concatenate(idx_all)
        k, n = int(H.any(1).sum()), len(idx)
        lo, hi = clopper_pearson(k, n)
        summ.append(dict(model=fam, group=GROUP[fam], n=n, hits=k, rate=k / n, baseline_rate=float(p0[idx].mean()),
                         p_value=poisson_binomial_sf(k, p0[idx]), ci_low=lo, ci_high=hi,
                         payout=int(pay.sum()), roi=pay.sum() / (80 * n) - 1))
        log(f"  {fam:12s} 嵌套样本外 {k:3d}/{n} ({k/n:.2%})  p={summ[-1]['p_value']:.3f}  [{time.time()-t0:.0f}s]")
    S = pd.DataFrame(summ)
    S["p_holm"] = holm(S["p_value"])
    S["q_bh"] = bh(S["p_value"])
    S["reliable_5pct"] = (S["rate"] >= 0.05) & (S["p_holm"] < 0.05)
    return S, pd.concat(recs, ignore_index=True)
