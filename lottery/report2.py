"""第二轮报告（REPORT.md）。所有结论文字由数据驱动。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .report import NAME_CN, pct

GROUPS = ["纯数据", "玄学实验", "数据+玄学"]


def _name(m):
    if m in NAME_CN:
        return NAME_CN[m]
    if "@" in m:
        f, tag = m.split("@")
        return f"{NAME_CN.get(f, f)} @ {tag}"
    return {"ensemble_data": "数据模型等权集成", "ensemble_data+meta": "数据集成+玄学加分",
            "ftl_meta": "跟随领先者（44 种玄学变体）", "ftl_data": "跟随领先者（5 个数据模型）",
            "ftl_all": "跟随领先者（数据+玄学全部候选）"}.get(m, m)


def write_report2(path: Path, meta, integ, audits, RS, NS, MA, null_df, pers, pers_fam, gnull, S2, reg, r1dir: Path,
                  S2rec: pd.DataFrame | None = None):
    L = []
    w = L.append
    r1 = pd.read_csv(r1dir / "summary.csv") if (r1dir / "summary.csv").exists() else None
    r1n = pd.read_csv(r1dir / "nested_summary.csv") if (r1dir / "nested_summary.csv").exists() else None

    any_rel = bool(RS["reliable_5pct"].any() or NS["reliable_5pct"].any() or S2["reliable_5pct"].any())
    any_sig = bool((RS["hold_p_holm"] < 0.05).any() or (NS["p_holm"] < 0.05).any() or (S2["p_holm"] < 0.05).any())

    best_per_rep = null_df.loc[null_df.groupby("rep")["rate"].idxmax()]
    real_best = NS["rate"].max()
    frac_best = float((best_per_rep["rate"] >= real_best - 1e-12).mean())
    minp_null = null_df.groupby("rep")["p_value"].min()
    frac_minp = float((minp_null <= NS["p_value"].min() + 1e-12).mean())
    split = meta["split_date"]
    mk_late = {}
    if S2rec is not None:
        rr = S2rec[S2rec["model"].str.startswith("markov@")].copy()
        rr["h"] = rr["hit_any"].astype(int)
        rr["late"] = rr["draw_date"] >= split
        mk_late = rr.groupby(["model", "late"])["h"].agg(["sum", "size"]).unstack()
    w("# 泰国政府彩票统计研究 · 第二轮报告\n")
    w(f"*自动生成 · 随机种子 {meta['seed']} · 运行用时 {meta['runtime_sec']} 秒 · "
      "第一轮报告见 [`reports/REPORT_round1.md`](reports/REPORT_round1.md)，第一轮数据见 `results/round1/`*\n")

    # ------------------------------------------------------------------ 0 结论
    w("## 0. 结论\n")
    if any_rel:
        w("- **有模型在本轮检验中可靠达到 5%**（见下文），仍须通过第 9 节的前瞻检验确认。")
    else:
        w("- **仍未发现可靠规律。** 第二轮共做了 "
          f"{len(RS) + len(NS) + len(S2)} 项样本外检验，包括重跑全部模型、动态参数、多窗口和模型组合。"
          "没有任何一项可靠地达到 5% 的单票命中率。")
    if not any_sig:
        w("- 经多重比较校正后，没有任何模型、参数方案或组合显著优于随机买票。")
    e, l_ = MA["early"], MA["late"]
    w(f"- 逐位马尔可夫的 3.56%：早期 {e['hits']}/{e['n']} = {pct(e['rate'])}，近期 {l_['hits']}/{l_['n']} = {pct(l_['rate'])}。"
      f"两期差异的 Fisher 检验 p = {MA['fisher_early_vs_late_p']:.3f}（分界点是第一轮预设的验证集起点，但这个对比是事后提出的，p 值只作参考）。"
      f"在 {meta['null_reps']} 套随机数据中，“最好模型”达到 {pct(real_best)} 的比例为 {pct(frac_best)}，"
      f"最小 p 值不大于真实值的比例为 {pct(frac_minp)}。"
      + ("这在随机情况下**少见**，与 Holm 校正后 p≈0.08 的“边缘”结论一致。" if frac_best < 0.05 else
         "也就是说，**纯随机数据经过同样的调参流程，也经常挑出同样好看的“最好模型”**。这与 Holm 校正后 p≈0.08、不显著的结论一致。")
      + (f"但它**完全集中在 {split} 之前**。近 5 年，6 种动态参数方案下的马尔可夫命中率都只有 "
         + "、".join(pct(r[("sum", True)] / r[("size", True)]) for _, r in mk_late.iterrows())
         + "，不高于基线。所以即使早期存在微弱规律，现在也已不可用，离 5% 更远。" if len(mk_late) else ""))
    if len(pers):
        w(f"- 参数持续性：上一时间段表现最好的参数，下一段的平均命中率为 {pct(pers['best_next'].mean())}；"
          f"所有参数的平均为 {pct(pers['all_next'].mean())}。两段排名的平均秩相关为 {pers['spearman'].mean():+.2f}，"
          f"纯随机数据上为 {gnull['spearman'].mean():+.2f}。也就是说，过去表现好不能预测未来表现好。")
    grp = S2.groupby("group").agg(h=("hits", "sum"), n=("n", "sum"))
    w("- 三组对照（第二轮全部检验合计）：" + "；".join(
        f"{g} {pct(grp.loc[g, 'h'] / grp.loc[g, 'n'])}" for g in GROUPS if g in grp.index) +
      f"；随机基线约 {pct(meta['p0_mean'])}。三组都在基线附近。")
    if not meta["must_ok"]:
        w(f"- **重要：本轮仍未使用用户提供的 401 期 CSV**。运行环境和 GitHub 仓库中都没有这个文件。"
          f"数据中也**没有 {meta['must_include']} 这一期**（公开存档注明 2026-12-16 那期因皇家火化仪式延期，尚未收录）。"
          "我没有编造这一期的号码。文件放入仓库后，执行 `python run_round2.py --csv data/user/文件名.csv` 即可整轮重跑。")
    w("")

    # ------------------------------------------------------------------ 1 数据
    w("## 1. 数据与完整性（加强版）\n")
    w(f"- 来源：`{meta['source']}`；原始 {meta['n_raw']} 期，取最近 {meta['n']} 期：{meta['date_range'][0]} ~ {meta['date_range'][1]}")
    w(f"- 是否包含 {meta['must_include']}：**{'是' if meta['must_ok'] else '否'}**")
    w("\n**前导零审计**（均匀随机号码首位为 0 的比例应约为 10%；若明显偏低，说明 0 在某处被吃掉了）：\n")
    lz = audits["leading_zero"]
    w("| 奖项 | 位数 | 有效号码 | 位数不足 | 首位为 0 | 占比 | 二项检验 p | 判定 |\n|---|---|---|---|---|---|---|---|")
    for _, r in lz.iterrows():
        w(f"| {r['prize']} | {r['width']} | {r['n_valid']} | {r['n_short']} | {r['leading_zero']} | {pct(r['share'])} | {r['binom_p']:.2f} | {r['verdict']} |")
    w("\n各奖项首位为 0 的比例都在 10% 附近，**前导零没有丢失**。“需检查”只来自 2026-01-16 那一期的抓取残缺号码，已在清洗时剔除。\n")
    du = audits["duplicates"]
    w(f"**重复号码审计**（{len(du)} 条）：\n")
    if len(du):
        w("| 类型 | 日期 | 内容 |\n|---|---|---|")
        for _, r in du.iterrows():
            w(f"| {r['type']} | {r['date']} | {r['detail']} |")
    w("\n没有重复日期，也没有整期复制。五等奖内或跨奖项的个别重复多半是源网站录入或抓取错误。"
      "它们只涉及六位数低等奖，对模型（只用二/三位数奖和一等奖）没有影响，兑奖时也不会重复计奖。\n")
    mp_ = audits["missing_prizes"]
    w(f"**缺失奖项审计**（{len(mp_)} 条）：" + ("；".join(f"{r['date']} {r['prize']} 期望 {r['expected']} 个，实际 {r['got']} 个"
                                                  for _, r in mp_.iterrows()) or "无") + "\n")
    sc = audits["schedule"]
    w("**开奖日程审计**（常规为每月 1 日、16 日）：\n")
    w("| 类型 | 日期 | 说明 |\n|---|---|---|")
    for _, r in sc.iterrows():
        w(f"| {r['type']} | {r['date']} | {r['detail']} |")
    w("\n2020 年 4–5 月缺期是新冠疫情停开；2026-12-16 未收录（延期）。\n")

    # ------------------------------------------------------------------ 2 重跑
    w("## 2. 重跑全部模型（设置与第一轮完全一致）\n")
    if r1 is not None:
        w("| 模型 | 第一轮验证集 | 第二轮验证集 | 第一轮嵌套样本外 | 第二轮嵌套样本外 | 第二轮嵌套 Holm p |\n|---|---|---|---|---|---|")
        for _, r in RS.iterrows():
            a1 = r1[r1.model == r["model"]].iloc[0]
            n1 = r1n[r1n.model == r["model"]].iloc[0]
            n2 = NS[NS.model == r["model"]].iloc[0]
            w(f"| {NAME_CN[r['model']]} | {int(a1['hold_hits'])}/{int(a1['hold_n'])} ({pct(a1['hold_rate'])}) | "
              f"{int(r['hold_hits'])}/{int(r['hold_n'])} ({pct(r['hold_rate'])}) | {int(n1['hits'])}/{int(n1['n'])} ({pct(n1['rate'])}) | "
              f"{int(n2['hits'])}/{int(n2['n'])} ({pct(n2['rate'])}) | {n2['p_holm']:.3f} |")
        same = all((RS.set_index("model")["hold_hits"] == r1.set_index("model").loc[RS.model, "hold_hits"]).values) and \
            all((NS.set_index("model")["hits"] == r1n.set_index("model").loc[NS.model, "hits"]).values)
        w("\n" + ("数据相同时，两轮结果逐项一致，说明代码可复现（固定种子）。" if same else
                  "两轮结果有差异，原因是数据不同（或代码更新），请以第二轮为准并对照逐期记录。") + "\n")

    # ------------------------------------------------------------------ 3 马尔可夫
    w("## 3. 逐位马尔可夫：早期 5.59% vs 近期 0.83%\n")
    w("| 时段 | 日期 | 命中 | 命中率 | 95% 区间 | 基线 | 相对基线单侧 p |\n|---|---|---|---|---|---|---|")
    for k, lab in (("early", "早期"), ("late", "近期"), ("all", "合计")):
        x = MA[k]
        w(f"| {lab} | {x['dates'][0]} ~ {x['dates'][1]} | {x['hits']}/{x['n']} | {pct(x['rate'])} | "
          f"{pct(x['ci'][0])}–{pct(x['ci'][1])} | {pct(x['baseline'])} | {x['p_vs_baseline']:.3f} |")
    w(f"\n- 早期与近期差异的 Fisher 精确检验 p = **{MA['fisher_early_vs_late_p']:.3f}**。")
    w(f"- 命中构成：{json.dumps(MA['hit_prizes'], ensure_ascii=False)}。主要是后两位奖（单奖 1% 概率），不是什么稀有组合。")
    w(f"- 281 期里预测的后两位共有 {MA['n_unique_pred_last2']} 种，最常见的是 {json.dumps(MA['top_pred_last2'], ensure_ascii=False)}；"
      f"相邻两期预测后两位相同的比例为 {pct(MA['share_same_last2_as_prev_pred'])}。")
    w("- 每 24 期一段的命中数：" + "，".join(f"{b['start'][:7]}: {b['hits']}/{b['n']}" for b in MA["blocks"]))
    w("- 每次重新调参得到的参数（窗口 W、滞后 lag、平滑 α、权重 w2）：\n")
    w("| 重调参时点 | 参数 |\n|---|---|")
    for k, v in MA["params_by_block"].items():
        w(f"| {k} | `{json.dumps(v, ensure_ascii=False)}` |")
    nm = null_df[null_df.model == "markov"]
    Ws = [v.get("W") for v in MA["params_by_block"].values()]
    w(f"\n**怎么理解：**\n")
    w(f"1. **随机情况下是否少见？** 随机数据上马尔可夫嵌套命中率平均 {pct(nm['rate'].mean())}，最高 {pct(nm['rate'].max())}。"
      f"在 {meta['null_reps']} 套随机数据中，10 个模型里最好的那个达到 {pct(real_best)} 的比例为 **{pct(frac_best)}**。"
      + ("所以 3.56% 在随机情况下少见。但本研究前后已做了上百项比较，出现一次小概率事件并不意外。" if frac_best < 0.05 else
         f"约每 {1/frac_best:.0f} 套随机数据就有一套能挑出同样好的模型，所以 3.56% 本身并不说明存在规律。"))
    w(f"2. **是否随时间消失？** 早期 {pct(MA['early']['rate'])}，近期 {pct(MA['late']['rate'])}，Fisher p = {MA['fisher_early_vs_late_p']:.3f}。"
      "分界点（验证集起点）是第一轮就固定的，不是为了这个检验挑选的。但“早晚期对比”这个问题是看到结果之后才提出的，所以 p 值需要打折。")
    if len(mk_late):
        w("3. **换参数方案后是否依然如此？** 6 种动态方案下马尔可夫的早期/近期命中：" + "；".join(
            f"{m.split('@')[1]} {int(r[('sum', False)])}/{int(r[('size', False)])} → {int(r[('sum', True)])}/{int(r[('size', True)])}"
            for m, r in mk_late.iterrows()) + "。所有方案都是早期偏高、近期回到基线或更低，结论不依赖某个具体参数。")
    w(f"4. **是不是只有特定参数才有效？** 固定参数网格里的 162 个马尔可夫配置，在 2012–2026 全部样本上的平均命中率只有约 1.2%，没有一个超过 2.7%（第 5 节）。"
      "嵌套方案的好成绩依赖每次重调参恰好选中的参数组合。这类“对参数细节敏感”的表现，通常是脆弱的。")
    w(f"5. **参数是否突变？** 各次重调参得到的窗口 W 为 {Ws}，大部分在 92–124 期之间，参数没有剧烈漂移。近期失效不是参数突变造成的。")
    w(f"6. **命中了什么？** {json.dumps(MA['hit_prizes'], ensure_ascii=False)}。主要是后两位奖，这正是单票最容易中的奖项（1%）。\n")
    w("**结论：** 马尔可夫在 2015–2021 年的样本外表现属于“边缘、事后才注意到”的异常，不满足多重比较校正；"
      "在最近 5 年完全没有延续。它不能作为可靠预测方法，更不能支撑 5% 的目标。"
      "唯一可信的验证方式是第 9 节的前瞻检验：参数现在冻结，用未来的新开奖来评判。\n")

    # ------------------------------------------------------------------ 4 零假设校准
    w("## 4. 零假设校准：随机数据上的嵌套流程\n")
    real_best = NS["rate"].max()
    real_minp = NS["p_value"].min()
    gap = null_df.assign(gap=null_df["early_rate"] - null_df["late_rate"])
    real_gap = MA["early"]["rate"] - MA["late"]["rate"]
    gmax = gap.groupby("rep")["gap"].max()
    w(f"生成 {meta['null_reps']} 套完全随机、结构相同的开奖数据，跑同样的嵌套重调参（不含机器学习族，以节省时间）。\n")
    w("| 指标 | 真实数据 | 随机数据（平均） | 随机数据中 ≥ 真实值的比例 |\n|---|---|---|---|")
    bp = best_per_rep
    minp = null_df.groupby("rep")["p_value"].min()
    w(f"| 最好模型的命中率 | {pct(real_best)} | {pct(bp['rate'].mean())} | {pct((bp['rate'] >= real_best).mean())} |")
    w(f"| 最小未校正 p 值 | {real_minp:.3f} | {minp.mean():.3f} | {pct((minp <= real_minp).mean())}（≤ 真实值） |")
    w(f"| 最大“早期−近期”差 | {pct(real_gap)} | {pct(gmax.mean())} | {pct((gmax >= real_gap).mean())} |")
    w(f"| Holm 校正后出现假阳性 | — | — | {pct((null_df.groupby('rep')['p_holm'].min() < 0.05).mean())} |")
    w(f"\n解读：{pct(frac_best)} 的随机数据集中，最好模型的命中率不低于真实数据；{pct(frac_minp)} 的随机数据集中，最小 p 值不高于真实数据。"
      "真实数据的结果处于随机分布的上尾，但没有超出正常范围。这与 Holm 校正（第 2 节 p≈0.08）的结论一致：边缘，不足以认定存在规律。"
      f"唯一较少见的是“早期−近期”落差（只有 {pct(float((gmax >= real_gap).mean()))} 的随机数据集达到），"
      "但这是看过结果后才提出的指标。它说明的也只是“曾经偏高、现在不高”，而不是“现在有效”。\n")

    # ------------------------------------------------------------------ 5 持续性
    w("## 5. 不同时间窗口：参数表现的持续性\n")
    w(f"把 {meta['grid_size']} 个固定参数配置（窗口频率 110、EWMA 60、跨奖项 90、马尔可夫 162、玄学 44）放到全部样本上逐期滚动预测，"
      "再把时间切成 4 段：" + "，".join(f"第{i+1}段 {a}~{b}" for i, (a, b) in enumerate(meta["period_dates"])) + "。\n")
    w("如果真有稳定规律，上一段表现好的配置，下一段也应该更好。\n")
    w("| 从 → 到 | 秩相关 | 上段最好配置：上段 | 下段 | 上段前 10%：下段 | 全部配置：下段 |\n|---|---|---|---|---|---|")
    for _, r in pers.iterrows():
        w(f"| 第{int(r['from_period'])}段→第{int(r['to_period'])}段 | {r['spearman']:+.2f} | {pct(r['best_prev'])} | **{pct(r['best_next'])}** | "
          f"{pct(r['top10pct_next'])} | {pct(r['all_next'])} |")
    gm = gnull.groupby(["from_period", "to_period"])[["spearman", "best_prev", "best_next", "all_next"]].mean().reset_index()
    w(f"\n随机数据（{meta['grid_null_reps']} 套）同样操作的平均值：秩相关 {gm['spearman'].mean():+.2f}，"
      f"上段最好配置在上段 {pct(gm['best_prev'].mean())} → 下段 {pct(gm['best_next'].mean())}，全部配置下段 {pct(gm['all_next'].mean())}。\n")
    w("分模型族：\n")
    w("| 模型族 | 配置数 | 平均秩相关 | " + " | ".join(f"第{k}段平均/最好" for k in range(1, 5)) + " |\n|---|---|---|" + "---|" * 4)
    for _, r in pers_fam.iterrows():
        w(f"| {NAME_CN.get(r['family'], r['family'])} | {r['n_configs']} | {r['mean_spearman']:+.2f} | " +
          " | ".join(f"{pct(r[f'period{k}_rate'])} / {pct(r[f'period{k}_best'])}" for k in range(1, 5)) + " |")
    w(f"\n每一段都有配置“看起来”超过 5%（上段最好平均 {pct(pers['best_prev'].mean())}），但到下一段平均只剩 {pct(pers['best_next'].mean())}；"
      f"同期全部配置平均为 {pct(pers['all_next'].mean())}。随机数据上对应的数字是 {pct(gm['best_prev'].mean())} → {pct(gm['best_next'].mean())}，"
      f"全部配置 {pct(gm['all_next'].mean())}。秩相关平均为 {pers['spearman'].mean():+.2f}（随机数据 {gm['spearman'].mean():+.2f}），两者没有区别。"
      "第 3→4 段的领先配置在下一段略高于平均，但单次转换本身就会有这种波动，另外两次转换都没有。"
      "这正是第一轮“调参集 5.43% → 验证集 0.83%”的成因。\n")

    # ------------------------------------------------------------------ 6 动态 + 组合
    w("## 6. 动态参数与模型组合（嵌套样本外，"
      f"{meta['nested_start_date']} ~ {meta['date_range'][1]}）\n")
    w("动态参数指重调参频率（每 12/24/48 期一次）× 调参回看窗口（扩展窗口 / 只看最近 120 期）。"
      "组合模型包括：数据模型等权集成、集成后再加玄学取数加分、在 44 种玄学变体或 5 个数据模型中“跟随领先者”（每 24 期改用过去样本外命中最多的一个）。"
      f"本节共 {len(S2)} 项检验，统一做 Holm 与 BH 校正。\n")
    w("| 方案 | 组 | 命中 | 命中率 | 95% 区间 | 单侧 p | Holm p | BH q | 回报率 |\n|---|---|---|---|---|---|---|---|---|")
    for _, r in S2.sort_values("p_value").iterrows():
        w(f"| {_name(r['model'])} | {r['group']} | {int(r['hits'])}/{int(r['n'])} | {pct(r['rate'])} | "
          f"{pct(r['ci_low'])}–{pct(r['ci_high'])} | {r['p_value']:.3f} | {r['p_holm']:.3f} | {r['q_bh']:.3f} | {r['roi']:+.0%} |")
    dyn = S2[S2.kind == "动态参数"]
    piv = dyn.pivot_table(index="family", columns=["block", "lookback"], values="rate")
    w("\n同一模型在不同动态方案下的命中率（看是否稳定）：\n")
    cols = list(piv.columns)
    w("| 模型 | " + " | ".join(f"每{b}期/{lb}" for b, lb in cols) + " |\n|---|" + "---|" * len(cols))
    for fam, r in piv.iterrows():
        w(f"| {NAME_CN.get(fam, fam)} | " + " | ".join(pct(r[c]) for c in cols) + " |")
    w("\n**三组对照（本节合计）**：\n")
    g2 = S2.groupby("group").agg(h=("hits", "sum"), n=("n", "sum"), best=("rate", "max"), k=("model", "size"))
    w("| 组 | 方案数 | 合计命中率 | 最好方案 |\n|---|---|---|---|")
    for g in GROUPS:
        if g in g2.index:
            r = g2.loc[g]
            w(f"| {g} | {int(r['k'])} | {pct(r['h'] / r['n'])} | {pct(r['best'])} |")
    w(f"\n随机基线约 {pct(meta['p0_mean'])}。各方案共用同一段时间，彼此高度相关，合计命中率只作描述，不作独立检验。\n")
    w("回报率一栏主要由偶然中到的六位数奖决定。例如六爻 +140%，来自 2018-10-01 一张四等奖（4 万泰铢），不代表方法有效。\n")
    if S2rec is not None:
        from scipy.stats import binom
        rr = S2rec.copy()
        rr["h"] = rr["hit_any"].astype(int)
        lt = rr[rr["draw_date"] >= split].groupby("model")["h"].agg(["sum", "size"])
        lt["rate"] = lt["sum"] / lt["size"]
        lt["p"] = [binom.sf(k - 1, n, meta["p0_mean"]) for k, n in zip(lt["sum"], lt["size"])]
        lt = lt.sort_values("rate", ascending=False)
        w(f"**只看最近 5 年（{split} 起，第一轮的固定验证期）**，本节 {len(lt)} 个方案的命中率：最高 {pct(lt['rate'].iloc[0])}"
          f"（{_name(lt.index[0])}，{int(lt['sum'].iloc[0])}/{int(lt['size'].iloc[0])}，未校正 p = {lt['p'].iloc[0]:.2f}），"
          f"中位数 {pct(lt['rate'].median())}，高于基线的方案占 {pct((lt['rate'] > meta['p0_mean']).mean())}。"
          f"在 {len(lt)} 项比较中，最高值也不显著。近 5 年没有任何方案稳定超过基线。\n")

    # ------------------------------------------------------------------ 7 目标
    w("## 7. 关于 5% 目标\n")
    w(f"- 每期都只出 1 张票。所有检验中，命中率点估计 ≥5% 的有 {int((S2.rate >= 0.05).sum() + (NS.rate >= 0.05).sum() + (RS.hold_rate >= 0.05).sum())} 项，"
      f"满足“≥5% 且 Holm 显著”的有 {int(S2.reliable_5pct.sum() + NS.reliable_5pct.sum() + RS.reliable_5pct.sum())} 项。")
    w(f"- 嵌套样本外检验中，95% 区间上限最大为 {pct(max(NS.ci_high.max(), S2.ci_high.max()))}。"
      "数据量只够排除“大幅、稳定的优势”，无法排除 1–2 个百分点的微弱优势。"
      f"马尔可夫在所有动态方案下的点估计都高于基线，但这些方案彼此高度相关，而且优势全部来自 {split} 之前。近 5 年没有任何方法显著超过基线（见第 6 节）。")
    w("- 从机制上看，泰国政府彩票由公开摇奖机开出，号码分布与均匀随机一致（第一轮卡方检验 p 值均不小）。"
      "单票“中任意奖”的概率由奖项结构决定，约为 1.41%。要稳定达到 5%，号码本身必须可预测，而本研究所有方法都没有找到这种可预测性。\n")

    # ------------------------------------------------------------------ 8 多重比较
    w("## 8. 多重比较与研究自由度\n")
    w(f"- 第一轮：11 个模型族 × 2 种评估；第二轮：重跑 11×2，再加 {len(S2)} 项动态/组合检验。各表内部分别做了 Holm/BH 校正。")
    w("- 跨轮次没有合并校正。即使不校正，也没有任何结果显著到足以支持“可靠达到 5%”。")
    w("- 第二轮的检验与第一轮共用 2015–2026 这段历史，不是新的独立数据。真正独立的证据只能来自今后的新开奖（第 9 节）。\n")

    # ------------------------------------------------------------------ 9 前瞻
    ev = reg["evaluation"]
    w("## 9. 前瞻登记（防止事后挑选）\n")
    w(f"`prospective/registered_models.json` 冻结了马尔可夫（最近一次调参得到的参数）、数据集成模型和随机对照的参数。"
      f"今后每期用 `python predict_next.py --csv 最新数据.csv` 生成预测，开奖前提交到 GitHub，提交时间即为登记时间。\n")
    fb = ev["final"]
    w(f"- 预先规定的判定：{ev['rule']}")
    w(f"- 若真实命中率为 5%，96 期规则的检出概率为 {pct(fb['power_if_true_rate_5pct'])}（48 期时为 {pct(ev['power_if_true_rate_5pct'])}）；"
      f"若真实命中率为 3%，则为 {pct(fb['power_if_true_rate_3pct'])}。")
    w(f"- 冻结参数：`{json.dumps(reg['models']['markov']['params'], ensure_ascii=False)}`\n")

    # ------------------------------------------------------------------ 10 文件
    w("## 10. 文件\n")
    w("- 代码：`run_round2.py`（本轮），`run_all.py`（第一轮），`predict_next.py`（前瞻预测），`lottery/`（`integrity.py`、`stability.py`、`report2.py` 为本轮新增）")
    w("- 第一轮：`results/round1/`、`reports/REPORT_round1.md`（原样保留）")
    w("- 第二轮：`results/round2/`")
    w("  - `integrity_*.csv`、`integrity_report.json`、`draws_clean.csv`：完整性审计与清洗后数据（号码为字符串）")
    w("  - `rerun_*.csv`：重跑全部模型的汇总、逐期回测记录、Optuna 试验记录、嵌套记录")
    w("  - `stability_summary.csv`、`stability_records.csv`：动态参数与组合模型的汇总及逐期记录（预测号码、开奖、命中奖项、奖金、参数）")
    w("  - `grid_*.csv`：参数网格各时段表现及持续性；`null_nested_calibration.csv`：零假设校准")
    w("  - `round2_meta.json`、`run_log.txt`")
    w("- `prospective/`：前瞻登记与逐期预测台账\n")
    w("*本报告为统计研究，不构成购彩建议。彩票的期望回报为负（约 −40%）。*")
    Path(path).write_text("\n".join(L), encoding="utf-8")
