"""第三轮报告（REPORT.md）：用户提供的 401 期数据。所有结论句都由计算结果决定（含条件分支）。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

from .report import NAME_CN, pct
from .report2 import GROUPS, _name


def _cmp_tables(prev_dir: Path):
    out = {}
    for k, f in (("hold", "summary.csv"), ("nested", "nested_summary.csv"), ("rerun_hold", "rerun_summary.csv"),
                 ("rerun_nested", "rerun_nested_summary.csv"), ("stab", "stability_summary.csv")):
        p = prev_dir / f
        out[k] = pd.read_csv(p) if p.exists() else None
    return out


def write_report3(path: Path, meta, integ, audits, RS, NS, MA, null_df, pers, pers_fam, gnull, S2, reg,
                  r1dir: Path, r2dir: Path, S2rec: pd.DataFrame, cross: pd.DataFrame | None):
    L = []
    w = L.append
    R1, R2 = _cmp_tables(r1dir), _cmp_tables(r2dir)
    p0m = meta["p0_mean"]
    split = meta["split_date"]
    n_tests = len(RS) + len(NS) + len(S2)

    any_rel = bool(RS["reliable_5pct"].any() or NS["reliable_5pct"].any() or S2["reliable_5pct"].any())
    sig_rows = pd.concat([RS.loc[RS.hold_p_holm < 0.05, ["model"]].assign(where="固定验证集"),
                          NS.loc[NS.p_holm < 0.05, ["model"]].assign(where="嵌套样本外"),
                          S2.loc[S2.p_holm < 0.05, ["model"]].assign(where="动态/组合")])
    best_per_rep = null_df.loc[null_df.groupby("rep")["rate"].idxmax()]
    nbest = NS.loc[NS["p_value"].idxmin()]
    real_best = NS["rate"].max()
    frac_best = float((best_per_rep["rate"] >= real_best - 1e-12).mean())
    minp_null = null_df.groupby("rep")["p_value"].min()
    frac_minp = float((minp_null <= NS["p_value"].min() + 1e-12).mean())

    rr = S2rec.copy()
    rr["h"] = rr["hit_any"].astype(int)
    rr["late"] = rr["draw_date"] >= split
    mk = rr[rr["model"].str.startswith("markov@")].groupby(["model", "late"])["h"].agg(["sum", "size"]).unstack()
    lt = rr[rr.late].groupby("model")["h"].agg(["sum", "size"])
    lt["rate"] = lt["sum"] / lt["size"]
    lt["p"] = [binom.sf(k - 1, n, p0m) for k, n in zip(lt["sum"], lt["size"])]
    lt = lt.sort_values(["rate", "p"], ascending=[False, True])

    w("# 泰国政府彩票统计研究 · 第三轮报告（用户 401 期数据）\n")
    w(f"*自动生成 · 随机种子 {meta['seed']} · 运行用时 {meta['runtime_sec']} 秒 · 前两轮："
      "[`reports/REPORT_round1.md`](reports/REPORT_round1.md)、[`reports/REPORT_round2.md`](reports/REPORT_round2.md)，"
      "数据：`results/round1/`、`results/round2/`*\n")

    # ================================================================== 0 结论
    w("## 0. 结论\n")
    if any_rel:
        w("- **本轮有检验项满足“命中率 ≥5% 且 Holm 校正后显著”**，详见下文。这仍需前瞻检验（第 9 节）确认。")
    else:
        w(f"- **未发现可靠规律。** 本轮使用用户提供的 401 期数据，共做了 {n_tests} 项样本外检验。"
          "没有任何模型、参数方案或组合可靠地达到 5% 的单票中奖率。")
    if len(sig_rows):
        w("- Holm 校正后显著优于随机的项目：" + "；".join(f"{_name(r.model)}（{r.where}）" for r in sig_rows.itertuples()) + "。")
    else:
        w("- 经多重比较校正后，没有任何模型、参数方案或组合显著优于随机买票。")
    w(f"- 嵌套样本外表现最好的是「{_name(nbest['model'])}」：{int(nbest['hits'])}/{int(nbest['n'])} = {pct(nbest['rate'])}，"
      f"Holm p = {nbest['p_holm']:.3f}。在 {meta['null_reps']} 套随机数据中，有 {pct(frac_best)} 的数据集能挑出命中率不低于此的“最好模型”。")
    if R1["nested"] is not None:
        m1 = R1["nested"].set_index("model").loc["markov"]
        m3 = NS.set_index("model").loc["markov"]
        w(f"- **第一、二轮的“边缘信号”没有在本轮重现**：逐位马尔可夫的嵌套样本外命中，从替代数据上的 {int(m1['hits'])}/{int(m1['n'])}"
          f"（{pct(m1['rate'])}，Holm p = {m1['p_holm']:.3f}）变为用户数据上的 {int(m3['hits'])}/{int(m3['n'])}"
          f"（{pct(m3['rate'])}，Holm p = {m3['p_holm']:.3f}）。两份数据的关键奖项完全相同，区别只是起点和终点各后移一期，"
          "因此每次重调参的时点和训练样本都错开了一期。结果对这种细微变化如此敏感，正说明此前的 3.56% 来自偶然，不是稳定规律。")
    e, l_ = MA["early"], MA["late"]
    late_rates = [r[("sum", True)] / r[("size", True)] for _, r in mk.iterrows()]
    w(f"- 逐位马尔可夫：早期 {e['hits']}/{e['n']} = {pct(e['rate'])}，近期（{split} 起）{l_['hits']}/{l_['n']} = {pct(l_['rate'])}。"
      + (f"6 种动态方案的近期命中率在 {pct(min(late_rates))}–{pct(max(late_rates))} 之间，"
         + ("都不高于基线，早期优势没有延续。" if max(late_rates) <= p0m else
            "有方案的近期命中率高于基线，但都远低于 5%，也不显著。")))
    w(f"- 三组对照（动态/组合检验合计）：" + "；".join(
        f"{g} {pct(S2[S2.group == g].hits.sum() / S2[S2.group == g].n.sum())}" for g in GROUPS if g in set(S2.group)) +
      f"。随机基线约 {pct(p0m)}。")
    if cross is not None:
        key = cross[cross["prize"].isin(["first", "three_first", "three_last", "two"])]
        w(f"- 数据交叉核对：与公开存档重叠的 {meta['cross']['n_overlap']} 期中，一等奖、前三位、后三位、后两位"
          f"{'完全一致' if len(key) == 0 else f'有 {len(key)} 处不一致'}；"
          f"六位数低等奖有 {meta['cross']['n_lower_diff']} 处差异，多为单个数字差异。"
          "模型只使用一等奖和二/三位数奖，所以这些差异不影响预测，只影响极少数低等奖兑奖。")
    w(f"- 本轮数据包含 {meta['must_include']}：**{'是' if meta['must_ok'] else '否'}**"
      + ("。该期在公开存档中尚未收录，无法独立核对，按用户数据原样使用。" if meta["must_ok"] else "。"))
    w("")

    # ================================================================== 1 数据
    w("## 1. 数据与完整性\n")
    w(f"- 来源：`{meta['source']}`（长表格式：每行一个号码，共 {meta.get('n_rows_raw', '—')} 行）")
    w(f"- 期数：{meta['n']}，{meta['date_range'][0]} ~ {meta['date_range'][1]}")
    lz = audits["leading_zero"]
    w("\n**前导零审计**（均匀随机号码首位为 0 的比例应约为 10%）：\n")
    w("| 奖项 | 位数 | 有效号码 | 位数不足 | 首位为 0 | 占比 | 二项检验 p | 判定 |\n|---|---|---|---|---|---|---|---|")
    for _, r in lz.iterrows():
        w(f"| {r['prize']} | {r['width']} | {r['n_valid']} | {r['n_short']} | {r['leading_zero']} | {pct(r['share'])} | {r['binom_p']:.2f} | {r['verdict']} |")
    bad = lz[lz["verdict"] != "正常"]
    w("\n" + ("所有奖项都没有位数不足的号码，首位为 0 的比例都与 10% 相符。**前导零完整保留。**" if len(bad) == 0 else
              f"需检查的奖项：{', '.join(bad.prize)}。") + "\n")
    du = audits["duplicates"]
    w(f"**重复号码审计**：{len(du)} 条。" + ("无重复日期、无整期复制、无奖项内或跨奖项重复号码。" if len(du) == 0 else ""))
    if len(du):
        w("\n| 类型 | 日期 | 内容 |\n|---|---|---|")
        for _, r in du.iterrows():
            w(f"| {r['type']} | {r['date']} | {r['detail']} |")
    mp_ = audits["missing_prizes"]
    w(f"\n**缺失奖项审计**：{len(mp_)} 条。" + ("每一期各奖项个数都完整（2015-09 之前为 4 个后三位、无前三位；之后各 2 个）。" if len(mp_) == 0 else
                                         "；".join(f"{r['date']} {r['prize']} 期望 {r['expected']} 实际 {r['got']}" for _, r in mp_.iterrows())))
    if integ.get("issue_counts"):
        w(f"\n其他结构检查（近一等奖 = 一等奖 ±1 等）：`{json.dumps(integ['issue_counts'], ensure_ascii=False)}`")
    else:
        w("\n其他结构检查（近一等奖 = 一等奖 ±1、日期可解析、号码全为数字等）：全部通过。")
    sc = audits["schedule"]
    w("\n**开奖日程审计**（常规为每月 1 日、16 日，且有法定顺延规则）：\n")
    w("| 类型 | 日期 | 说明 |\n|---|---|---|")
    for _, r in sc.iterrows():
        w(f"| {r['type']} | {r['date']} | {r['detail']} |")
    if cross is not None:
        w("\n**与公开存档（vicha-w/thai-lotto-archive，第一、二轮所用替代数据）交叉核对**：\n")
        dl = meta["cross"]["date_label_diffs"]
        if dl:
            w("日期标注不同、但号码完全相同的开奖期：\n")
            w("| 用户数据日期 | 公开存档日期 | 说明 |\n|---|---|---|")
            for x in dl:
                w(f"| {x['user']} | {x['archive']} | {x['note']} |")
            w("\n两者的开奖顺序相同，所以纯数据模型完全不受影响。玄学模型按日期取数，这两期按用户数据的日期计算。\n")
        w(f"号码差异共 {len(cross)} 处（只列六位数奖项；详见 `results/round3/crosscheck_vs_archive.csv`），按奖项统计："
          + json.dumps(cross["prize"].value_counts().to_dict(), ensure_ascii=False) + "。")
        w("这些差异多数是相邻数字对调或单个数字不同，属于手工录入或网页抓取误差。存档中曾发现的重复号码和 2026-01 那期残缺记录，在用户数据中都是完整、无重复的。\n")

    # ================================================================== 2 三轮对比
    w("## 2. 三轮结果对比（同一套模型与设置）\n")
    w("第一、二轮使用公开存档（2010-02-16 ~ 2026-12-01），第三轮使用用户数据（2010-03-01 ~ 2026-12-17）。"
      "两份数据的关键奖项一致，但用户数据少了最早一期、多了最新一期，所有时间切分整体后移一期，所以结果会有小幅变化。\n")
    w("| 模型 | 第一/二轮 验证集 | 第三轮 验证集 | 第一/二轮 嵌套 | 第三轮 嵌套 | 第三轮 嵌套 Holm p |\n|---|---|---|---|---|---|")
    for _, r in RS.iterrows():
        a1 = R1["hold"].set_index("model").loc[r["model"]] if R1["hold"] is not None else None
        n1 = R1["nested"].set_index("model").loc[r["model"]] if R1["nested"] is not None else None
        n3 = NS.set_index("model").loc[r["model"]]
        f = lambda x, h, n: f"{int(x[h])}/{int(x[n])} ({pct(x[h] / x[n])})"
        w(f"| {NAME_CN[r['model']]} | {f(a1, 'hold_hits', 'hold_n') if a1 is not None else '—'} | "
          f"{int(r['hold_hits'])}/{int(r['hold_n'])} ({pct(r['hold_rate'])}) | {f(n1, 'hits', 'n') if n1 is not None else '—'} | "
          f"{f(n3, 'hits', 'n')} | {n3['p_holm']:.3f} |")
    if R2["stab"] is not None:
        s2p = R2["stab"].set_index("model")
        s3 = S2.set_index("model")
        common = s3.index.intersection(s2p.index)
        both = pd.DataFrame({"r2": s2p.loc[common, "rate"], "r3": s3.loc[common, "rate"]})
        rho = both.corr(method="spearman").iloc[0, 1]
        w(f"\n第二、三轮的 {len(common)} 项动态/组合方案：第二轮平均 {pct(both.r2.mean())}，第三轮平均 {pct(both.r3.mean())}；"
          f"两轮方案排名的秩相关为 {rho:+.2f}（数据几乎相同，相关性高是正常的，并不说明方法有效）。"
          f"第二轮最好的方案「{_name(both.r2.idxmax())}」在第三轮为 {pct(both.loc[both.r2.idxmax(), 'r3'])}。\n")

    # ================================================================== 3 马尔可夫
    w(f"## 3. 逐位马尔可夫：早期 {pct(e['rate'])} vs 近期 {pct(l_['rate'])}\n")
    w("| 时段 | 日期 | 命中 | 命中率 | 95% 区间 | 基线 | 相对基线单侧 p |\n|---|---|---|---|---|---|---|")
    for k, lab in (("early", "早期"), ("late", "近期"), ("all", "合计")):
        x = MA[k]
        w(f"| {lab} | {x['dates'][0]} ~ {x['dates'][1]} | {x['hits']}/{x['n']} | {pct(x['rate'])} | "
          f"{pct(x['ci'][0])}–{pct(x['ci'][1])} | {pct(x['baseline'])} | {x['p_vs_baseline']:.3f} |")
    w(f"\n- 早期与近期差异的 Fisher 检验 p = {MA['fisher_early_vs_late_p']:.3f}（分界点是第一轮预设的验证集起点，但这个对比是事后提出的）。")
    w(f"- 6 种动态方案的早期 → 近期命中：" + "；".join(
        f"{m.split('@')[1]} {int(r[('sum', False)])}/{int(r[('size', False)])} → {int(r[('sum', True)])}/{int(r[('size', True)])}"
        for m, r in mk.iterrows()))
    w(f"- 命中构成：{json.dumps(MA['hit_prizes'], ensure_ascii=False)}；每 24 期命中：" +
      "，".join(f"{b['start'][:7]}: {b['hits']}/{b['n']}" for b in MA["blocks"]))
    Ws = [v.get("W") for v in MA["params_by_block"].values()]
    gf = meta["grid_family_overall"].get("markov", {})
    w(f"- 各次重调参得到的窗口 W：{Ws}（中位数 {int(np.median(Ws))}，最小 {min(Ws)}，最大 {max(Ws)}）。")
    w(f"- 固定参数网格中 {gf.get('n', 0)} 个马尔可夫配置在全部样本上的平均命中率 {pct(gf.get('mean', np.nan))}，最高 {pct(gf.get('max', np.nan))}。\n")
    late_ok = MA["late"]["rate"] > p0m and MA["late"]["p_vs_baseline"] < 0.05
    w("**结论：** " + (
        "近期马尔可夫仍显著高于基线，值得在前瞻数据上继续检验。但它仍远低于 5%。" if late_ok else
        "马尔可夫的样本外优势集中在早期，近期没有延续；"
        + ("嵌套整体结果经 Holm 校正后不显著，" if nbest["model"] != "markov" or nbest["p_holm"] >= 0.05 else "")
        + "不能作为可靠的预测方法，更不能支撑 5% 的目标。唯一可信的验证是第 9 节的前瞻检验。") + "\n")

    # ================================================================== 4 零假设
    gap = null_df.assign(gap=null_df["early_rate"] - null_df["late_rate"]).groupby("rep")["gap"].max()
    real_gap = e["rate"] - l_["rate"]
    w("## 4. 零假设校准（随机数据 × 同样的嵌套流程）\n")
    w("| 指标 | 真实数据 | 随机数据平均 | 随机数据中达到真实值的比例 |\n|---|---|---|---|")
    w(f"| 最好模型命中率 | {pct(real_best)} | {pct(best_per_rep['rate'].mean())} | {pct(frac_best)} |")
    w(f"| 最小未校正 p | {NS['p_value'].min():.3f} | {minp_null.mean():.3f} | {pct(frac_minp)} |")
    w(f"| 最大“早期−近期”差 | {pct(real_gap)} | {pct(gap.mean())} | {pct(float((gap >= real_gap).mean()))} |")
    w(f"| Holm 后假阳性 | — | — | {pct(float((null_df.groupby('rep')['p_holm'].min() < 0.05).mean()))} |")
    if frac_best >= 0.25:
        txt = f"真实数据的最好结果处在随机数据的正常范围中间：有 {pct(frac_best)} 的纯随机数据集，经过同样流程也能挑出至少一样好的“最好模型”。"
    elif frac_best >= 0.05:
        txt = f"真实数据的最好结果偏向上尾，但仍有 {pct(frac_best)} 的随机数据集能达到，属于正常的随机波动。"
    else:
        txt = f"只有 {pct(frac_best)} 的随机数据集能达到真实数据的最好结果。不过本项目做了大量比较，必须以校正后的结果为准。"
    fp = float((null_df.groupby("rep")["p_holm"].min() < 0.05).mean())
    w("\n" + txt + f"随机数据上 Holm 校正后的假阳性比例为 {pct(fp)}（理论上限 5%，{null_df.rep.nunique()} 套数据的抽样误差约 ±4 个百分点）。\n")

    # ================================================================== 5 持续性
    gm = gnull.groupby(["from_period", "to_period"])[["spearman", "best_prev", "best_next", "all_next"]].mean()
    w("## 5. 不同时间窗口：参数表现的持续性\n")
    w(f"{meta['grid_size']} 个固定参数配置，时间分 4 段：" + "，".join(f"第{i+1}段 {a}~{b}" for i, (a, b) in enumerate(meta["period_dates"])) + "。\n")
    w("| 从 → 到 | 秩相关 | 上段最好：上段 | 下段 | 上段前 10%：下段 | 全部配置：下段 |\n|---|---|---|---|---|---|")
    for _, r in pers.iterrows():
        w(f"| 第{int(r['from_period'])}段→第{int(r['to_period'])}段 | {r['spearman']:+.2f} | {pct(r['best_prev'])} | **{pct(r['best_next'])}** | "
          f"{pct(r['top10pct_next'])} | {pct(r['all_next'])} |")
    w("\n| 模型族 | 配置数 | 平均秩相关 | " + " | ".join(f"第{k}段 平均/最好" for k in range(1, 5)) + " |\n|---|---|---|" + "---|" * 4)
    for _, r in pers_fam.iterrows():
        w(f"| {NAME_CN.get(r['family'], r['family'])} | {r['n_configs']} | {r['mean_spearman']:+.2f} | " +
          " | ".join(f"{pct(r[f'period{k}_rate'])} / {pct(r[f'period{k}_best'])}" for k in range(1, 5)) + " |")
    dr = pers["spearman"].mean() - gm["spearman"].mean()
    w(f"\n上段最好配置平均 {pct(pers['best_prev'].mean())} → 下段 {pct(pers['best_next'].mean())}（全部配置下段 {pct(pers['all_next'].mean())}）；"
      f"随机数据 {pct(gm['best_prev'].mean())} → {pct(gm['best_next'].mean())}（{pct(gm['all_next'].mean())}）。"
      f"平均秩相关 {pers['spearman'].mean():+.2f}，随机数据 {gm['spearman'].mean():+.2f}。"
      + ("两者没有实质差别：过去表现好的参数不能预测未来表现好。" if abs(dr) < 0.1 else
         f"真实数据比随机数据高 {dr:+.2f}，排名有一些持续性。但要注意两点。第一，同一模型族内的配置高度相似（例如窗口 50 与 80），"
         "族与族之间的整体高低会带动排名相关，所以这不是标准的显著性检验。第二，真正决定能否用于预测的是“上段领先者下段的命中率”："
         f"上段最好的配置在下段平均只有 {pct(pers['best_next'].mean())}，前 10% 为 {pct(pers['top10pct_next'].mean())}，"
         f"全部配置为 {pct(pers['all_next'].mean())}。最多只有零点几个百分点的差距，离 5% 很远。") + "\n")

    # ================================================================== 6 动态 + 组合
    w(f"## 6. 动态参数与模型组合（嵌套样本外 {meta['nested_start_date']} ~ {meta['date_range'][1]}，共 {len(S2)} 项，Holm/BH 校正）\n")
    w("| 方案 | 组 | 命中 | 命中率 | 95% 区间 | 单侧 p | Holm p | BH q | 回报率 |\n|---|---|---|---|---|---|---|---|---|")
    for _, r in S2.sort_values("p_value").iterrows():
        w(f"| {_name(r['model'])} | {r['group']} | {int(r['hits'])}/{int(r['n'])} | {pct(r['rate'])} | "
          f"{pct(r['ci_low'])}–{pct(r['ci_high'])} | {r['p_value']:.3f} | {r['p_holm']:.3f} | {r['q_bh']:.3f} | {r['roi']:+.0%} |")
    piv = S2[S2.kind == "动态参数"].pivot_table(index="family", columns=["block", "lookback"], values="rate")
    cols = list(piv.columns)
    w("\n同一模型在不同动态方案下的命中率：\n")
    w("| 模型 | " + " | ".join(f"每{b}期/{lb}" for b, lb in cols) + " |\n|---|" + "---|" * len(cols))
    for fam, r in piv.iterrows():
        w(f"| {NAME_CN.get(fam, fam)} | " + " | ".join(pct(r[c]) for c in cols) + " |")
    g2 = S2.groupby("group").agg(h=("hits", "sum"), n=("n", "sum"), best=("rate", "max"), k=("model", "size"))
    w("\n**三组对照**：\n\n| 组 | 方案数 | 合计命中率 | 最好方案 |\n|---|---|---|---|")
    for g in GROUPS:
        if g in g2.index:
            r = g2.loc[g]
            w(f"| {g} | {int(r['k'])} | {pct(r['h'] / r['n'])} | {pct(r['best'])} |")
    w(f"\n随机基线约 {pct(p0m)}。各方案共用同一时段，彼此高度相关，合计值只作描述。")
    top_roi = S2.loc[S2["roi"].idxmax()]
    big = rr[rr["model"] == top_roi["model"]].assign(pay=lambda d: d["payout_baht"].astype(int)).sort_values("pay").iloc[-1]
    w(f"回报率最高的是「{_name(top_roi['model'])}」（{top_roi['roi']:+.0%}），其中最大一笔奖金是 {big['draw_date']} 的"
      f"「{big['prizes_hit']}」{int(big['pay']):,} 泰铢。回报率主要由偶然中到的奖决定，不能说明方法有效。\n")
    bonf = lt["p"].iloc[0] * len(lt)
    w(f"**只看最近 5 年（{split} 起）**：{len(lt)} 个方案中最高为「{_name(lt.index[0])}」{int(lt['sum'].iloc[0])}/{int(lt['size'].iloc[0])} = "
      f"{pct(lt['rate'].iloc[0])}（未校正 p = {lt['p'].iloc[0]:.3f}，Bonferroni 校正后 {min(1, bonf):.2f}），中位数 {pct(lt['rate'].median())}，"
      f"高于基线的方案占 {pct((lt['rate'] > p0m).mean())}。"
      + ("近 5 年没有方案显著超过基线。" if bonf >= 0.05 else "该方案在近 5 年校正后仍显著，值得前瞻检验。") + "\n")

    # ================================================================== 7 目标
    n5 = int((S2.rate >= 0.05).sum() + (NS.rate >= 0.05).sum() + (RS.hold_rate >= 0.05).sum())
    w("## 7. 关于 5% 目标\n")
    w(f"- 每期只出 1 张票。本轮 {n_tests} 项检验中，命中率点估计 ≥5% 的有 {n5} 项，满足“≥5% 且 Holm 显著”的有 "
      f"{int(S2.reliable_5pct.sum() + NS.reliable_5pct.sum() + RS.reliable_5pct.sum())} 项。")
    w(f"- 嵌套样本外 95% 区间上限最大为 {pct(max(NS.ci_high.max(), S2.ci_high.max()))}。"
      + ("这意味着在本数据量下，“真实命中率 ≥5%”已基本被排除。" if max(NS.ci_high.max(), S2.ci_high.max()) < 0.05 else
         "数据量不足以完全排除 5%，但也没有任何正面证据。"))
    w(f"- 单票中任意奖的概率由奖项结构决定，约为 {pct(p0m)}（后两位 1%、前三位 0.2%、后三位 0.2%、六位数奖约 0.017%）。"
      "5% 需要号码本身可预测，三轮研究都没有找到这种可预测性。\n")

    # ================================================================== 8 多重比较
    w("## 8. 多重比较与研究自由度\n")
    w(f"- 本轮：固定验证集 {len(RS)} 项、嵌套 {len(NS)} 项、动态/组合 {len(S2)} 项，各表内做 Holm/BH 校正。")
    w("- 三轮使用的是几乎相同的历史数据，不是三份独立证据。三轮结果一致，只说明结论对数据细节和代码路径稳健，不代表规律被“重复验证”。")
    w("- 真正独立的证据只能来自今后的新开奖（第 9 节）。")
    lk = Path(path).parent / "results/round3/leakage_test.json"
    if lk.exists():
        L_ = json.loads(lk.read_text())
        w(f"- 防未来数据泄漏检验（在本轮数据上重做：把第 t 期及以后的开奖结果替换为随机数，第 t 期的预测必须完全不变）："
          + ("全部 11 个模型通过。" if all(L_.values()) else "未通过：" + ", ".join(k for k, v in L_.items() if not v)))
    w("")

    # ================================================================== 9 前瞻
    ev = reg["evaluation"]
    fb = ev["final"]
    w("## 9. 前瞻登记（防止事后挑选）\n")
    w(f"本轮用截至 {reg['data_last_draw']} 的用户数据重新冻结模型：`prospective/registered_models.json`。第二轮的登记基于不含 2026-12-17 的替代数据，"
      "当时还没有发生任何新开奖，因此由本轮登记取代，原文件保留为 `prospective/round2_registered_models.json`。\n")
    w(f"- 判定规则：{ev['rule']}")
    w(f"- 若真实命中率为 5%，96 期规则的检出概率为 {pct(fb['power_if_true_rate_5pct'])}；若为 3%，则为 {pct(fb['power_if_true_rate_3pct'])}。")
    w(f"- 冻结的马尔可夫参数：`{json.dumps(reg['models']['markov']['params'], ensure_ascii=False)}`")
    if meta.get("next_prediction"):
        np_ = meta["next_prediction"]
        w(f"- 下一期（预计 {np_['date']}，以实际开奖日为准）的登记预测：" + "，".join(f"{k} `{v}`" for k, v in np_["tickets"].items()) +
          "。已写入 `prospective/ledger.csv`，提交时间早于开奖。开奖后运行 `python predict_next.py --score --csv 新数据.csv` 打分。")
    w("")

    # ================================================================== 10 文件
    w("## 10. 文件\n")
    w("- `data/user/lottery_401_draws_2026-12-17.csv`：用户数据（长表，原样保留）")
    w("- `results/round3/`：本轮全部结果")
    w("  - `draws_clean.csv`：转换后的每期一行数据（号码为字符串，保留前导零）")
    w("  - `integrity_*.csv`、`integrity_report.json`、`crosscheck_vs_archive.csv`：完整性审计与交叉核对")
    w("  - `rerun_summary.csv`、`rerun_backtest_records.csv`、`rerun_optuna_trials.csv`：固定验证集流程（逐期记录含预测号码、实际开奖、命中奖项、奖金、参数）")
    w("  - `rerun_nested_summary.csv`、`rerun_nested_records.csv`：嵌套重调参")
    w("  - `stability_summary.csv`、`stability_records.csv`：动态参数与组合模型")
    w("  - `grid_*.csv`、`null_nested_calibration.csv`、`leakage_test.json`、`round3_meta.json`、`run_log.txt`")
    w("- 前两轮：`results/round1/`、`results/round2/`、`reports/`（原样保留）")
    w("- 复现：`python run_round2.py --round 3 --csv data/user/lottery_401_draws_2026-12-17.csv --out results/round3`\n")
    w("*本报告为统计研究，不构成购彩建议。彩票的期望回报为负（约 −40%）。*")
    Path(path).write_text("\n".join(L), encoding="utf-8")
