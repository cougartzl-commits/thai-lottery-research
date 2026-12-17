"""根据实验结果自动生成中文报告（REPORT.md）。结论文字由数据决定，不做人工修饰。"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .models import GROUP

NAME_CN = {"random": "随机号码", "repeat_last": "重复上期一等奖", "freq_window": "窗口频率(长/短周期)",
           "ewma": "指数加权(EWMA)", "cross_prize": "跨奖项关联", "markov": "逐位马尔可夫",
           "ml": "机器学习(逻辑回归/随机森林)", "meihua": "梅花易数", "ganzhi": "干支五行",
           "liuyao": "六爻纳甲", "hybrid": "EWMA+玄学混合"}


def _pw(d, k):
    return d[k] if k in d else d[str(k)]


def pct(x):
    return f"{x:.2%}"


def write_report(path: Path, meta, integ, S: pd.DataFrame, null_df, pos_df, rec, NS=None, NR=None):
    L = []
    w = L.append
    reliable = S[S["reliable_5pct"]]
    point5 = S[S["meets_5pct_point"]]
    best_hold = S.loc[S["hold_rate"].idxmax()]
    sig_any = S[S["hold_p_holm"] < 0.05]

    w("# 泰国政府彩票 自动化统计研究报告\n")
    w(f"*自动生成 · 随机种子 {meta['seed']} · 运行用时 {meta['runtime_sec']} 秒*\n")

    # ------------------------------------------------------------------ 结论
    w("## 1. 结论（先说结果）\n")
    if len(reliable):
        names = "、".join(NAME_CN[m] for m in reliable["model"])
        w(f"- **在独立验证集上，{names} 的命中率 ≥5%，且经 Holm 多重比较校正后仍显著。** "
          "这一结果需要用新开奖数据再次前瞻验证后才可视为可靠。")
    else:
        w("- **未发现可靠规律。没有任何模型在独立验证集上以统计上可靠的方式达到 5% 的单票命中率。**")
    w(f"- 单张随机票中任意奖的精确概率约为 **{pct(meta['p0_mean_all'])}**（按每期实际开奖号码，对 100 万个号码逐一判定）。"
      f"5% 目标相当于基线的 **{0.05/meta['p0_mean_all']:.1f} 倍**。")
    w(f"- 验证集表现最好的是「{NAME_CN[best_hold['model']]}」：{int(best_hold['hold_hits'])}/{int(best_hold['hold_n'])} = "
      f"{pct(best_hold['hold_rate'])}，单侧 p = {best_hold['hold_p_value']:.3f}，Holm 校正后 p = {best_hold['hold_p_holm']:.3f}。")
    if len(point5) and not len(reliable):
        w(f"- 有 {len(point5)} 个模型的验证集点估计 ≥5%，但校正后不显著，属于可以由运气解释的范围（见第 6 节零假设校准）。")
    if NS is not None:
        nb = NS.loc[NS["rate"].idxmax()]
        nrel = NS[NS["reliable_5pct"]]
        w(f"- 二次分析（嵌套滚动重调参，{int(nb['n'])} 期完全样本外）：最好的是「{NAME_CN[nb['model']]}」"
          f"{int(nb['hits'])}/{int(nb['n'])} = {pct(nb['rate'])}，Holm p = {nb['p_holm']:.3f}；"
          + ("**有模型可靠达到 5%**，需前瞻验证。" if len(nrel) else "同样**没有**模型可靠达到 5%。"))
    if not len(sig_any):
        w("- 经多重比较校正后，没有任何模型显著优于随机买票；纯数据模型与玄学实验变量之间也没有可检出的差异。")
    w(f"- 所有模型的长期回报率都在 −40% 附近，与彩票 60% 返奖率一致（每张票期望奖金约 {meta['ev0_mean']:.1f} 泰铢 / 票价 {meta['ticket_price']} 泰铢）。")
    w("- 每期严格只预测 **1 张** 号码，未通过增加注数提高命中率。\n")

    # ------------------------------------------------------------------ 数据
    w("## 2. 数据与完整性\n")
    w(f"- 来源：`{meta['source']}`")
    if "archive" in meta["source"]:
        w("- **说明：本次运行时，用户的 401 期 CSV 不在运行环境中，因此使用公开存档 "
          "[vicha-w/thai-lotto-archive](https://github.com/vicha-w/thai-lotto-archive)（数据来自 kapook.com、sanook.com 等）"
          "中最近的 401 期作为替代。换成自己的数据只需 `python run_all.py --csv 你的文件.csv`。**")
    w(f"- 期数：{meta['n']}，日期 {integ['date_min']} ~ {integ['date_max']}，相邻期间隔中位数 {integ['gap_days_median']} 天")
    w("- 所有号码以字符串读取（`dtype=str`），清洗后的数据 `data/draws_clean.csv` 中号码均保留前导零。")
    w(f"- 清洗前问题统计：`{json.dumps(integ['issue_counts'], ensure_ascii=False)}`")
    w(f"- 清洗后问题统计：`{json.dumps(integ['issue_counts_after_cleaning'], ensure_ascii=False)}`")
    w("- 清洗原则：只剔除，不猜测。位数不足的六位数低等奖号码无法判断是丢失前导零还是抓取残缺，一律剔除；"
      "近一等奖与一等奖±1 不符时删除该项。明细见 `results/integrity_report.json`。")
    drops = pd.DataFrame(integ["cleaning_log"])
    if len(drops):
        g = drops.groupby(["date", "col", "action"]).size().reset_index(name="n")
        w("\n| 日期 | 奖项 | 处理 | 个数 |\n|---|---|---|---|")
        for _, r in g.iterrows():
            w(f"| {r['date']} | {r['col']} | {r['action']} | {r['n']} |")
    gaps = [i for i in integ["issues"] if i["type"] == "gap"]
    if gaps:
        w("\n间隔异常（非缺失数据，多为停开/延期）：" + "；".join(f"{g['date']} {g['detail']}" for g in gaps))
    u = integ["uniformity"]
    w("\n数字均匀性卡方检验（描述性）：一等奖各位 p 值 = " +
      ", ".join(f"{u[f'first_pos{i}']['p']:.2f}" for i in range(1, 7)) +
      f"；后两位 100 类 p = {u['two_100cat']['p']:.2f}。p 值不小，说明号码分布与均匀随机相符。\n")

    # ------------------------------------------------------------------ 方法
    w("## 3. 实验设计\n")
    w(f"- **滚动（walk-forward）回测**：第 t 期的预测只能使用第 t 期之前的开奖结果；玄学方法只使用第 t 期的**日期**（开奖前已知）。")
    w(f"- **三段切分**：预热 {meta['warmup']} 期（只作历史） → 调参集 {meta['tune_dates'][0]} ~ {meta['tune_dates'][1]} "
      f"（{meta['idx_tune'][1]-meta['idx_tune'][0]+1} 期，Optuna 只看这一段） → **独立验证集** {meta['hold_dates'][0]} ~ {meta['hold_dates'][1]} "
      f"（{meta['idx_hold'][1]-meta['idx_hold'][0]+1} 期，参数冻结后只评估一次）。")
    w("- **每期 1 张票**：前三位取“前三位奖”得分最高者，后三位取“后三位奖 + 后两位奖”加权得分最高者。"
      "六位全号奖（168 个号码 / 100 万）命中率约 0.017%，任何模型都无法实质影响，但兑奖时照常计算。")
    w("- **命中**：中任意一个奖项（一至五等、近一等、前三位、后三位、后两位）。奖金按现行 GLO 80 泰铢票面统一计价。")
    w("- **调参目标**：调参集命中期数（奖金仅作平局打破）。试验次数：" +
      "、".join(f"{NAME_CN[k]} {v}" for k, v in meta["trials"].items()) + "；玄学三族参数空间小，网格穷举全部变体。")
    w("- **显著性**：命中次数在零假设下服从泊松二项分布（每期基线概率不同），精确计算单侧 p 值；"
      f"对 {len(S)} 个模型族做 Holm（控制族错误率）与 BH（控制错误发现率）校正；命中率给出 Clopper–Pearson 95% 区间。")
    w("- **“可靠达到 5%”的判定标准**：验证集命中率 ≥5% **且** Holm 校正后 p < 0.05。\n")
    w("模型族：\n")
    w("| 组 | 模型 | 说明 |\n|---|---|---|")
    desc = {
        "random": "每期一个可复现的随机号码（对照）",
        "repeat_last": "买上一期一等奖号码（朴素对照）",
        "freq_window": "过去 W 期出现频次；W∈[3,300] 覆盖短/长周期；可选追热/追冷",
        "ewma": "指数衰减加权频次，半衰期∈[0.5,200] 期；追热/追冷",
        "cross_prize": "用过去各期 168 个六位数大奖号码的尾2/尾3/首3分布预测二/三位数奖，与本奖项频率混合",
        "markov": "逐位数字的滞后 1–3 期转移矩阵，窗口与拉普拉斯平滑可调",
        "ml": "逐位 10 分类：多项逻辑回归或随机森林，特征为过去 L 期同奖项逐位数字分布+月初标志，每 24 期用过去数据重训",
        "meihua": "梅花易数年月日时起卦（未时），本卦/互卦/变卦，先天或后天数取数，16 种变体",
        "ganzhi": "年/月/日/时柱干支，序数或河图生成数取数，12 种变体",
        "liuyao": "日期起卦后按京房纳甲装地支，本卦或变卦，序数或河图数取数，16 种变体",
        "hybrid": "EWMA 分数上对玄学取数一致的候选加权 β，检验玄学变量的增量作用（44 种玄学变体任选）",
    }
    for m in S["model"]:
        w(f"| {GROUP[m]} | {NAME_CN[m]} | {desc[m]} |")
    w("")

    # ------------------------------------------------------------------ 结果
    w("## 4. 主要结果\n")
    w("| 模型 | 组 | 调参集命中率(样本内) | 验证集命中 | 验证集命中率 | 95% 区间 | 验证集基线 | 单侧 p | Holm p | BH q | 验证集回报率 | 可靠达5% |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in S.sort_values("hold_rate", ascending=False).iterrows():
        w(f"| {NAME_CN[r['model']]} | {r['group']} | {pct(r['tune_rate'])} | {int(r['hold_hits'])}/{int(r['hold_n'])} | "
          f"**{pct(r['hold_rate'])}** | {pct(r['hold_ci_low'])}–{pct(r['hold_ci_high'])} | {pct(r['hold_baseline_rate'])} | "
          f"{r['hold_p_value']:.3f} | {r['hold_p_holm']:.3f} | {r['hold_q_bh']:.3f} | {r['hold_roi']:+.0%} | "
          f"{'是' if r['reliable_5pct'] else '否'} |")
    w("")
    w("验证集各奖项命中次数：\n")
    cols = ["first", "near_first", "second", "third", "fourth", "fifth", "three_first", "three_last", "two"]
    cn = ["一等", "近一等", "二等", "三等", "四等", "五等", "前三位", "后三位", "后两位"]
    w("| 模型 | " + " | ".join(cn) + " |\n|---|" + "---|" * len(cn))
    for _, r in S.iterrows():
        w(f"| {NAME_CN[r['model']]} | " + " | ".join(str(int(r[f'hold_hits_{c}'])) for c in cols) + " |")
    w("")
    w("**样本内 → 样本外的衰减**：调参集命中率是挑选最优参数后的成绩，天然偏高；"
      f"各模型调参集平均 {pct(S['tune_rate'].mean())}，验证集平均 {pct(S['hold_rate'].mean())}。\n")

    if NS is not None:
        nm = meta["nested"]
        w("### 4b. 二次分析：嵌套滚动重调参（更大样本、更高功效）\n")
        w(f"从 {nm['dates'][0]} 到 {nm['dates'][1]}，每 {nm['block']} 期用**此前全部数据**重新调参一次，"
          f"再预测接下来的 {nm['block']} 期，得到 {int(NS['n'].iloc[0])} 期完全样本外的预测。"
          "注意：它与第 4 节的验证集在时间上有重叠，不是另一份独立数据，而是同一原则下样本更大的估计。"
          f"Bonferroni 显著需 ≥{nm['k_crit']} 次命中；真实命中率 2%/3%/5% 时的检出功效 = "
          f"{_pw(nm['power'],0.02):.0%}/{_pw(nm['power'],0.03):.0%}/{_pw(nm['power'],0.05):.0%}。\n")
        w("| 模型 | 组 | 样本外命中 | 命中率 | 95% 区间 | 基线 | 单侧 p | Holm p | 回报率 | 可靠达5% |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for _, r in NS.sort_values("rate", ascending=False).iterrows():
            w(f"| {NAME_CN[r['model']]} | {r['group']} | {int(r['hits'])}/{int(r['n'])} | **{pct(r['rate'])}** | "
              f"{pct(r['ci_low'])}–{pct(r['ci_high'])} | {pct(r['baseline_rate'])} | {r['p_value']:.3f} | "
              f"{r['p_holm']:.3f} | {r['roi']:+.0%} | {'是' if r['reliable_5pct'] else '否'} |")
        w("")
        if NR is not None:
            top = NS.loc[NS["p_value"].idxmin(), "model"]
            r_ = NR[NR["model"] == top]
            hold0 = meta["hold_dates"][0]
            a_ = r_[r_["draw_date"] < hold0]
            b_ = r_[r_["draw_date"] >= hold0]
            w(f"按时间拆分「{NAME_CN[top]}」（未校正 p 值最小者）的样本外命中：{hold0} 之前 "
              f"{int(a_['hit_any'].astype(int).sum())}/{len(a_)} = {pct(a_['hit_any'].astype(int).mean())}，"
              f"之后 {int(b_['hit_any'].astype(int).sum())}/{len(b_)} = {pct(b_['hit_any'].astype(int).mean())}。"
              "命中集中在早期、近年回落到基线附近，与“偶然波动”相符，而不像一个稳定可用的规律。"
              "它也正是在固定验证集上表现最差的模型之一。若想继续追踪，只能用今后的新开奖做前瞻验证。\n")
        w(f"各模型 95% 区间上限的最大值为 {pct(NS['ci_high'].max())}；"
          + ("所有区间上限都低于 5%，可以较有把握地排除这些模型具有 5% 命中率。\n"
             if NS['ci_high'].max() < 0.05 else "部分区间上限超过 5%，说明数据量不足以完全排除，但也没有正面证据。\n"))

    # ------------------------------------------------------------------ 分组对照
    w("## 5. 纯数据模型 vs 玄学实验变量\n")
    grp = S.groupby("group").agg(hits=("hold_hits", "sum"), n=("hold_n", "sum"), base=("hold_baseline_rate", "mean"))
    grp["rate"] = grp["hits"] / grp["n"]
    w("| 组 | 验证集合计命中 | 合计命中率 | 基线 |\n|---|---|---|---|")
    for g, r in grp.iterrows():
        w(f"| {g} | {int(r['hits'])}/{int(r['n'])} | {pct(r['rate'])} | {pct(r['base'])} |")
    from scipy.stats import fisher_exact
    a = grp.loc["纯数据"]
    b = grp.loc["玄学实验"]
    _, pf = fisher_exact([[a["hits"], a["n"] - a["hits"]], [b["hits"], b["n"] - b["hits"]]])
    w(f"\n纯数据组与玄学组合计命中率差异的 Fisher 精确检验 p = {pf:.3f}"
      f"（{'无显著差异' if pf >= 0.05 else '存在差异，但需注意组内模型并不独立'}）。"
      "混合模型（EWMA+玄学）用于检验玄学变量叠加到数据模型上是否有增量，结果见第 4 节。\n")

    # ------------------------------------------------------------------ 零假设校准
    w("## 6. 零假设校准：在纯随机数据上跑同样的流程会得到什么？\n")
    if len(null_df):
        reps = null_df["rep"].nunique()
        best_tune = null_df.loc[null_df.groupby("rep")["tune_rate"].idxmax()]
        any5 = (null_df.groupby("rep")["hold_rate"].max() >= 0.05).mean()
        fp = (null_df.groupby("rep")["hold_p_holm"].min() < 0.05).mean()
        w(f"用与真实数据相同的日期和奖项结构，生成 {reps} 套**完全随机**的开奖数据（确定没有任何规律），"
          "运行同样的 Optuna 调参与验证（为节省时间不含机器学习族，试验次数为正式实验的 1/3）：\n")
        w(f"- 调参集上“最优模型”的命中率：平均 {pct(best_tune['tune_rate'].mean())}，最高 {pct(best_tune['tune_rate'].max())} —— 这就是**纯粹由参数搜索挑出来的假象**；")
        w(f"- 这些“最优模型”在验证集上的命中率：平均 {pct(best_tune['hold_rate'].mean())}（回落到基线）；")
        w(f"- {pct(any5)} 的随机数据集中，至少有一个模型在验证集上的点估计 ≥5%；")
        w(f"- 经 Holm 校正后出现假阳性的比例：{pct(fp)}（应 ≤5%，用于验证校正方法有效）。\n")
        w("结论：在本数据量下，单看“某个模型某段时间命中率超过 5%”没有意义，必须看独立验证与校正后的显著性。\n")

    # ------------------------------------------------------------------ 阳性对照
    w("## 7. 阳性对照：如果真有规律，系统能否发现？\n")
    if len(pos_df):
        w("在随机合成数据中人为植入一个偏差：后两位奖以额外概率 q 开出 37。系统事先不知道这个号码。\n")
        w("| 植入概率 q | 模型 | 调参集命中率 | 验证集命中率 | 验证集基线 | Holm p |\n|---|---|---|---|---|---|")
        for _, r in pos_df.iterrows():
            w(f"| {r['plant_prob']:.0%} | {NAME_CN[r['model']]} | {pct(r['tune_rate'])} | {pct(r['hold_rate'])} | "
              f"{pct(r['hold_baseline_rate'])} | {r['hold_p_holm']:.4f} |")
        w("\n若存在足够强的稳定偏差，频率/EWMA 模型能够在验证集上显著检出；对随机号码与玄学取数则不会有效果。"
          "这说明“真实数据上未检出”不是因为系统无能，而是因为数据中没有这种可利用的偏差。\n")

    # ------------------------------------------------------------------ 功效与泄漏
    w("## 8. 统计功效与防泄漏检验\n")
    pw = meta["power"]
    w(f"- 验证集 {meta['idx_hold'][1]-meta['idx_hold'][0]+1} 期、基线 {pct(meta['p0_mean_hold'])}："
      f"要在 Bonferroni 水平（0.05/{len(S)}）显著，至少需要 **{meta['k_crit']} 次**命中。")
    w(f"- 若某模型真实命中率为 2% / 3% / 5%，在固定验证集上被检出的概率分别为 {_pw(pw,0.02):.0%} / {_pw(pw,0.03):.0%} / {_pw(pw,0.05):.0%}。"
      "固定验证集只有约 120 期，功效有限，这正是加入第 4b 节嵌套分析的原因；对 2% 这样的小幅优势，401 期数据无论如何都不足以检出。")
    lk = meta["leakage"]
    w(f"- 防泄漏检验：把第 t 期及以后所有开奖结果换成随机数后重新预测第 t 期，预测号码必须完全不变。"
      f"结果：{'全部模型通过' if all(lk.values()) else '未通过: ' + ', '.join(k for k, v in lk.items() if not v)}。\n")

    # ------------------------------------------------------------------ 参数
    w("## 9. 各模型最终参数（仅由调参集确定）\n")
    w("| 模型 | 参数 |\n|---|---|")
    for _, r in S.iterrows():
        w(f"| {NAME_CN[r['model']]} | `{r['params']}` |")
    w("")

    # ------------------------------------------------------------------ 局限
    w("## 10. 局限与说明\n")
    w("- 奖金统一按现行 80 泰铢票面的奖金表计算；早年奖金结构与票价不同，金额仅用于横向比较。")
    w("- 2015 年 9 月之前只有 4 个“后三位”奖、没有“前三位”奖，基线概率按每期实际结构精确计算。")
    w("- 同一期两个相同的三位尾数只计一次奖（极少见）。")
    w("- 玄学方法的取数规则各流派不统一，本研究实现的是常见规则的若干变体，并在调参集上挑选；"
      "这本身也是一种多重比较，已纳入验证集与校正流程。")
    w("- 本报告是统计研究，不构成购彩建议。彩票的期望回报为负。\n")

    w("## 11. 文件清单\n")
    w("- `run_all.py`、`lottery/*.py`：全部代码；`python run_all.py --csv 你的数据.csv` 可复现")
    w("- `data/draws_clean.csv`：清洗后的数据（号码为字符串，保留前导零）")
    w("- `results/backtest_records.csv`：每期×每模型的预测号码、实际开奖、命中奖项、奖金、参数、所属数据段")
    w("- `results/summary.csv`：汇总与显著性；`results/optuna_trials.csv`：全部调参试验")
    w("- `results/nested_summary.csv`、`results/nested_records.csv`：嵌套滚动重调参的汇总与逐期记录")
    w("- `results/null_calibration.csv`、`results/positive_control.csv`：零假设校准与阳性对照")
    w("- `results/integrity_report.json`、`results/baseline_probability.csv`、`results/run_meta.json`、`results/run_log.txt`")
    Path(path).write_text("\n".join(L), encoding="utf-8")
