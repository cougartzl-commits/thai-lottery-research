# 泰国彩票联合研究 · 预计 2027-01-02

冻结于 2026-12-30T10:53:10+07:00（曼谷） · 训练截至 2026-12-17，共 401 期。

| 组别 | 六位数 | 前瞻中任意奖 / 期数 | 95% 精确区间 |
|---|---|---|---|
| 主模型 · 马尔可夫 R3 | `229408` | 0/0 | 暂无样本 |
| AI 集成 1 · 等权 R3 | `101106` | 0/0 | 暂无样本 |
| AI 集成 2 · 随机森林 + 频率 v1 | `901603` | 0/0 | 暂无样本 |
| 独立实验 · 贝叶斯 v1 | `911607` | 0/0 | 暂无样本 |
| 占卜实验 · 梅花日期法 v1 | `878678` | 0/0 | 暂无样本 |
| 均匀随机对照 R3 | `006947` | 0/0 | 暂无样本 |

### 单注中任意奖的研究目标

原主模型有效进度 0/96，命中 0 期。仅检验首批 96 期，不合并五组。
未到固定检验期，无法确认命中率超过 10% 或相对随机提升 10%。

[96 期检验能力与提前判断的误报风险](MONITORING_2027-01-01.md)

候选模型 Any v1 单独观察，已评分 0 期，命中 0 期。[目标、证据要求与历史试验](ANY_PRIZE.md)

前五行为研究组，最后一行为额外对照。区间按单模型独立同分布二项假设计算，仅作描述。公平开奖下单号一等奖概率为百万分之一。

第三轮历史探索（任意奖）：马尔可夫嵌套回测 7/281，95% 区间 1.01%–5.07%，Holm p=1.000。等权集成历史方案 0/281。401 期均匀基准约 1.4125%。这些方案与当前固定参数的前瞻成绩分开统计。新增三组无历史验证结论。

独立实验和占卜规则由两个隔离的 Codex 窗口分别制定，后续按固定代码计算。占卜仅作实验。日期沿用登记或后续日程，须核实官方改期。历史资料存在未解决的低等奖差异。

[冻结记录](../prospective/joint/frozen/2027-01-02.json) · [协议](../prospective/JOINT.md) · [历史报告](../REPORT.md)

[2026-12-17 训练数据复核](L6_SOURCE_2026-12-17.md)已完成，9 类奖项共 173 条记录与 GLO 和 Kapook 一致。

2027-01-01 核对 [GLO 日历](https://www.glo.or.th/calendar)及 [Kapook 期次页](https://lottery.kapook.com/check/020170)，下期开奖日为 2027-01-02。

## [Issue #1](https://github.com/cougartzl-commits/thai-lottery-research/issues/1) · 外部登记与独立复核

Claude Code 独立复核 **BLOCKED**，尚无经核实的复算回执。

外部铜钱日期模拟 v1 与原梅花组、五组主表和随机对照分开统计。

2027-01-02 · `916550` · 非盲，其他组已先公开（`published_before_submission`） · 待开奖。

登记时间 2026-12-30T17:41:24+07:00。[Issue 回执](https://github.com/cougartzl-commits/thai-lottery-research/issues/1#issuecomment-8218316897) · [首次冻结](https://github.com/cougartzl-commits/thai-lottery-research/blob/e6f361e64fbd92b76e594680c9b826e2eb130ea5/prospective/joint/external/divination/2027-01-02.json) `e6f361e64fbd92b76e594680c9b826e2eb130ea5`。

日程依据来自[此前核对](https://github.com/cougartzl-commits/thai-lottery-research/issues/1#issuecomment-8218651951) · [GLO](https://www.glo.or.th/calendar) · [独立来源](https://www.pptvhd36.com/news/%E0%B8%A5%E0%B8%AD%E0%B8%95%E0%B9%80%E0%B8%95%E0%B8%AD%E0%B8%A3%E0%B8%B5%E0%B9%88/289583)。

| 外部实验 | 命中 / 核验期数 | 同期均匀单注平均覆盖率 | 固定随机票命中 / 可配对期数 |
|---|---:|---:|---:|
| 盲测 | 0/0 | 暂无样本 | 0/0 |
| 非盲 | 0/0 | 暂无样本 | 0/0 |

[外部规则的历史复算与检验](ISSUE1_COINS_AUDIT.md)仅作探索，未计入上表。
