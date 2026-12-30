# 泰国政府彩票 自动化统计研究系统

研究问题：**每期只买 1 张六位数彩票，能否让“中任意奖”的样本外命中率稳定达到 5%？**
（随机买一张的概率约为 1.41%）

- **最新结果（第三轮，用户提供的 401 期数据）：`REPORT.md`**；数据：`results/round3/`
- 第二轮（公开存档替代数据，稳定性研究）：`reports/REPORT_round2.md`、`results/round2/`
- 第一轮（公开存档替代数据，基础实验）：`reports/REPORT_round1.md`、`results/round1/`
- 前瞻登记：`prospective/`
- [近期冷热与周期性复核（2026-12-30）](reports/RECENCY_CYCLES.md)

## 运行

```bash
pip install -r requirements.txt
python run_round2.py --round 3 --csv data/user/lottery_401_draws_2026-12-17.csv --out results/round3 --next-date 2027-01-02   # 第三轮（约 40 分钟）
python predict_next.py --csv data/user/最新.csv --date 2027-01-01   # 冻结模型的前瞻预测
python run_all.py --csv data/你的数据.csv     # 用你自己的 401 期 CSV
python run_all.py                              # 用 data/raw/lottonumbers（公开存档的最近 401 期）
python run_all.py --quick --null-reps 2        # 只检查流程（约 5 分钟）
```
完整运行约 30–40 分钟（4 核 CPU），全部使用免费开源库，不调用任何付费 API。固定随机种子，结果可复现。

## CSV 格式

见 `data/csv_template.csv`。必需列：`date, first, two, three_last`；可选列：`near_first, second, third, fourth, fifth, three_first`。
一格内多个号码用空格、逗号或分号分隔。**号码一律按字符串读取**，`012345` 不会变成 `12345`。
如果 CSV 曾被 Excel 打开保存，一等奖/前三/后三/后二丢失的前导零会被自动补回并记录；六位数低等奖位数不足则剔除并记录（无法判断是丢零还是数据残缺）。

## 代码结构

| 文件 | 作用 |
|---|---|
| `lottery/data.py` | 读取、完整性检查、清洗（保留前导零）、数组化 |
| `lottery/prizes.py` | 向量化兑奖；对 100 万号码逐一判定得到每期精确基线概率；泊松二项分布 p 值 |
| `lottery/models.py` | 频率（长短窗口）、EWMA、跨奖项、马尔可夫、机器学习、玄学、混合、基线模型 |
| `lottery/metaphysics.py` | 梅花易数、干支五行、六爻纳甲日期取数 |
| `lottery/experiment.py` | 滚动回测、Optuna 调参、独立验证、Holm/BH 校正、防泄漏检验、合成数据、嵌套重调参 |
| `lottery/report.py` | 自动生成报告（结论由数据决定） |
| `lottery/integrity.py` | 第二轮：前导零、重复号码、缺失奖项、开奖日程审计 |
| `lottery/stability.py` | 第二轮：马尔可夫分析、参数持续性、动态参数、模型组合、跟随领先者 |
| `lottery/report2.py` | 第二轮报告 |
| `lottery/report3.py` | 第三轮报告（含三轮对比、与公开存档的交叉核对） |
| `run_all.py` | 第一轮流程（输出到 results/round1） |
| `run_round2.py` | 第二/三轮流程（`--round 3 --csv ...` 用于用户数据） |
| `predict_next.py` | 冻结模型的前瞻预测与台账打分 |

## 防过拟合措施

1. 时间切分：预热 60 期 → 调参 221 期 → 独立验证 120 期（参数冻结，只评估一次）
2. 每一期预测都只用此前数据；自动化测试会篡改未来开奖结果来确认预测不变
3. 11 个模型族做 Holm 与 BH 多重比较校正
4. 零假设校准：在 20 套纯随机数据上重跑整个流程，量化“调参挑出来的假象”有多大
5. 阳性对照：植入已知偏差，确认系统有能力发现真实规律
6. 每期只出 1 张票
