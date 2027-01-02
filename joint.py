"""Paper-only joint prospective series. Run from the repository root."""
import argparse
import hashlib
import json
import re
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier

from lottery import independent, oracle
from lottery.any_prize import replay
from lottery.monitoring import trace
from lottery.data import PRIZE_COLS, to_arrays, fmt6
from lottery.models import Features, predict
from lottery.prizes import PRIZE_ORDER, baseline_prob, hit_matrix
from lottery.stability import ensemble_tickets
from predict_next import with_target_row, REG, LEDGER

ROOT = Path('prospective/joint')
BASE = Path('results/round3/draws_clean.csv')
LABELS = dict(markov='主模型 · 马尔可夫 R3', ensemble_data='AI 集成 1 · 等权 R3',
              forest='AI 集成 2 · 随机森林 + 频率 v1', independent='独立实验 · 贝叶斯 v1',
              oracle='占卜实验 · 梅花日期法 v1', random='均匀随机对照 R3')


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write('\n')


def validate(row, now):
    day = date.fromisoformat(row['date'])
    if day > now.date() or (day == now.date() and now.hour < 17):
        raise ValueError('开奖尚未结束')
    if not row['source'].startswith('https://'):
        raise ValueError('缺少来源')
    for key, (width, count) in PRIZE_COLS.items():
        nums = row[key].split()
        if len(nums) != (count or 2) or any(not re.fullmatch('[0-9]{%d}' % width, n) for n in nums):
            raise ValueError(key)
    first = int(row['first'])
    if set(row['near_first'].split()) != {fmt6((first+i) % 1000000) for i in (-1, 1)}:
        raise ValueError('邻号错误')


def forest(first):
    # Three past draws as features. Six outputs, each with its own class list.
    x = np.array([list(map(int, s)) for s in first])
    windows = np.array([x[i-3:i].ravel() for i in range(3, len(x)+1)])
    model = RandomForestClassifier(n_estimators=128, min_samples_leaf=8, random_state=42)
    model.fit(windows[:-1], x[3:])
    out = ''
    for j, prob in enumerate(model.predict_proba(windows[-1:])):
        score = (np.bincount(x[:, j], minlength=10)+1)/(len(x)+10)
        score[model.classes_[j]] += prob[0]
        out += str(score.argmax())
    return out


def generate(df, day):
    d = to_arrays(df)
    if day <= d.dates[-1].date():
        raise ValueError('训练数据越界')
    first = [fmt6(i) for i in d.six['first'][:, 0]]
    a = independent.ticket(first)
    b = oracle.ticket(day)
    f, idx = Features(with_target_row(d, day)), np.array([d.n])
    values = {}
    for name, spec in json.loads(REG.read_text())['models'].items():
        p = spec['params']
        v = ensemble_tickets(f, idx, p) if name == 'ensemble_data' else predict(spec['family'], f, idx, p)
        values[name] = fmt6(v[0])
    values.update(forest=forest(first), independent=a, oracle=b)
    for r in pd.read_csv(LEDGER, dtype=str).itertuples():
        if r.draw_date == day.isoformat() and values[r.model] != r.predicted:
            raise ValueError('与既有登记冲突')
    return values


def score(row, frozen):
    if row['date'] != frozen['date'] or datetime.fromisoformat(frozen['created']).date() >= date.fromisoformat(row['date']):
        raise ValueError('期次或冻结日期错误')
    d = to_arrays(pd.DataFrame([row]))
    hits = {}
    for key, number in frozen['tickets'].items():
        mask = hit_matrix(d, np.array([0]), np.array([int(number)]))[0]
        hits[key] = list(np.array(PRIZE_ORDER)[mask])
    return dict(date=row['date'], uniform=float(baseline_prob(d)[0][0]), hits=hits)


def track_targets(scores):
    """Only the original primary series, once at the first 96 eligible draws."""
    cohort = scores[:96]
    h = sum(bool(s['hits']['markov']) for s in cohort)
    n = len(cohort)
    lines = ['### 单注中任意奖的研究目标', '',
             f'原主模型有效进度 {n}/96，命中 {h} 期。仅检验首批 96 期，不合并五组。']
    if n < 96:
        lines.append('未到固定检验期，无法确认命中率超过 10% 或相对随机提升 10%。')
    else:
        lower = binomtest(h, n, alternative='greater').proportion_ci().low
        lines.append(f'单侧 95% 精确下限 {lower:.4%}。')
        for name, threshold in [('公平上界', .014168), ('公平上界的 1.10 倍', .014168*1.1),
                                ('绝对命中率 10%', .10)]:
            status = '超过' if lower > threshold else '未能确认超过'
            lines.append(f'- {status}{name}（{threshold:.5%}）')
    return lines


def report(f, scores, shadow):
    lines = [f"# 泰国彩票联合研究 · 预计 {f['date']}", '',
             f"冻结于 {f['created']}（曼谷） · 训练截至 {f['last']}，共 {f['n']} 期。",
             '', '| 组别 | 六位数 | 前瞻中任意奖 / 期数 | 95% 精确区间 |', '|---|---|---|---|']
    for k, name in LABELS.items():
        n = len(scores)
        h = sum(bool(s['hits'][k]) for s in scores)
        ci = binomtest(h, n).proportion_ci() if n else None
        interval = f'{ci.low:.2%}–{ci.high:.2%}' if ci else '暂无样本'
        lines.append(f"| {name} | `{f['tickets'][k]}` | {h}/{n} | {interval} |")
    lines += ['', *track_targets(scores), '',
              '[96 期检验能力与提前判断的误报风险](MONITORING_2027-01-01.md)', '']
    shadow_hits = sum(bool(s['hits']['any_v1']) for s in shadow)
    lines.append(f'候选模型 Any v1 单独观察，已评分 {len(shadow)} 期，命中 {shadow_hits} 期。'
                 '[目标、证据要求与历史试验](ANY_PRIZE.md)')
    if scores:
        latest = scores[-1]['date']
        recap = Path(f'reports/DRAW_{latest}.md')
        if recap.is_file():
            lines += ['', f'[最近一期逐组兑奖与复核 · {latest}]({recap.name})']
        lines += ['', '### 序贯监测（探索性）', '', '以公平开奖任意奖概率上界 1.4168% 对比预设 5% 备择，五组统一证据阈值为 100。']
        for key in list(LABELS)[:-1]:
            e, first = trace(scores, key)
            status = f'首次达到复核门槛的日期为 {first}' if first else '尚未达到复核门槛'
            lines.append(f"- {LABELS[key]} 的当前 e 值为 {e:.4g}，{status}。")
        lines.append(f"\n同期逐期枚举百万号码，平均任意奖覆盖率 {np.mean([s['uniform'] for s in scores]):.4%}。")
    lines += ['', '前五行为研究组，最后一行为额外对照。区间按单模型独立同分布二项假设计算，仅作描述。公平开奖下单号一等奖概率为百万分之一。',
              '', '第三轮历史探索（任意奖）：马尔可夫嵌套回测 7/281，95% 区间 1.01%–5.07%，Holm p=1.000。等权集成历史方案 0/281。401 期均匀基准约 1.4125%。这些方案与当前固定参数的前瞻成绩分开统计。新增三组无历史验证结论。',
              '', '独立实验和占卜规则由两个隔离的 Codex 窗口分别制定，后续按固定代码计算。占卜仅作实验。日期沿用登记或后续日程，须核实官方改期。历史资料存在未解决的低等奖差异。',
              '', f"[冻结记录](../prospective/joint/frozen/{f['date']}.json) · [协议](../prospective/JOINT.md) · [历史报告](../REPORT.md)"]
    from lottery.external_review import render
    lines += ['', '[2026-12-17 训练数据复核](L6_SOURCE_2026-12-17.md)已完成，9 类奖项共 173 条记录与 GLO 和 Kapook 一致。']
    if f['date'] == '2027-01-02':
        lines += ['', '2027-01-01 核对 [GLO 日历](https://www.glo.or.th/calendar)及 [Kapook 期次页](https://lottery.kapook.com/check/020170)，下期开奖日为 2027-01-02。']
    lines += render(f['date'])
    Path('reports/LATEST_PREDICTION.md').write_text('\n'.join(lines)+'\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--next', type=date.fromisoformat)
    ap.add_argument('--result', type=Path)
    args = ap.parse_args()
    now = datetime.now(ZoneInfo('Asia/Bangkok')).replace(microsecond=0)
    df = pd.read_csv(BASE, dtype=str, keep_default_na=False)
    if args.next and args.next <= now.date():
        raise ValueError('只允许提前冻结')
    if args.result:
        row = json.loads(args.result.read_text())
        validate(row, now)
        if row['date'] <= df.date.max():
            raise ValueError('历史期次')
        previous = [p.stem for p in (ROOT/'draws').glob('*.json')]
        if previous and row['date'] <= max(previous):
            raise ValueError('拒绝倒插或重复录入')
        save(ROOT/'draws'/f"{row['date']}.json", row)
    scores, shadow = [], []
    for p in sorted((ROOT/'draws').glob('*.json')):
        row = json.loads(p.read_text())
        validate(row, now)
        if row['date'] != p.stem or row['date'] <= df.date.max():
            raise ValueError('日期冲突')
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        for directory, series in [(ROOT, scores), (ROOT/'any_v1', shadow)]:
            lock = directory/'frozen'/p.name
            if lock.exists():
                result = score(row, json.loads(lock.read_text()))
                path = directory/'scores'/p.name
                if not path.exists():
                    save(path, result)
                if json.loads(path.read_text()) != result:
                    raise ValueError('评分变动')
                series.append(result)
    if args.next:
        if args.next <= now.date() or args.next.isoformat() <= df.date.max():
            raise ValueError('只允许提前冻结')
        path = ROOT/'frozen'/f'{args.next}.json'
        if not path.exists():
            obj = dict(date=str(args.next), created=now.isoformat(), last=df.date.max(), n=len(df),
                       versions=LABELS, sklearn=sklearn.__version__, numpy=np.__version__,
                       data_sha256=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest(),
                       tickets=generate(df, args.next))
            save(path, obj)
        original = json.loads(path.read_text())
        candidate = ROOT/'any_v1'/'frozen'/path.name
        if not candidate.exists() and original['last'] == df.date.max():
            save(candidate, dict(date=str(args.next), created=now.isoformat(), last=df.date.max(),
                                 data_sha256=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest(),
                                 tickets={'any_v1': list(replay(df))[-1]}))
        report(original, scores, shadow)
    elif scores:
        latest = max((ROOT/'frozen').glob('*.json'))
        report(json.loads(latest.read_text()), scores, shadow)
    print('latest draw', df.date.max(), 'scored', len(scores))


if __name__ == '__main__':
    main()
