"""Read-only Issue #1 integration. No generation, ticket changes or score writes."""
from datetime import date, datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from zoneinfo import ZoneInfo

ROOT = Path('prospective/joint')
EXT = ROOT / 'external'
ICT = ZoneInfo('Asia/Bangkok')
REPO = 'https://github.com/cougartzl-commits/thai-lottery-research'
ISSUE = REPO + '/issues/1'
RULE_DIGEST = 'cc100fc3f3bc1c07e1f41e63b038fd450bbf747977643c87d08a94b60133a96f'
SIX = ('first', 'near_first', 'second', 'third', 'fourth', 'fifth')
ERRORS = (KeyError, ValueError, TypeError, IndexError, OSError, subprocess.SubprocessError)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_ticket(row, number):
    """Independent of NumPy prize code. Count distinct covered tickets by inclusion."""
    require(re.fullmatch('[0-9]{6}', number), 'six digits required')
    prizes = {k: set(row[k].split()) for k in (*SIX, 'three_first', 'three_last', 'two')}
    hits = [k for k in SIX if number in prizes[k]]
    for key, part in [('three_first', number[:3]), ('three_last', number[-3:]), ('two', number[-2:])]:
        if part in prizes[key]:
            hits.append(key)
    front = prizes['three_first']
    tail = prizes['three_last'] | {str(i)+suffix for i in range(10) for suffix in prizes['two']}
    exact = set.union(*(prizes[k] for k in SIX))
    extra = sum(t[:3] not in front and t[3:] not in tail for t in exact)
    return hits, (1000*len(front) + (1000-len(front))*len(tail) + extra)/1000000


def git(*args):
    return subprocess.check_output(['git', *args], stderr=subprocess.PIPE).decode().strip()


def receipt(link):
    return re.fullmatch(re.escape(ISSUE)+r'#issuecomment-[0-9]+', link)


def registration(day, evidence):
    path = EXT/'divination'/f'{day}.json'
    require(sha256((EXT/'coins_v1.py').read_bytes()).hexdigest() == RULE_DIGEST, 'rule changed')
    from prospective.joint.external import coins_v1
    data = path.read_bytes()
    rec = json.loads(data)
    coins_v1.validate(rec, day)
    require(isinstance(rec['notes'], str) and rec['notes'].strip(), 'missing notes')
    require(sha256(data).hexdigest() == evidence['sha256'], 'receipt mismatch')
    require(receipt(evidence['receipt']), 'issue receipt missing')
    stamp = datetime.fromisoformat(evidence['receipt_at'])
    require(stamp.tzinfo and stamp.astimezone(ICT).date() < day, 'late or undated receipt')
    require(git('rev-parse', '--is-shallow-repository') == 'false', 'history incomplete')
    log = git('log', '--full-history', '--no-merges', '--format=%H %cI', 'origin/main', '--', str(path))
    sha, ts = log.split()
    require(sha == evidence['commit'] and datetime.fromisoformat(ts).astimezone(ICT).date() < day,
            'commit date or SHA mismatch')
    require(git('hash-object', str(path)) == git('rev-parse', f'{sha}:{path}')
            == git('rev-parse', f'origin/main:{path}'), 'blob changed')
    if rec['status'] == 'blinded':
        require(evidence.get('verified_blind') is True, 'isolation not verified')
        for folder in ('frozen', 'any_v1/frozen'):
            other = git('log', '--format=%H', 'origin/main', '--', str(ROOT/folder/path.name))
            for commit in other.splitlines():
                require(commit != sha, 'simultaneous publication')
                git('merge-base', '--is-ancestor', sha, commit)
    return rec


def verified_score(day, rec, evidence, score, row, now):
    """Check external result against both the full prize list and original registration."""
    from prospective.joint.external import coins_v1
    from joint import validate
    validate(row, now)
    coins_v1.sources(row['source'], score['cross'])
    ts = datetime.fromisoformat(score['scored_at'])
    require(ts.tzinfo and datetime(day.year, day.month, day.day, 17, tzinfo=ICT) <= ts <= now,
            'invalid scoring time')
    require(score['draw_date'] == row['date'] == str(day) and score['official'] == row['source']
            and score['freeze_commit'] == evidence['commit'] and score['record_sha256'] == evidence['sha256']
            and all(score[k] == rec[k] for k in ('candidate', 'status', 'method_version')), 'score metadata')
    hits, p = verify_ticket(row, rec['candidate'])
    require(score['hit'] is bool(hits) and score['result'] == dict(
        date=str(day), uniform=p, hits={'external_coins_v1': hits}), 'external score mismatch')
    return bool(hits), p


def inspect_day(day, now):
    name = f'{day}.json'
    review = ROOT/'reviews'/name
    if not review.exists() or not (EXT/'divination'/name).exists():
        return None
    obj = json.loads(review.read_text())
    require(obj['date'] == str(day), 'review date')
    evidence = obj['coins']
    rec = registration(day, evidence)
    path = EXT/'divination_scores'/name
    result = None
    if path.exists():
        row = json.loads((ROOT/'draws'/name).read_text())
        hit, p = verified_score(day, rec, evidence, json.loads(path.read_text()), row, now)
        freeze = ROOT/'frozen'/name
        random_hit = None
        if freeze.exists():
            original = json.loads(freeze.read_text())
            require(original['date'] == str(day), 'control period')
            random_prizes, _ = verify_ticket(row, original['tickets']['random'])
            primary = json.loads((ROOT/'scores'/name).read_text())
            require(primary['date'] == str(day) and primary['hits']['random'] == random_prizes
                    and primary['uniform'] == p, 'control score mismatch')
            random_hit = bool(random_prizes)
        result = hit, p, random_hit
    return rec, evidence, result, obj


def render(target):
    now = datetime.now(ICT)
    day = date.fromisoformat(target)
    title = ['', f'## [Issue #1]({ISSUE}) · 外部登记与独立复核', '']
    claude = ROOT/'claude_reviews'/f'{day}.json'
    status = 'Claude Code 独立复核 **BLOCKED**，尚无经核实的复算回执。'
    if claude.exists():
        try:
            c = json.loads(claude.read_text())
            require(c['date'] == target and receipt(c['receipt']) and c['independent'] is True
                    and re.fullmatch('[0-9a-f]{40}', c['commit']) and c['command'] and c['report']
                    and c['exit_code'] == 0 and c['verified'] is True, 'review incomplete')
            status = f"Claude Code [独立复算回执]({c['receipt']}) · [证据]({REPO}/commit/{c['commit']})，结论见回执。"
        except ERRORS:
            status = 'Claude Code 回执未验证，须复查证据。'
    title += [status, '', '外部铜钱日期模拟 v1 与原梅花组、五组主表和随机对照分开统计。']
    groups = {'blinded': [], 'published_before_submission': []}
    failed = []
    names = {target} | {p.stem for p in (EXT/'divination').glob('*.json')}
    for key in sorted(names):
        try:
            entry = inspect_day(date.fromisoformat(key), now)
            if not entry:
                if key == target:
                    exists = (EXT/'divination'/f'{key}.json').exists()
                    title.append('当期外部登记未验证。' if exists else '当期外部登记缺失。')
                if (EXT/'divination_scores'/f'{key}.json').exists():
                    failed.append(key)
                continue
            rec, proof, result, review = entry
            if result is not None:
                groups[rec['status']].append(result)
            if key == target:
                if rec['status'] == 'blinded':
                    state = '盲测'
                elif proof.get('shared_executor') is True:
                    state = '非盲，共享执行器按占卜组封存算法代跑'
                else:
                    state = '非盲，其他组已先公开'
                outcome = '待开奖' if now.date() < day else '待核实完整开奖和评分'
                if result is not None:
                    outcome = '中任意奖' if result[0] else '未中'
                sha = proof['commit']
                title += ['', f"{key} · `{rec['candidate']}` · {state}（`{rec['status']}`） · {outcome}。",
                          '', f"登记时间 {rec['created_at']}。[Issue 回执]({proof['receipt']}) · "
                          f"[首次冻结]({REPO}/blob/{sha}/{EXT}/divination/{key}.json) `{sha}`。"]
                if 'schedule' in review:
                    a, b = review['schedule']
                    title += ['', f"日程依据来自[此前核对]({review['schedule_evidence']}) · [GLO]({a}) · [独立来源]({b})。"]
        except ERRORS:
            failed.append(key)
    title += ['', '| 外部实验 | 命中 / 核验期数 | 同期均匀单注平均覆盖率 | 固定随机票命中 / 可配对期数 |', '|---|---:|---:|---:|']
    for k, label in [('blinded', '盲测'), ('published_before_submission', '非盲')]:
        rows = groups[k]
        rate = f'{sum(p for _, p, _ in rows)/len(rows):.4%}' if rows else '暂无样本'
        controls = [r for _, _, r in rows if r is not None]
        title.append(f'| {label} | {sum(h for h, _, _ in rows)}/{len(rows)} | {rate} | {sum(controls)}/{len(controls)} |')
    if failed:
        title += ['', '未通过核验的期次已排除，须复查登记、历史和评分文件。' + '、'.join(failed)]
    title += ['', '[外部规则的历史复算与检验](ISSUE1_COINS_AUDIT.md)仅作探索，未计入上表。']
    return title
