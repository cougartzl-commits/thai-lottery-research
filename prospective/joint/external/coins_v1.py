"""Independent ChatGPT simulation. Date only. No bets, ranking or statistical claim.

Use the next confirmed GLO L6 date only. Check GitHub main and Issue #1 first.
Run before looking at other groups. If any group is already public, use the
default status. Only use --blind when the isolation and chronology are documented.
From repository root:
  python prospective/joint/external/coins_v1.py register YYYY-MM-DD --glo URL --cross URL
  python prospective/joint/external/coins_v1.py check YYYY-MM-DD
  python prospective/joint/external/coins_v1.py score YYYY-MM-DD --commit SHA --cross URL
Commit the new JSON immediately. Verify GitHub commit time, unchanged history
and Issue #1 receipt separately. Local computation cannot prove a blind freeze.
After 17:00 ICT use score only after verifying GLO and independent results,
the original commit and absence of intervening changes. Never replace records.
This auxiliary series is excluded from the original five confirmatory tests.
"""
import argparse
import hashlib
import json
import re
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

ICT = ZoneInfo("Asia/Bangkok")
ROOT = Path("prospective/joint")
EXT = ROOT / "external"
STATES = ("published_before_submission", "blinded")
# Index equals sum of yang * 2**i from bottom upward.
TRI = "坤震坎兑艮离巽乾"
NAMES = (
    "坤 复 师 临 谦 明夷 升 泰",
    "豫 震 解 归妹 小过 丰 恒 大壮",
    "比 屯 坎 节 蹇 既济 井 需",
    "萃 随 困 兑 咸 革 大过 夬",
    "剥 颐 蒙 损 艮 贲 蛊 大畜",
    "晋 噬嗑 未济 睽 旅 离 鼎 大有",
    "观 益 涣 中孚 渐 家人 巽 小畜",
    "否 无妄 讼 履 遁 同人 姤 乾",
)


def figure(lines):
    low, high = [sum((v % 2) << i for i, v in enumerate(part))
                 for part in (lines[:3], lines[3:])]
    return dict(upper=TRI[high], lower=TRI[low], name=NAMES[high].split()[low])


def cast(day):
    """Use six low three-bit groups for triples and a separate decimal stream."""
    seed = "thai-l6/chatgpt/coins-v1/" + day.isoformat()
    raw = hashlib.sha256(seed.encode("ascii")).digest()
    coins = [[2 + ((b >> i) & 1) for i in range(3)] for b in raw[:6]]
    lines = list(map(sum, coins))
    offsets = []
    counter = 0
    while len(offsets) < 6:
        block = hashlib.sha256(f"{seed}/digits/{counter}".encode("ascii")).digest()
        offsets.extend(b % 10 for b in block if b < 250)
        counter += 1
    offsets = offsets[:6]
    moved = [15 - v if v in (6, 9) else v for v in lines]
    return dict(method="ChatGPT simulated three coins / date-only", method_version="1.0.0",
                input=dict(seed=seed, calendar="Gregorian", timezone="Asia/Bangkok"),
                rule="SHA256(ASCII seed), first 6 bytes bottom up. Bits 0,1,2 give 2+bit. Sum each triple. Odd yang, even yin. Change 6 to 9 and 9 to 6. From SHA256(ASCII seed + '/digits/' + decimal counter starting 0), keep bytes <250 in order and take mod 10 for 6 offsets. Each digit = (original line sum + offset) mod 10, bottom line first.",
                coins=coins, lines=lines, original=figure(lines),
                moving=[i for i, v in enumerate(lines, 1) if v in (6, 9)],
                changed=figure(moved), offsets=offsets,
                candidate="".join(str((v + n) % 10) for v, n in zip(lines, offsets)))


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sources(glo, cross):
    for url, official in [(glo, True), (cross, False)]:
        p = urlsplit(url)
        require(p.scheme == "https" and p.hostname and not p.username, "HTTPS source required")
        require((p.hostname == "glo.or.th" or p.hostname.endswith(".glo.or.th")) == official,
                "Provide one GLO and one independent source")


def validate(rec, day):
    require(rec["draw_date"] == day.isoformat() and rec["status"] in STATES, "date/status")
    ts = datetime.fromisoformat(rec["created_at"])
    require(rec["created_at"].endswith("+07:00") and ts.date() < day, "late registration")
    sources(rec["glo"], rec["cross"])
    for k, v in cast(day).items():
        require(rec[k] == v, "mismatch: " + k)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, ensure_ascii=False, indent=2) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as f:
        f.write(data)
    print(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["register", "check", "score"])
    cli.add_argument("date", type=date.fromisoformat)
    cli.add_argument("--glo")
    cli.add_argument("--cross")
    cli.add_argument("--commit")
    cli.add_argument("--blind", action="store_true")
    args = cli.parse_args()
    day = args.date
    now = datetime.now(ICT)
    key = day.isoformat()
    path = EXT / "divination" / (key + ".json")
    if args.action == "register":
        require(now.date() < day, "No same-day or retrospective registration")
        require(not (ROOT / "draws" / path.name).exists(), "draw already available")
        prior = any((d / path.name).exists() for d in (ROOT / "frozen", ROOT / "any_v1/frozen"))
        require(not (prior and args.blind), "prior publication, cannot mark blind")
        record = dict(draw_date=key, created_at=now.isoformat(timespec="seconds"),
                      status=STATES[int(args.blind)], glo=args.glo, cross=args.cross,
                      notes="External simulation only. Independent of other ticket values. Score separately from the five groups. No claim of predictive power.",
                      **cast(day))
        validate(record, day)
        save(path, record)
        return
    data = path.read_bytes()
    rec = json.loads(data)
    validate(rec, day)
    if args.action == "check":
        print("Reproduced", key, rec["status"], hashlib.sha256(data).hexdigest())
        return
    require(day < now.date() or (day == now.date() and now.hour >= 17), "results gate")
    require(re.fullmatch("[0-9a-f]{40}", args.commit or ""), "original GitHub commit required")
    row = json.loads((ROOT / "draws" / path.name).read_text(encoding="utf-8"))
    require(row["date"] == key, "wrong draw")
    sources(row["source"], args.cross)
    import sys
    sys.path.insert(0, str(Path.cwd()))
    import joint
    joint.validate(row, now)
    result = joint.score(row, dict(date=key, created=rec["created_at"],
                                  tickets={"external_coins_v1": rec["candidate"]}))
    save(EXT / "divination_scores" / path.name,
         dict(draw_date=key, scored_at=now.isoformat(timespec="seconds"),
              method_version=rec["method_version"], status=rec["status"],
              freeze_commit=args.commit, record_sha256=hashlib.sha256(data).hexdigest(),
              official=row["source"], cross=args.cross, candidate=rec["candidate"],
              hit=bool(result["hits"]["external_coins_v1"]), result=result))


if __name__ == "__main__":
    main()
