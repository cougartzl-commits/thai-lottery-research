"""Read-only reconciliation for the modern L6 sheet. No ledger writes."""
import argparse
import csv
import hashlib
import json
import re
import subprocess
from datetime import date
from pathlib import Path

FIELDS = ('first', 'three_first', 'three_last', 'two', 'near_first', 'second', 'third', 'fourth', 'fifth')
COUNTS = (1, 2, 2, 1, 2, 5, 10, 50, 100)
WIDTHS = (6, 3, 3, 2, 6, 6, 6, 6, 6)
OFFICIAL = ('first', 'last3f', 'last3b', 'last2', 'near1', 'second', 'third', 'fourth', 'fifth')
USER = ('first_prize', 'front_three_digits', 'last_three_digits', 'last_two_digits',
        'near_first_prize', 'second_prize', 'third_prize', 'fourth_prize', 'fifth_prize')
MONTHS = 'มกราคม กุมภาพันธ์ มีนาคม เมษายน พฤษภาคม มิถุนายน กรกฎาคม สิงหาคม กันยายน ตุลาคม พฤศจิกายน ธันวาคม'.split()
RAW = Path('data/user/lottery_401_draws_2026-12-17.csv')
CLEAN = Path('results/round3/draws_clean.csv')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def normalize(groups):
    if set(groups) != set(FIELDS):
        raise ValueError('L6 prize labels differ')
    out = {}
    for k, n, width in zip(FIELDS, COUNTS, WIDTHS):
        vals = groups[k]
        if len(vals) != n or any(not re.fullmatch('[0-9]{%d}' % width, v) for v in vals):
            raise ValueError('count or width mismatch: ' + k)
        out[k] = sorted(vals)  # Keep duplicates. Presentation order may differ.
    first = int(out['first'][0])
    if out['near_first'] != sorted(f'{(first+i)%1000000:06d}' for i in (-1, 1)):
        raise ValueError('inconsistent neighbours')
    return out


def sequence(tokens):
    if len(tokens) != sum(COUNTS):
        raise ValueError('expected exactly 173 L6 entries')
    pos, groups = 0, {}
    for key, n in zip(FIELDS, COUNTS):
        groups[key] = tokens[pos:pos+n]
        pos += n
    return normalize(groups)


def validate_date(text, day):
    marker = rf'(?<![0-9])0?{day.day}\s+{MONTHS[day.month-1]}\s+{day.year+543}(?![0-9])'
    if not re.search(marker, text):
        raise ValueError('Thai date missing')


def api(data, day):
    response = data['response']
    if data['status'] is not True or response['date'] != day.isoformat():
        raise ValueError('API date or status mismatch')
    prizes = response['data']  # The separate N3 section is not an L6 prize.
    if set(prizes) != set(OFFICIAL):
        raise ValueError('unexpected L6 prize structure')
    return normalize({k: [v['value'] for v in prizes[label]['number']]
                      for k, label in zip(FIELDS, OFFICIAL)})


def pdf(text, day):
    validate_date(text, day)
    lines = [s.split() for s in text.splitlines() if re.fullmatch(r'[0-9 \t]+', s) and s.strip()]
    # Require the current PDF layout. Do not fall back to taking all digits on the page.
    if [len(line) for line in lines[:18]] != [6, 7] + [10]*16:
        raise ValueError('unknown L6 PDF layout')
    return sequence([v for line in lines[:18] for v in line])


def kapook(text, day):
    header = re.search(r'<h3[^>]*>([^<>]*?\d{4})\s*</h3>', text)
    if not header:
        raise ValueError('draw header missing')
    validate_date(header[1], day)
    return sequence(re.findall(r'<strong>([0-9]{2,6})</strong>', text))


def historical(day):
    with RAW.open(encoding='utf-8-sig') as stream:
        records = [row for row in csv.DictReader(stream) if row['draw_date'] == day.isoformat()]
    with CLEAN.open(encoding='utf-8-sig') as stream:
        clean, = [row for row in csv.DictReader(stream) if row['date'] == day.isoformat()]
    if len(records) != sum(COUNTS):
        raise ValueError('unexpected historical draw length')
    return {'raw': normalize({k: [row['number'] for row in records if row['prize'] == label]
                              for k, label in zip(FIELDS, USER)}),
            'clean': normalize({k: clean[k].split() for k in FIELDS})}


def compare(sources):
    return {name: [k for k in FIELDS if values[k] != sources['api'][k]]
            for name, values in sources.items() if name != 'api'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('day', type=date.fromisoformat)
    for name in ('api', 'pdf', 'kapook'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--historical', action='store_true')
    args = parser.parse_args()
    day = args.day
    paths = {name: vars(args)[name] for name in ('api', 'pdf', 'kapook')}
    data = json.loads(args.api.read_bytes())
    text = subprocess.check_output(['pdftotext', '-layout', str(args.pdf.resolve()), '-']).decode()
    sources = {'api': api(data, day), 'pdf': pdf(text, day), 'kapook': kapook(args.kapook.read_text(), day)}
    if args.historical:
        paths.update(raw=RAW, clean=CLEAN)
        sources.update(historical(day))
    differences = compare(sources)
    print(json.dumps(dict(date=str(day), pdf_url=data['response']['pdf_url'],
                          counts=dict(zip(FIELDS, COUNTS)), differences=differences,
                          sha256={n: digest(p.read_bytes()) for n,p in paths.items()},
                          normalized={n: digest(json.dumps(v, sort_keys=True).encode()) for n,v in sources.items()}),
                     indent=2))
    if any(differences.values()):
        raise SystemExit('source disagreement, do not score')


if __name__ == '__main__':
    main()
