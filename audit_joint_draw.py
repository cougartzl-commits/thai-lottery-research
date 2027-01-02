"""Read-only, independent set-based verification of a scored L6 draw."""
import json
from pathlib import Path
from datetime import date
from hashlib import sha256
import argparse

from audit_l6_sources import api, normalize, FIELDS

ROOT = Path('prospective/joint')


def cover(prizes):
    """Build the union directly as six-digit strings; preserve adjacent and overlapping wins."""
    covered = {}
    for key in FIELDS:
        numbers = prizes[key]
        if key == 'three_first':
            values = (n+f'{i:03}' for n in numbers for i in range(1000))
        elif key == 'three_last':
            values = (f'{i:03}'+n for n in numbers for i in range(1000))
        elif key == 'two':
            values = (f'{i:04}'+n for n in numbers for i in range(10000))
        else:
            values = numbers
        for ticket in values:
            covered.setdefault(ticket, []).append(key)
    return covered


def read(path):
    return json.loads(path.read_bytes())


def audit(day):
    path = f'{day}.json'
    folder = Path('results/sources') / str(day)
    response = read(folder/'glo.json')
    report = read(folder/'comparison.json')
    row = read(ROOT/'draws'/path)
    if (row['date'] != str(day) or report['date'] != str(day)
            or row['source'] != response['response']['pdf_url']
            or report['sha256']['api'] != sha256((folder/'glo.json').read_bytes()).hexdigest()
            or report['differences'] != {'pdf': [], 'kapook': []}):
        raise ValueError('date, source or comparison mismatch')
    awards = api(response, day)
    if normalize({k:row[k].split() for k in FIELDS}) != awards:
        raise ValueError('official L6 data mismatch')
    covered = cover(awards)
    hits = {}
    for directory in (ROOT, ROOT/'any_v1', ROOT/'external'):
        if directory == ROOT/'external':
            freeze = read(directory/'divination'/path)
            external = read(directory/'divination_scores'/path)
            scores = external['result']
            tickets = {'external_coins_v1':freeze['candidate']}
            if (external['candidate'] != freeze['candidate'] or external['status'] != freeze['status']
                    or external['hit'] != (freeze['candidate'] in covered) or freeze['draw_date'] != str(day)):
                raise ValueError('external receipt mismatch')
        else:
            registration = read(directory/'frozen'/path)
            if registration['date'] != str(day) or registration['last'] >= str(day):
                raise ValueError('freeze cutoff')
            tickets = registration['tickets']
            scores = read(directory/'scores'/path)
        if (scores['uniform'] != len(covered)/1000000 or scores['date'] != str(day)
                or set(tickets) != set(scores['hits'])):
            raise ValueError('baseline, date or model mismatch')
        for model, number in tickets.items():
            prizes = sorted(covered.get(number, []))
            if sorted(scores['hits'][model]) != prizes or model in hits:
                raise ValueError('ticket mismatch '+model)
            hits[model] = dict(ticket=number, prizes=prizes)
    return dict(date=str(day), distinct_winning_numbers=len(covered),
                overlapping_numbers=sum(len(v)>1 for v in covered.values()),
                uniform=len(covered)/1000000, groups=hits)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('day', type=date.fromisoformat)
    print(json.dumps(audit(parser.parse_args().day), indent=2))
