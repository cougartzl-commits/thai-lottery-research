"""Issue #1. Descriptive replay of a previously published date-only rule, no live writes."""
import csv
from datetime import date
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from lottery.data import to_arrays
from lottery.external_review import verify_ticket, RULE_DIGEST, EXT
from lottery.prizes import baseline_prob, hit_matrix, PRIZE_ORDER, poisson_binomial_sf

RAW = Path('data/user/lottery_401_draws_2026-12-17.csv')
CLEAN = Path('results/round3/draws_clean.csv')
OUT = Path('results/issue1_coins_v1')
REPS = 9999
SEED = 202612301
KEYS = dict(first_prize='first', near_first_prize='near_first', second_prize='second',
            third_prize='third', fourth_prize='fourth', fifth_prize='fifth',
            front_three_digits='three_first', last_three_digits='three_last', last_two_digits='two')


def raw_draws():
    draws = {}
    with RAW.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            row = draws.setdefault(r['draw_date'], {key: [] for key in KEYS.values()})
            row[KEYS[r['prize']]].append(r['number'])
    return {day: {k: ' '.join(v) for k, v in row.items()} for day, row in draws.items()}


def run():
    if sha256((EXT/'coins_v1.py').read_bytes()).hexdigest() != RULE_DIGEST:
        raise ValueError('rule differs from Issue #1')
    from prospective.joint.external.coins_v1 import cast
    raw = raw_draws()
    df = pd.read_csv(CLEAN, dtype=str, keep_default_na=False)
    if sorted(raw) != list(df.date) or len(raw) != 401:
        raise ValueError('archival dates changed')
    d = to_arrays(df)
    uniform, _ = baseline_prob(d)
    tickets = [cast(date.fromisoformat(day))['candidate'] for day in df.date]
    masks = hit_matrix(d, np.arange(d.n), np.array(tickets, dtype=int))
    rows = []
    for i, day in enumerate(df.date):
        hits, p = verify_ticket(raw[day], tickets[i])
        if p != uniform[i] or hits != list(np.array(PRIZE_ORDER)[masks[i]]):
            raise ValueError(f'raw/clean score mismatch on {day}')
        rows.append([day, tickets[i], int(bool(hits)), '|'.join(hits), f'{p:.6f}'])
    OUT.mkdir(exist_ok=True)
    with (OUT/'historical.csv').open('w') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['date','ticket','hit_any','prizes','uniform'])
        w.writerows(rows)

    # Condition on year and prize regime. Preserve whole draws and the ticket multiset.
    rng = np.random.default_rng(SEED)
    totals = np.zeros(REPS, dtype=int)
    strata = [(day[:4], day >= '2015-09-01') for day in df.date]
    for key in sorted(set(strata)):
        ix = [i for i, v in enumerate(strata) if v == key]
        matches = np.array([[bool(verify_ticket(raw[df.date[i]], tickets[j])[0])
                             for j in ix] for i in ix])
        order = rng.permuted(np.tile(np.arange(len(ix)), (REPS, 1)), axis=1)
        totals += matches[np.arange(len(ix)), order].sum(1)
    np.savetxt(OUT/'permutations.csv', totals, fmt='%d', header='hits', comments='')
    summary = dict(seed=SEED, repetitions=REPS, numpy=np.__version__, rule_sha256=RULE_DIGEST,
                   sources={str(p): sha256(p.read_bytes()).hexdigest() for p in (RAW,CLEAN)},
                   checked_dates=d.n, score_differences=0)
    for name, sl in [('overall',slice(None)),('old',slice(0,132)),('modern',slice(132,None))]:
        n = int(masks[sl].any(1).sum())
        p = uniform[sl]
        summary[name] = dict(draws=len(p), hits=n, expected=float(p.sum()),
                             uniform=float(p.mean()), random_tail=poisson_binomial_sf(n,p))
    summary['permutation_p'] = float((1+(totals >= summary['overall']['hits']).sum())/(1+REPS))
    (OUT/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(summary)


if __name__ == '__main__':
    run()
