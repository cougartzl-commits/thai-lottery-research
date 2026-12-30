"""One fixed historical experiment. Never read live observations here."""
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, binomtest

from lottery.any_prize import replay
from lottery.data import to_arrays
from lottery.prizes import PRIZE_ORDER, baseline_prob, hit_matrix

BASE = Path('results/round3/draws_clean.csv')
OUT = Path('results/any_v1')


def study():
    df = pd.read_csv(BASE, dtype=str, keep_default_na=False)
    modern = df[df.date >= '2015-09-01'].reset_index(drop=True)
    predictions = list(replay(modern))
    held = modern.iloc[60:].reset_index(drop=True)
    tickets = predictions[60:-1]
    draws = to_arrays(held)
    baseline, _ = baseline_prob(draws)
    hits = hit_matrix(draws, np.arange(len(held)), np.array(tickets, dtype=int))
    OUT.mkdir(exist_ok=True)
    with (OUT/'historical.csv').open('w') as out:
        w = csv.writer(out, lineterminator='\n')
        w.writerow(['date', 'trained_through', 'ticket', 'hit_any', 'prizes', 'uniform'])
        for i, (ticket, mask, p) in enumerate(zip(tickets, hits, baseline)):
            w.writerow([held.date[i], modern.date[i+59], ticket, int(mask.any()),
                        '|'.join(np.array(PRIZE_ORDER)[mask]), f'{p:.6f}'])
    print('test', held.date.iloc[0], held.date.iloc[-1])
    for subset in (slice(None), slice(-96, None)):
        n = len(hits[subset])
        h = int(hits[subset].any(axis=1).sum())
        print(h, n, h/n, binomtest(h,n).proportion_ci(), baseline[subset].mean())
    print('first 96, one-sided 5% thresholds:')
    for p in (.014168, .014168*1.1, .1):
        print(p, int(binom.isf(.05, 96, p))+1)


if __name__ == '__main__':
    study()
