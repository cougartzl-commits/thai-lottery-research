"""Search for same-position repeats or avoidance across 1..24 draw lags."""
import json
import numpy as np
import pandas as pd

from explore_recency import load, OUT, SOURCE

PERMUTATIONS = 9999
SEED = 20261232
MAX_LAG = 24


def indicators(d):
    values = np.column_stack([d.six['first'][:, 0] // (10**i) % 10 for i in reversed(range(6))]
                             + [d.two // 10, d.two % 10])
    return values.astype(np.int8)


def counts(batch):
    return np.stack([(batch[:, k:] == batch[:, :-k]).sum(axis=1)
                     for k in range(1, MAX_LAG+1)], axis=1)


def study():
    x = indicators(load())
    n = len(x)
    rng = np.random.default_rng(SEED)
    results = [counts(x[None])]
    for start in range(0, PERMUTATIONS, 100):
        order = np.tile(np.arange(n), (min(100, PERMUTATIONS-start), 1))
        results.append(counts(x[rng.permuted(order, axis=1)]))
    raw = np.concatenate(results)
    # Null means preserve observed digit frequencies, sampling distinct rows.
    frequencies = np.array([np.bincount(col, minlength=10) for col in x.T])
    rate = (frequencies*(frequencies-1)).sum(1)/(n*(n-1))
    lags = np.arange(1, MAX_LAG+1)
    pairs = (n-lags)[:, None]
    # Scale only. Permutations account for overlapping pairs and simultaneous tests.
    stat = np.abs(raw-pairs*rate)/np.sqrt(pairs*rate*(1-rate))
    maxima = stat.max(axis=(1, 2))
    adjusted = (maxima[:,None,None] >= stat[0]).mean(axis=0)
    labels = ['first_'+str(i) for i in range(1,7)]+['two_tens', 'two_units']
    rows = []
    for i, lag in enumerate(lags):
        for j, col in enumerate(labels):
            rows.append([col, lag, n-lag, raw[0,i,j], rate[j], stat[0,i,j], adjusted[i,j]])
    table = pd.DataFrame(rows, columns=['position','lag','pairs','matches','null_rate','abs_stat','p_max'])
    OUT.mkdir(exist_ok=True)
    table.sort_values('abs_stat', ascending=False).to_csv(OUT/'cycles.csv', index=False)
    np.savez_compressed(OUT/'cycle_counts.npz', counts=raw.astype(np.uint16))
    summary = dict(seed=SEED, permutations=PERMUTATIONS, max_lag=MAX_LAG,
                   tests=len(rows), min_adjusted_p=adjusted.min(), numpy=np.__version__)
    # Historical sensitivity check only: the strongest modern position/lag.
    top = table.nlargest(1, 'abs_stat').iloc[0]
    earlier = pd.read_csv(SOURCE, dtype=str, keep_default_na=False)
    earlier = earlier[earlier.date < '2015-09-01']
    j = labels.index(top.position)
    k = int(top.lag)
    digits = (earlier['first'] + earlier['two']).str[j].astype(int).to_numpy()
    samples = np.tile(digits, (PERMUTATIONS+1, 1))
    samples[1:] = np.random.default_rng(SEED+1).permuted(samples[1:], axis=1)
    repeats = (samples[:, k:] == samples[:, :-k]).sum(axis=1)
    freq = np.bincount(digits)
    expected = (freq*(freq-1)).sum()/(len(digits)*(len(digits)-1))
    excess = repeats/(len(digits)-k) - expected
    summary['earlier_check'] = dict(start=earlier.date.iloc[0], end=earlier.date.iloc[-1],
                                    position=top.position, lag=k, pairs=len(digits)-k,
                                    matches=int(repeats[0]), null_rate=expected, seed=SEED+1,
                                    p_two_sided=float((abs(excess)>=abs(excess[0])).mean()))
    np.savetxt(OUT/'earlier_counts.csv', repeats, fmt='%d', header='matches', comments='')
    (OUT/'cycles.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(table.nlargest(5, 'abs_stat'))


if __name__ == '__main__':
    study()
