"""Chronological hot/cold single-ticket study under modern rules, plus permutation controls."""
from pathlib import Path
from hashlib import sha256
import json

import numpy as np
import pandas as pd

from lottery.data import to_arrays
from lottery.prizes import PRIZE_ORDER, hit_matrix

SOURCE = Path('results/round3/draws_clean.csv')
OUT = Path('results/recency_v1')
WINDOWS = (6, 12, 24, 48)
NAMES = [f'{method}_{w}' for w in WINDOWS for method in ('hot', 'cold')]
HISTORY = 60
SEED = 20261230
REPS = 9999


def load():
    df = pd.read_csv(SOURCE, dtype=str, keep_default_na=False)
    df = df[df.date >= '2015-09-01'].reset_index(drop=True)
    if len(df) != 269 or not df.date.is_monotonic_increasing or df.date.duplicated().any():
        raise ValueError('unexpected archival snapshot')
    return to_arrays(df)


def features(d):
    # Independent votes per position: front three, hundreds of last three, last two.
    eye = np.eye(10, dtype=np.int16)
    front, back = d.three_first, d.three_last[:, :2]
    if min(front.min(), back.min()) < 0 or (d.three_last[:, 2:] >= 0).any():
        raise ValueError('modern prize count mismatch')
    cols = [eye[front // k % 10].sum(1) for k in (100, 10, 1)]
    cols += [eye[back // 100].sum(1), eye[d.two // 10], eye[d.two % 10]]
    return np.stack(cols, axis=1).astype(np.int16)


def predict(x, orders):
    """Only the 60 past draws contribute. Equal contrasts resolve to smaller digits."""
    cs = np.zeros((len(orders), orders.shape[1]+1, 6, 10), np.int16)
    np.cumsum(x[orders], axis=1, out=cs[:, 1:], dtype=np.int16)
    total = cs[:, HISTORY:-1] - cs[:, :-HISTORY-1]
    values = []
    for w in WINDOWS:
        recent = cs[:, HISTORY:-1] - cs[:, HISTORY-w:-1-w]
        # Same ordering as recent/w minus previous/(60-w).
        delta = HISTORY * recent - w * total
        for digits in (delta.argmax(-1), delta.argmin(-1)):
            values.append(digits @ np.array([100000, 10000, 1000, 100, 10, 1]))
    return np.stack(values, axis=-1)


def lookup(d):
    """Precompute which numbers win, preserving overlaps within a draw."""
    covered = np.zeros((d.n, 1000000), dtype=bool)
    for i, row in enumerate(covered):
        for field in d.six.values():
            row[field[i][field[i] >= 0]] = True
        row.reshape(1000, 1000)[d.three_first[i], :] = True
        row.reshape(1000, 1000)[:, d.three_last[i, :2]] = True
        row[d.two[i]::100] = True
    return covered


def experiment():
    OUT.mkdir(exist_ok=True)
    d = load()
    x, table = features(d), lookup(d)
    order = np.arange(d.n)[None, :]
    ix = order[0, HISTORY:]
    tk = predict(x, order)[0]
    actual = table[ix[:, None], tk]
    records = []
    for j, name in enumerate(NAMES):
        mask = hit_matrix(d, ix, tk[:, j])
        np.testing.assert_array_equal(actual[:, j], mask.any(1))
        for i, t in enumerate(ix):
            records.append([d.dates[t].date(), d.dates[t-1].date(), name, f'{tk[i,j]:06d}',
                            int(actual[i,j]), '|'.join(np.array(PRIZE_ORDER)[mask[i]])])
    pd.DataFrame(records, columns=['date','cutoff','model','ticket','hit_any','prizes']).to_csv(
        OUT/'history.csv', index=False)
    observed = actual.sum(0)
    report = dict(source_sha256=sha256(SOURCE.read_bytes()).hexdigest(), seed=SEED, reps=REPS,
                  numpy=np.__version__, names=NAMES, hits=observed.tolist(),
                  first113=actual[:-96].sum(0).tolist(), last96=actual[-96:].sum(0).tolist(),
                  uniform=float(table[HISTORY:].mean()))
    for i, mode in enumerate(['global', 'year']):
        rng = np.random.default_rng(SEED + i)
        null = []
        groups = [np.arange(d.n)] if not i else [np.flatnonzero(d.dates.year == yr)
                                                for yr in np.unique(d.dates.year)]
        for start in range(0, REPS, 64):
            batch = np.tile(order, (min(64, REPS-start), 1))
            for group in groups:
                batch[:, group] = rng.permuted(batch[:, group], axis=1)
            tickets = predict(x, batch)
            null.append(table[batch[:, HISTORY:, None], tickets].sum(1))
        totals = np.vstack(null)
        pd.DataFrame(totals, columns=NAMES).to_csv(OUT/f'{mode}.csv', index=False)
        peaks = totals.max(1)
        report[mode] = dict(null_mean_best=float(peaks.mean()),
                            best_at_least_observed=int((peaks >= observed.max()).sum()),
                            p_max=float((1+(peaks >= observed.max()).sum())/(REPS+1)),
                            p_adjusted=((1+(peaks[:,None] >= observed).sum(0))/(REPS+1)).tolist())
        print(mode, report[mode], flush=True)
    (OUT/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report)


if __name__ == '__main__':
    experiment()
