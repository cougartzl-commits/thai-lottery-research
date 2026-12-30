"""Run preregistered historical screening. Never writes to prospective ledgers."""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.stats import binom

from lottery.data import to_arrays
from lottery.digit_chain import MODELS, walk
from lottery.external_review import verify_ticket
from lottery.prizes import hit_matrix, PRIZE_ORDER, baseline_prob

BASE = Path('results/round3/draws_clean.csv')
REFERENCE = Path('results/any_v1/historical.csv')
OUT = Path('results/digit_chain_v1')
DIGEST = '7962d516b86b0bb64da1169e64e9fc0110d7f2b0479df816d9757cc850db90da'
WARM = 60


def study():
    if sha256(BASE.read_bytes()).hexdigest() != DIGEST:
        raise ValueError('input snapshot changed')
    df = pd.read_csv(BASE, dtype=str, keep_default_na=False)
    rows = df[df.date >= '2015-09-01'].to_dict('records')
    ref = pd.read_csv(REFERENCE, dtype={'ticket':str}, keep_default_na=False)
    held = rows[WARM:]
    if len(held) != 209 or list(ref.date) != [r['date'] for r in held]:
        raise ValueError('reference dates mismatch')
    draws = to_arrays(pd.DataFrame(held))
    p, _ = baseline_prob(draws)
    np.testing.assert_array_equal(p, ref.uniform)
    events, weights = [], []
    for t, (cutoff, tickets, gains, before) in enumerate(walk(rows)):
        row = rows[t]
        weights.append(dict(date=row['date'], cutoff=cutoff, **before))
        if t < WARM:
            continue
        i = t-WARM
        for name, tk in tickets.items():
            hits, uniform = verify_ticket(row, tk)
            other = hit_matrix(draws, np.array([i]), np.array([int(tk)]))[0]
            if hits != list(np.array(PRIZE_ORDER)[other]) or uniform != p[i]:
                raise ValueError('score disagreement')
            events.append(dict(date=row['date'], cutoff=cutoff, model=name, ticket=tk,
                               hit_any=int(bool(hits)), prizes='|'.join(hits), uniform=uniform,
                               log_gain=float(gains[name]), any_v1_hit=int(ref.hit_any[i])))
    hist = pd.DataFrame(events)
    summary = dict(protocol='11535638776b5e2dc7b22fe1fa9f8159c6e4dc8c',
                   issue_comment=8220510723, sha256=DIGEST,
                   reference_sha256=sha256(REFERENCE.read_bytes()).hexdigest(),
                   numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__,
                   start=held[0]['date'], end=held[-1]['date'], n=len(held), warmup=WARM,
                   expected=float(p.sum()), uniform=float(p.mean()), any_v1_hits=int(ref.hit_any.sum()))
    for name in MODELS:
        g = hist[hist.model == name]
        hits = int(g.hit_any.sum())
        tail = float(binom.sf(hits-1, len(g), .014168))
        adjusted = min(1., len(MODELS)*tail)
        gain = float(g.log_gain.mean())
        summary[name] = dict(hits=hits, rate=hits/len(g), log_gain=gain,
                             p_upper=tail, bonferroni=adjusted,
                             matches_with_any=int((g.hit_any & g.any_v1_hit).sum()),
                             eligible=adjusted < .05 and gain > 0)
    summary['same_ticket_count'] = int((hist[hist.model=='C'].ticket.to_numpy() ==
                                        hist[hist.model=='S'].ticket.to_numpy()).sum())
    OUT.mkdir(exist_ok=True)
    hist.to_csv(OUT/'history.csv', index=False)
    pd.DataFrame(weights).to_csv(OUT/'weights.csv', index=False)
    (OUT/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(summary)


if __name__ == '__main__':
    study()
