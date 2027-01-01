"""Audit the registered 96-draw stopping rules. No live data or ticket generation."""
from hashlib import sha256
from pathlib import Path
import csv
import json

import numpy as np
import scipy
from scipy.stats import binom
from lottery.monitoring import evidence

N = 96
P0 = 0.014168
OUT = Path('results/monitoring_2027-01-01')


def boundaries(n=N):
    # Each entry is the first hit count that would trigger a review at that time.
    # n+1 denotes no possible trigger on that draw.
    fixed, interim, repeated, anytime = [], [], [], []
    for i in range(1, n+1):
        critical = int(binom.isf(.05, i, P0)) + 1
        fixed.append(critical if i == n else i+1)
        interim.append(critical if i in (48, n) else i+1)
        repeated.append(critical)
        anytime.append(next((k for k in range(i+1) if evidence(k, i) >= 100), i+1))
    return dict(fixed=fixed, interim_or_final=interim, repeated=repeated, e100=anytime)


def first_passage(p, limits):
    # Alive paths have never crossed a prior threshold.
    alive = np.array([1.])
    crossings = []
    for limit in limits:
        alive = np.convolve(alive, [1-p, p])
        crossings.append(float(alive[limit:].sum()))
        alive[limit:] = 0
    if not np.isclose(sum(crossings)+alive.sum(), 1, rtol=0, atol=1e-12):
        raise ValueError('lost probability mass')
    return crossings


def first_80():
    # Exact one-sided binomial power is not monotone because critical counts jump.
    n = np.arange(1, 100001)
    k = binom.isf(.05, n, P0).astype(int)+1
    power = binom.sf(k-1, n, 1.1*P0)
    i = int(np.flatnonzero(power >= .8)[0])
    return dict(draws=int(n[i]), hits=int(k[i]), power=float(power[i]),
                prior_max=float(power[:i].max()), size=float(binom.sf(k[i]-1,n[i],P0)))


def main():
    reg = Path('prospective/registered_models.json')
    trial = json.loads(reg.read_text())['evaluation']
    rules = boundaries()
    if (trial['n_future_draws'], trial['final']['n_future_draws'],
        trial['hits_needed_for_p_lt_0_05'],trial['final']['hits_needed_for_p_lt_0_05']) != (
            48, N, rules['repeated'][47], rules['fixed'][-1]):
        raise ValueError('registration changed')
    out = dict(registration_sha256=sha256(reg.read_bytes()).hexdigest(),
               numpy=np.__version__, scipy=scipy.__version__, p0=P0, n=N,
               first_80=first_80(), scenarios=[])
    OUT.mkdir(exist_ok=True)
    with (OUT/'first_crossings.csv').open('w') as stream:
        w = csv.writer(stream,lineterminator='\n')
        w.writerow(['p','rule','draw','threshold','probability_of_first_crossing'])
        for p in (P0, 1.1*P0, .03, .05, .10):
            scenario = dict(p=p)
            for name, limits in rules.items():
                mass = first_passage(p, limits)
                w.writerows((p,name,i,k,v) for i,(k,v) in enumerate(zip(limits,mass),1))
                scenario[name] = sum(mass)
            scenario['e100_final_only'] = float(binom.sf(rules['e100'][-1]-1,N,p))
            scenario['relative_threshold_5hits'] = float(binom.sf(4,N,p))
            scenario['absolute_threshold_16hits'] = float(binom.sf(15,N,p))
            out['scenarios'].append(scenario)
    (OUT/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
