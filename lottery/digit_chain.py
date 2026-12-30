"""Fixed adjacent-digit experiment. See prospective/protocols/digit_chain_v1.md."""
from math import fsum

import numpy as np

from lottery.any_prize import select

CATEGORIES = (('three_first', 3, 2), ('three_last', 3, 2), ('two', 2, 1))
MODELS = ('C', 'S')


class Chain:
    def __init__(self, width):
        self.width = width
        self.size = 10**width
        self.digits = np.arange(self.size)[:, None] // (10**np.arange(width-1, -1, -1)) % 10
        self.count = np.zeros((width, 10), dtype=int)
        self.pairs = np.zeros((width-1, 10, 10), dtype=int)
        self.weights = np.full(3, 1/3)

    def experts(self):
        marginal = (self.count + 10)/(self.count.sum(axis=1, keepdims=True) + 100)
        independent = marginal[np.arange(self.width), self.digits].prod(axis=1)
        chain = marginal[0, self.digits[:, 0]]
        for j, pairs in enumerate(self.pairs):
            conditional = (pairs + 50*marginal[j+1])/(pairs.sum(axis=1, keepdims=True)+50)
            chain *= conditional[self.digits[:, j], self.digits[:, j+1]]
        return np.stack([np.full(self.size, 1/self.size), independent, chain])

    def observe(self, values, prior):
        # Use the pre-draw experts for every observation, including both three-digit prizes.
        posterior = self.weights * np.exp(np.log(prior[:, values]).mean(axis=1))
        self.weights = 0.98 * posterior/posterior.sum() + 0.02/3
        for value in values:
            v = self.digits[value]
            self.count[np.arange(self.width), v] += 1
            self.pairs[np.arange(self.width-1), v[:-1], v[1:]] += 1


class Forecaster:
    def __init__(self):
        self.factors = [Chain(width) for _, width, _ in CATEGORIES]

    def predict(self):
        prior = [f.experts() for f in self.factors]
        distributions = {'C': [p[2] for p in prior],
                         'S': [f.weights @ p for f, p in zip(self.factors, prior)]}
        tickets = {k: select(*d) for k, d in distributions.items()}
        return tickets, distributions, prior

    def update(self, row, distributions, prior):
        values = []
        for name, width, n in CATEGORIES:
            nums = row[name].split()
            if len(nums) != n or any(len(v) != width or not v.isascii() or not v.isdigit() for v in nums):
                raise ValueError(name)
            values.append([int(v) for v in nums])
        gains = {}
        for model, probs in distributions.items():
            terms = np.concatenate([np.log(p[v]*len(p)) for p, v in zip(probs, values)])
            gains[model] = fsum(terms)/len(terms)
        for f, nums, experts in zip(self.factors, values, prior):
            f.observe(nums, experts)
        return gains


def walk(rows):
    state = Forecaster()
    previous = ''
    for row in rows:
        if row['date'] <= previous:
            raise ValueError('unsorted or duplicate draw')
        tickets, distributions, prior = state.predict()
        weights = {name+'_'+model: w for (name, _, _), f in zip(CATEGORIES, state.factors)
                   for model, w in zip('UIC', f.weights)}
        gains = state.update(row, distributions, prior)
        yield previous, tickets, gains, weights
        previous = row['date']
