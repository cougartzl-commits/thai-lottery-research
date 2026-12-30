"""Exploratory single-ticket model, modern rules only. No access to other tickets."""
import numpy as np


class Pool:
    """Combine uniform, whole-number and position models using prior log scores."""
    def __init__(self, width):
        self.size = 10**width
        self.count = np.zeros(self.size)
        self.digits = np.array([list(map(int, str(x).zfill(width))) for x in range(self.size)])
        self.pos = np.zeros((width, 10))
        self.weights = np.zeros(3)

    def experts(self):
        n = self.count.sum()
        digits = (self.pos + 10) / (n + 100)
        return np.array([np.full(self.size, 1/self.size),
                         (self.count + 1) / (n + self.size),
                         digits[np.arange(len(self.pos)), self.digits].prod(axis=1)])

    def distribution(self):
        return np.average(self.experts(), axis=0, weights=np.exp(self.weights-self.weights.max()))

    def observe(self, nums):
        # Both three-digit outcomes use the same pre-draw experts.
        self.weights += np.log(self.experts()[:, nums] * self.size).sum(axis=1)
        for value in nums:
            self.count[value] += 1
            self.pos[np.arange(len(self.pos)), self.digits[value]] += 1


def select(front, last, two):
    # Approximate independent prize draws. Uniform six-digit prizes are constant.
    miss_suffix = (1-last)**2 * (1-two[np.arange(1000) % 100])
    return f'{front.argmax():03d}{miss_suffix.argmin():03d}'


def replay(df):
    """Yield a prediction before applying each observation, then one for the future."""
    if not df.date.is_monotonic_increasing or df.date.duplicated().any():
        raise ValueError('draws must be unique and chronological')
    pools = [Pool(3), Pool(3), Pool(2)]
    for row in df[df.date >= '2015-09-01'].itertuples():
        yield select(*(p.distribution() for p in pools))
        for pool, cell, count in zip(pools, (row.three_first, row.three_last, row.two), (2, 2, 1)):
            numbers = list(map(int, cell.split()))
            if len(numbers) != count:
                raise ValueError('unexpected prize structure')
            pool.observe(numbers)
    yield select(*(p.distribution() for p in pools))
