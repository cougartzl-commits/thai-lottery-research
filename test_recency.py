import unittest

import numpy as np
import pandas as pd

from explore_cycles import counts, indicators
from explore_recency import features, HISTORY, load, lookup, OUT, predict, WINDOWS
from lottery.prizes import hit_matrix


class TestRecency(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = load()
        cls.x = features(cls.d)
        cls.order = np.arange(cls.d.n)[None]

    def test_window_and_no_future(self):
        original = predict(self.x, self.order)
        altered = self.x.copy()
        altered[140:] = np.roll(altered[140:], 2, axis=-1)
        changed = predict(altered, self.order)
        prefix = 140 - HISTORY + 1
        np.testing.assert_array_equal(original[:, :prefix], changed[:, :prefix])
        self.assertFalse(np.array_equal(original[:, prefix:], changed[:, prefix:]))
        for t in (HISTORY, 140, self.d.n-1):
            expected = []
            for w in WINDOWS:
                delta = ((HISTORY-w)*self.x[t-w:t].sum(0) -
                         w*self.x[t-HISTORY:t-w].sum(0))
                for fn in (np.argmax, np.argmin):
                    expected.append(int(''.join(str(fn(v)) for v in delta)))
            np.testing.assert_array_equal(original[0, t-HISTORY], expected)

    def test_prizes(self):
        d = self.d
        table = lookup(d)
        rng = np.random.default_rng(2323)
        tickets = rng.integers(1000000, size=30000)
        dates = rng.integers(d.n, size=len(tickets))
        np.testing.assert_array_equal(table[dates, tickets], hit_matrix(d, dates, tickets).any(1))
        for col in d.six.values():
            self.assertTrue(table[np.arange(d.n)[:,None], col].all())
        other = pd.read_csv('results/any_v1/historical.csv')
        np.testing.assert_allclose(table[HISTORY:].mean(axis=1), other.uniform)

    def test_positive_control(self):
        x = indicators(self.d)
        x[:, 1] = np.arange(len(x)) % 8
        result = counts(x[None])
        self.assertEqual(result[0, 7, 1], len(x)-8)
        self.assertEqual(result[0, 6, 1], 0)

    def test_permutation_records(self):
        hist = pd.read_csv(OUT/'history.csv')
        self.assertTrue((hist.date > hist.cutoff).all())
        self.assertEqual(hist.groupby('date').model.nunique().min(), len(WINDOWS)*2)
        for name in ('global', 'year'):
            totals = pd.read_csv(OUT/f'{name}.csv')
            self.assertEqual(totals.shape, (9999, len(WINDOWS)*2))
            self.assertEqual(hist.model.unique().tolist(), totals.columns.tolist())


if __name__ == '__main__':
    unittest.main()
