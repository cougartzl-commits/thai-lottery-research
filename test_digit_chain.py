from copy import deepcopy
import unittest

import numpy as np
import pandas as pd

from lottery.digit_chain import Chain, Forecaster, walk


class TestDigitChain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = pd.read_csv('results/round3/draws_clean.csv', dtype=str,
                               keep_default_na=False).tail(90).to_dict('records')

    def test_probabilities(self):
        f = Forecaster()
        for row in self.rows:
            _, d, experts = f.predict()
            for p, mixed in zip(experts, d['S']):
                np.testing.assert_allclose(p.sum(axis=1), 1)
                self.assertAlmostEqual(mixed.sum(), 1)
                self.assertTrue((mixed > 0).all())
                if row == self.rows[0]:
                    np.testing.assert_allclose(p, 1/len(mixed))
            f.update(row, d, experts)

    def test_conditional_and_mixture_by_hand(self):
        c = Chain(2)
        c.observe([7], c.experts())
        p = c.experts()
        self.assertAlmostEqual(p[2, 7], (11/101)*(1+50*11/101)/51)
        self.assertAlmostEqual(p[2, 17], (10/101)*(11/101))
        c.observe([7, 17], p)
        v = np.sqrt(p[:,7]*p[:,17])
        np.testing.assert_allclose(c.weights, .98*v/v.sum()+.02/3)

    def test_leakage(self):
        altered = deepcopy(self.rows)
        for r in altered[70:]:
            r.update(two='99', three_first='999 888', three_last='777 666')
        a, b = list(walk(self.rows)), list(walk(altered))
        self.assertEqual(a[:70], b[:70])
        self.assertEqual(a[70][1], b[70][1])
        self.assertEqual(a[70][3], b[70][3])
        self.assertNotEqual(a[-1][1], b[-1][1])

    def test_order(self):
        altered = deepcopy(self.rows)
        for r in altered:
            for k in ['three_first', 'three_last']:
                r[k] = ' '.join(r[k].split()[::-1])
        self.assertEqual(list(walk(self.rows)), list(walk(altered)))
        with self.assertRaises(ValueError):
            list(walk(self.rows[::-1]))

    def test_injected_diagonal(self):
        # Uniform marginals, perfect dependence. The independent expert cannot detect it.
        c = Chain(2)
        diagonal = np.arange(0, 100, 11)
        for _ in range(20):
            for t in diagonal:
                c.observe([t], c.experts())
        p = c.experts()
        self.assertAlmostEqual(p[1, diagonal].sum(), .1)
        self.assertAlmostEqual(p[2, diagonal].sum(), 25/70)
        self.assertGreater((c.weights @ p)[diagonal].sum(), .3)

    def test_frozen_history(self):
        h = pd.read_csv('results/digit_chain_v1/history.csv', dtype={'ticket':str})
        self.assertTrue(h.ticket.str.fullmatch('[0-9]{6}').all())
        self.assertTrue((h.cutoff < h.date).all())
        self.assertEqual(h.groupby('model').date.nunique().to_dict(), dict(C=209, S=209))
        self.assertFalse(h.duplicated(['date', 'model']).any())
