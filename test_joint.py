import json
import tempfile
import unittest
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from joint import BASE, ROOT, generate, save, score, validate


class TestJoint(unittest.TestCase):
    def setUp(self):
        self.df = pd.read_csv(BASE, dtype=str, keep_default_na=False)
        self.row = self.df.iloc[-1].to_dict()
        self.row.update(source='https://example.org/test', date='2027-01-02')
        self.lock = json.loads((ROOT/'frozen/2027-01-02.json').read_text())

    def test_replay(self):
        self.assertEqual(generate(self.df, date(2027, 1, 2)), self.lock['tickets'])
        with self.assertRaises(ValueError):
            generate(self.df, date(2026, 12, 17))

    def test_exclusive(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'test.json'
            save(path, self.lock)
            with self.assertRaises(FileExistsError):
                save(path, {})
            self.assertEqual(json.loads(path.read_text()), self.lock)

    def test_result(self):
        validate(self.row, datetime(2027, 1, 2, 18))
        with self.assertRaises(ValueError):
            validate(self.row, datetime(2027, 1, 2, 12))
        with self.assertRaises(ValueError):
            validate(dict(self.row, fifth=''), datetime(2027, 1, 3))
        with self.assertRaises(ValueError):
            score(dict(self.row, date='2027-01-03'), self.lock)
        with self.assertRaises(ValueError):
            score(self.row, dict(self.lock, created='2027-01-02T00:00:00+07:00'))
        self.lock['tickets']['markov'] = self.row['first']
        result = score(self.row, self.lock)
        self.assertIn('first', result['hits']['markov'])
        self.assertTrue(0.012 <= result['uniform'] <= .014168)

    def test_pool(self):
        from lottery.any_prize import Pool, select
        import numpy as np
        pool = Pool(3)
        pool.observe([42, 42])
        self.assertAlmostEqual(pool.distribution().sum(), 1)
        self.assertEqual(pool.distribution().argmax(), 42)
        front, last, two = np.zeros(1000), np.zeros(1000), np.zeros(100)
        front[7], last[101], last[205], two[5] = 1, .1, .05, .5
        self.assertEqual(select(front, last, two), '007205')

    def test_candidate_causality(self):
        from lottery.any_prize import replay
        sample = self.df.tail(25).copy()
        before = list(replay(sample))
        sample.loc[sample.index[-5]:, ['three_first', 'three_last', 'two']] = ['000 111', '222 333', '99']
        after = list(replay(sample))
        self.assertEqual(before[:-5], after[:-5])
        self.assertNotEqual(before[-1], after[-1])
        with self.assertRaises(ValueError):
            list(replay(sample.iloc[::-1]))

    def test_fixed_horizon(self):
        from joint import track_targets
        def summary(h, n):
            return '\n'.join(track_targets([{'hits': {'markov': i < h}} for i in range(n)]))
        self.assertIn('未到固定检验期', summary(20, 95))
        self.assertIn('未能确认超过公平上界的', summary(4, 96))
        self.assertIn('- 超过公平上界的', summary(5, 96))
        self.assertIn('未能确认超过绝对', summary(15, 96))
        self.assertIn('- 超过绝对', summary(16, 96))
        self.assertEqual(summary(16, 96), summary(16, 100))
