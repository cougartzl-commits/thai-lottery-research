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
