"""No writes to the external register, scores or the five original groups."""
import json
from datetime import date, datetime
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

import joint
from lottery import external_review as ext


class TestExternal(TestCase):
    day = date(2027, 1, 2)
    now = datetime(2027, 1, 2, 18, tzinfo=ext.ICT)

    def setUp(self):
        self.proof = json.loads((ext.ROOT/'reviews/2027-01-02.json').read_text())['coins']
        self.rec = json.loads((ext.EXT/'divination/2027-01-02.json').read_text())
        self.row = pd.read_csv(joint.BASE, dtype=str, keep_default_na=False).iloc[-1].to_dict()
        self.row.update(date=str(self.day), source='https://www.glo.or.th/test',
                        two=self.rec['candidate'][-2:])
        self.obj = dict(draw_date=str(self.day), official=self.row['source'],
                        cross='https://example.org/test', candidate=self.rec['candidate'],
                        status=self.rec['status'], method_version=self.rec['method_version'],
                        scored_at=self.now.isoformat(), freeze_commit=self.proof['commit'],
                        record_sha256=self.proof['sha256'], hit=True,
                        result=joint.score(self.row, {'date': str(self.day),
                            'created': self.rec['created_at'],
                            'tickets': {'external_coins_v1': self.rec['candidate']}}))

    def test_exact_record_and_isolation(self):
        self.assertEqual(ext.registration(self.day, self.proof), self.rec)
        self.assertNotIn('external_coins_v1', joint.LABELS)
        self.assertEqual(self.rec['status'], 'published_before_submission')
        self.assertIn(self.proof['commit'], '\n'.join(ext.render(str(self.day))))

    def test_late_or_mismatch(self):
        for delta in [dict(receipt_at='2027-01-01T17:00:00Z'), dict(commit='0'*40),
                      dict(sha256='0'*64), dict(receipt='https://example.org')]:
            with self.assertRaises(ValueError):
                ext.registration(self.day, {**self.proof, **delta})

    def test_missing_or_failed(self):
        with patch.object(ext, 'inspect_day', return_value=None):
            self.assertIn('未验证', '\n'.join(ext.render(str(self.day))))
        with patch.object(ext, 'inspect_day', side_effect=ValueError):
            self.assertIn('已排除', '\n'.join(ext.render(str(self.day))))

    def test_external_score(self):
        def check(obj):
            return ext.verified_score(self.day, self.rec, self.proof, obj, self.row, self.now)
        self.assertTrue(check(self.obj)[0])
        for delta in [dict(draw_date='2027-01-03'), dict(hit=False), dict(result={}),
                      dict(scored_at='2027-01-02T16:59:59+07:00'), dict(status='blinded')]:
            with self.assertRaises(ValueError):
                check({**self.obj, **delta})

    def test_disjoint_reporting(self):
        one = (self.rec, self.proof, (False, 0.014, True), {})
        with patch.object(ext, 'inspect_day', return_value=one):
            with patch.object(ext.Path, 'glob', return_value=[]):
                body = '\n'.join(ext.render(str(self.day)))
        self.assertIn('| 非盲 | 0/1 | 1.4000% | 1/1 |', body)
        self.assertIn('| 盲测 | 0/0 |', body)

    def test_overlap_and_zeroes(self):
        row = {k: '' for k in ext.SIX}
        row.update(first='000000', near_first='999999 000001', three_first='000 010',
                   three_last='000 100', two='00')
        hits, p = ext.verify_ticket(row, '000000')
        self.assertEqual(hits, ['first','three_first','three_last','two'])
        self.assertEqual(p, (2000 + 998*10 + 1)/1000000)
