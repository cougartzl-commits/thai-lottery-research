from datetime import date
import json
from pathlib import Path
import unittest

from audit_joint_draw import audit, cover, FIELDS
from lottery.external_review import render


class TestJointDraw(unittest.TestCase):
    def test_overlapping_prizes(self):
        row = {k:[] for k in FIELDS}
        row.update(near_first=['000000','000002'], three_first=['000'],
                   three_last=['000'], two=['00'])
        sets = cover(row)
        self.assertEqual(set(sets['000000']), {'near_first','three_first','three_last','two'})
        self.assertEqual(len(sets), 10990)

    def test_first_draw(self):
        check = audit(date(2027,1,2))
        self.assertEqual(check, json.loads(Path('results/sources/2027-01-02/score_check.json').read_text()))
        self.assertEqual(len(check['groups']), 8)
        self.assertEqual(check['groups']['random']['ticket'], '006947')
        self.assertEqual(check['distinct_winning_numbers'], 14142)

    def test_shared(self):
        report = '\n'.join(render('2027-01-17'))
        self.assertIn('非盲，共享执行器', report)
        self.assertNotIn('其他组已先公开', report)
