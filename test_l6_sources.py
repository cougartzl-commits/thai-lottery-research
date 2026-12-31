import json
from datetime import date
from pathlib import Path
import unittest

import audit_l6_sources as audit


class TestSources(unittest.TestCase):
    day = date(2026, 12, 17)

    def setUp(self):
        self.src = Path('results/sources/2026-12-17')
        self.data = json.loads((self.src/'glo.json').read_bytes())
        self.glo = audit.api(self.data, self.day)

    def test_archived(self):
        snapshot = json.loads((self.src/'comparison.json').read_bytes())
        for name, path in [('raw', audit.RAW), ('clean', audit.CLEAN), ('api', self.src/'glo.json')]:
            self.assertEqual(audit.digest(path.read_bytes()), snapshot['sha256'][name])
        sources = dict(api=self.glo, **audit.historical(self.day))
        self.assertFalse(any(audit.compare(sources).values()))
        self.assertEqual(self.glo['two'], ['01'])
        self.assertIn('062', self.glo['three_first'])
        self.assertEqual(sum(map(len, self.glo.values())), 173)

    def test_misclassification(self):
        swapped = {**self.glo, 'three_first': self.glo['three_last'], 'three_last':self.glo['three_first']}
        self.assertEqual(audit.compare(dict(api=self.glo, swapped=swapped))['swapped'],
                         ['three_first', 'three_last'])

    def test_bad_format(self):
        with self.assertRaises(ValueError):
            audit.api(self.data, date(2027, 1, 2))
        with self.assertRaises(ValueError):
            audit.normalize({**self.glo, 'two':['1']})
        with self.assertRaises(ValueError):
            audit.normalize({**self.glo, 'near_first':['605202','605202']})
        with self.assertRaises(ValueError):
            audit.pdf('17 ธันวาคม 2569\n605203', self.day)

    def test_layout(self):
        values = [v for k in audit.FIELDS for v in self.glo[k]]
        html = '<h3>17 ธันวาคม 2569</h3>'+''.join(f'<strong>{v}</strong>' for v in values)
        self.assertEqual(audit.kapook(html, self.day), self.glo)
        with self.assertRaises(ValueError):
            audit.kapook(html.replace('2569','2570'), self.day)
        lines = [values[:6], values[6:13]]+[values[i:i+10] for i in range(13,173,10)]
        text = '17 ธันวาคม 2569\n'+'\n'.join(' '.join(row) for row in lines)+'\n203 023 032 230 302 320\n'
        self.assertEqual(audit.pdf(text, self.day), self.glo)
