from itertools import product
from unittest import TestCase

from scipy.stats import binom

from audit_monitoring import boundaries, first_passage, first_80, P0
from lottery.monitoring import trace


class TestMonitoring(TestCase):
    def test_early_alarm_persists(self):
        rows = [dict(date=f'2020-01-{i:02}', hits={'test':['two'] if i<=4 else []})
                for i in range(1,25)]
        current, first = trace(rows,'test')
        self.assertEqual(first, '2020-01-04')
        self.assertLess(current, 100)
        self.assertEqual(trace(rows[:3],'test')[1], None)
        with self.assertRaises(ValueError):
            trace(rows + rows, 'test')

    def test_enumerate(self):
        for rule in boundaries(9).values():
            direct = [0.]*9
            for draws in product([0,1], repeat=9):
                for i, limit in enumerate(rule):
                    if sum(draws[:i+1]) >= limit:
                        direct[i] += P0**sum(draws)*(1-P0)**(9-sum(draws))
                        break
            for x,y in zip(first_passage(P0,rule), direct):
                self.assertAlmostEqual(x,y,places=12)

    def test_fixed_and_interim(self):
        rules = boundaries()
        for p in (P0, 1.1*P0, .03, .05, .10):
            fixed = binom.sf(3,96,p)
            # Only exactly three hits, all by the interim, can trigger the
            # unplanned interim decision but fail the fixed decision.
            both = fixed + binom.pmf(3,48,p)*(1-p)**48
            self.assertAlmostEqual(sum(first_passage(p, rules['fixed'])), fixed)
            self.assertAlmostEqual(sum(first_passage(p, rules['interim_or_final'])), both)

    def test_power_boundary(self):
        result = first_80()
        k, n = result['hits'], result['draws']
        self.assertLessEqual(binom.sf(k-1,n,P0), .05)
        self.assertGreater(binom.sf(k-2,n,P0), .05)
        self.assertGreaterEqual(binom.sf(k-1,n,1.1*P0), .8)
        self.assertLess(result['prior_max'], .8)
        self.assertLess(binom.sf(k-1,n-1,1.1*P0), .8)
