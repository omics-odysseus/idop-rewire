import unittest
from itertools import product
from types import SimpleNamespace

import pandas as pd

from idop_rewire import follow, study
from idop_rewire.__main__ import counts
from idop_rewire.release import focal, decomp, _states


class StudyTests(unittest.TestCase):
    def test_withdrawal_changes_inside_window(self):
        g = SimpleNamespace(names=['A', 'B', 'C'])
        cols = [(0,(1,0,4)), (1,(1,1,2)), (2,(1,2,6)), (3,(2,0,5)), (4,(4,1,4))]
        def bank(off, lo, hi):
            return 6, [3], cols
        states = list(_states(bank, (), 1, 5, g, 'A+B', 0, 1))
        for t, ph, aux in states:
            mask = -1 if t < 3 else -2
            F = [(e, i, v & mask) for e, (s, i, v) in cols if s <= t and v & mask]
            for j, expected in enumerate((ph, aux)):
                self.assertEqual(focal(g, (6, None, F), 'A+B', j)[0], expected)
        self.assertEqual([ph[0] for t, ph, aux in states], [0, 0, 1, 1, 1])

    def test_expression_and_reentry(self):
        s = study([counts(8), counts(58)], list('ABCD'))
        self.assertEqual(set(s.trace.betti.layer), {'source'})
        pd.testing.assert_frame_equal(s.joint, follow(s.trace).joint, check_exact=True)
        self.assertEqual(len(s.trace.network.scores), 4)

    def test_no_recovery(self):
        s = follow(pd.DataFrame([('A','B',1.),('B','C',1.)],
                                columns=['source','target','weight']), 'weight')
        self.assertTrue(s.plasticity.intervals.empty)
        self.assertTrue(s.release.attribution.empty)
        self.assertTrue(s.release.switches.empty)

    def test_distinct_private_and_shared_changes(self):
        g = SimpleNamespace(names=['X','Y'])
        for p,h in product((0,1),(0,1)):
            vectors = [(0,0,1),(1,1,2)]
            if p:
                vectors.append((2,0,1))
            if h:
                vectors.extend([(3,0,4),(4,1,4)])
                # q uses different copies of the shared component.
                vectors[0]=(0,0,5)
                if p:
                    vectors[2]=(2,0,5)
            ph = focal(g,(3,None,vectors),'X+Y',0)[0]
            self.assertEqual(ph,(p,h))

    def test_recruitment_vs_new_relation(self):
        old = ((0,1), [], {})
        new = ((4,1), [3,5,9,17], {})
        self.assertEqual(decomp(old,new,{2:3,3:5,4:9},32),(3,1,0))
        self.assertEqual(decomp(old,new,{2:3,3:5,4:9},16),(3,0,1))
